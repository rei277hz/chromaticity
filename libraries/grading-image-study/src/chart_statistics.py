"""Baseline-anchored bins and paired appearance-coordinate summaries.

Hue changes are signed angles in degrees, wrapped to [-180, 180). Their
percentile interval is computed after unwrapping around the circular mean.
If the circular mean direction is undefined, the valid sample count is kept
and the hue center and percentiles are reported as null.
"""

import math

import numpy as np

from color_tools.color_core import modcam16


METRICS = ("lightness", "chroma", "saturation", "hue")
RANK_BIN_COUNT = 16
HUE_BIN_COUNT = 12
INVALID_BIN = np.uint8(255)
HUE_COHERENCE_EPSILON = 1e-12


def _as_flat_float(values, name):
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a flat numeric array")
    return np.asarray(array, dtype=np.float64)


def _bin_median(sorted_values, start, stop):
    count = stop - start
    lower = float(sorted_values[start + (count - 1) // 2])
    upper = float(sorted_values[start + count // 2])
    return lower / 2.0 + upper / 2.0


def _rank_bins(values, requested_bin_count=RANK_BIN_COUNT):
    """Build tie-preserving quantile labels and metadata for one coordinate."""
    count = values.size
    labels = np.full(count, INVALID_BIN, dtype=np.uint8)
    if count == 0:
        return labels, {
            "bins": [],
            "requested_bin_count": requested_bin_count,
            "actual_bin_count": 0,
        }

    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    finite_start = int(np.searchsorted(sorted_values, -np.inf, side="right"))
    finite_stop = int(np.searchsorted(sorted_values, np.inf, side="left"))
    finite_count = finite_stop - finite_start
    if finite_count == 0:
        return labels, {
            "bins": [],
            "requested_bin_count": requested_bin_count,
            "actual_bin_count": 0,
        }

    finite_values = sorted_values[finite_start:finite_stop]
    finite_order = order[finite_start:finite_stop]
    requested_bins = min(requested_bin_count, finite_count)
    boundaries = [0]
    for bin_index in range(1, requested_bins):
        target_rank = bin_index * finite_count // requested_bins
        target_value = finite_values[target_rank]
        tie_start = int(np.searchsorted(finite_values, target_value, side="left"))
        tie_stop = int(np.searchsorted(finite_values, target_value, side="right"))
        split = (
            tie_start
            if target_rank - tie_start < tie_stop - target_rank
            else tie_stop
        )
        if boundaries[-1] < split < finite_count:
            boundaries.append(split)
    boundaries.append(finite_count)

    bin_count = len(boundaries) - 1
    sorted_labels = np.empty(finite_count, dtype=np.uint8)
    bins = []
    for bin_index, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        sorted_labels[start:stop] = bin_index
        bins.append({
            "bin": bin_index,
            "count": int(stop - start),
            "minimum": float(finite_values[start]),
            "maximum": float(finite_values[stop - 1]),
            "median": _bin_median(finite_values, start, stop),
        })
    labels[finite_order] = sorted_labels
    del order, sorted_values, finite_values, finite_order, sorted_labels
    return labels, {
        "bins": bins,
        "requested_bin_count": requested_bin_count,
        "actual_bin_count": bin_count,
        "strategy": "equal-population rank bins with identical values kept together",
    }


def _hue_bins(values):
    labels = np.full(values.size, INVALID_BIN, dtype=np.uint8)
    finite = np.isfinite(values)
    if np.any(finite):
        wrapped = np.remainder(values[finite], 360.0)
        labels[finite] = np.minimum(
            np.floor(wrapped / 30.0).astype(np.uint8), HUE_BIN_COUNT - 1
        )
    counts = np.bincount(labels[labels != INVALID_BIN], minlength=HUE_BIN_COUNT)
    bins = [
        {
            "bin": index,
            "count": int(counts[index]),
            "minimum": float(index * 30.0),
            "maximum": float((index + 1) * 30.0),
            "lower_degrees": float(index * 30.0),
            "upper_degrees": float((index + 1) * 30.0),
            "median": float(index * 30.0 + 15.0),
        }
        for index in range(HUE_BIN_COUNT)
    ]
    return labels, {
        "bins": bins,
        "requested_bin_count": HUE_BIN_COUNT,
        "actual_bin_count": HUE_BIN_COUNT,
        "strategy": "12 fixed equal-width sectors over [0, 360) degrees",
    }


def _group_code(labels, bin_counts, axes):
    size = labels[METRICS[0]].size
    code_limit = math.prod(bin_counts[name] for name in axes)
    code = np.full(size, code_limit, dtype=np.uint16)
    valid = np.ones(size, dtype=bool)
    for name in axes:
        valid &= labels[name] != INVALID_BIN

    if axes == ("saturation", "lightness"):
        code[valid] = (
            labels["saturation"][valid].astype(np.uint16) * bin_counts["lightness"]
            + labels["lightness"][valid]
        )
    elif axes == ("chroma", "lightness"):
        code[valid] = (
            labels["chroma"][valid].astype(np.uint16) * bin_counts["lightness"]
            + labels["lightness"][valid]
        )
    elif axes == ("hue", "lightness"):
        code[valid] = (
            labels["hue"][valid].astype(np.uint16) * bin_counts["lightness"]
            + labels["lightness"][valid]
        )
    elif axes == ("hue", "saturation", "lightness"):
        code[valid] = (
            (labels["hue"][valid].astype(np.uint16) * bin_counts["saturation"]
             + labels["saturation"][valid])
            * bin_counts["lightness"]
            + labels["lightness"][valid]
        )
    else:
        raise ValueError(f"Unsupported group axes: {axes}")

    del valid
    return code, code_limit


def _cell_baseline_row(cell_code, axes, pixel_indices, baseline):
    row = {"pixel_count": int(pixel_indices.size)}
    code = int(cell_code)
    if axes == ("saturation", "lightness"):
        saturation_bin, lightness_bin = divmod(code, baseline["_bin_counts"]["lightness"])
        bins = {"saturation": saturation_bin, "lightness": lightness_bin}
    elif axes == ("chroma", "lightness"):
        chroma_bin, lightness_bin = divmod(code, baseline["_bin_counts"]["lightness"])
        bins = {"chroma": chroma_bin, "lightness": lightness_bin}
    elif axes == ("hue", "lightness"):
        hue_bin, lightness_bin = divmod(code, baseline["_bin_counts"]["lightness"])
        bins = {"hue": hue_bin, "lightness": lightness_bin}
    else:
        lightness_count = baseline["_bin_counts"]["lightness"]
        saturation_count = baseline["_bin_counts"]["saturation"]
        hue_bin, remainder = divmod(code, saturation_count * lightness_count)
        saturation_bin, lightness_bin = divmod(remainder, lightness_count)
        bins = {
            "hue": hue_bin,
            "saturation": saturation_bin,
            "lightness": lightness_bin,
        }

    for name, bin_index in bins.items():
        row[f"{name}_bin"] = int(bin_index)
        values = baseline[name][pixel_indices]
        row[f"baseline_{name}_median"] = float(np.median(values))

    if axes in (("saturation", "lightness"), ("chroma", "lightness")):
        ja = baseline["lightness"][pixel_indices]
        chroma = baseline["chroma"][pixel_indices]
        row["baseline_hk_median"] = float(
            np.median(modcam16.signed_hk(ja, chroma))
        )
    return row


def _build_group(name, axes, labels, baseline, bin_counts):
    code, code_limit = _group_code(labels, bin_counts, axes)
    counts = np.bincount(code, minlength=code_limit + 1)
    order = np.argsort(code, kind="stable").astype(np.uint32)
    del code
    offsets = np.empty(code_limit + 2, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    records = []

    for cell_code in np.flatnonzero(counts[:code_limit]):
        start = int(offsets[cell_code])
        stop = int(offsets[cell_code + 1])
        pixel_indices = order[start:stop]
        row = _cell_baseline_row(cell_code, axes, pixel_indices, baseline)
        records.append({
            "start": start,
            "stop": stop,
            "baseline": row,
        })

    return {
        "name": name,
        "axes": axes,
        "order": order,
        "records": records,
    }


def build_groups(baseline):
    """Build reusable baseline bins for all paired-control summaries.

    `baseline` maps each item in METRICS to one same-length flat array. The
    returned `groups` can be reused for every control. The `axes` result is
    JSON-safe and describes the baseline bins and their populations.
    """
    missing = set(METRICS) - set(baseline)
    if missing:
        raise ValueError(f"Missing baseline coordinates: {', '.join(sorted(missing))}")
    arrays = {name: _as_flat_float(baseline[name], name) for name in METRICS}
    lengths = {array.size for array in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("Baseline coordinate arrays must have matching lengths")
    pixel_count = lengths.pop()
    if pixel_count >= np.iinfo(np.uint32).max:
        raise ValueError("Pixel count exceeds the reusable uint32 index capacity")

    labels = {}
    axes_metadata = {}
    for name in ("lightness", "chroma", "saturation"):
        labels[name], axes_metadata[name] = _rank_bins(arrays[name])
    labels["hue"], axes_metadata["hue"] = _hue_bins(arrays["hue"])
    bin_counts = {
        name: int(axes_metadata[name]["actual_bin_count"])
        for name in METRICS
    }

    baseline_with_counts = dict(arrays)
    baseline_with_counts["_bin_counts"] = bin_counts
    group_axes = {
        "saturation": ("saturation", "lightness"),
        "chroma": ("chroma", "lightness"),
        "hue": ("hue", "lightness"),
        "joint": ("hue", "saturation", "lightness"),
    }
    groups = {
        name: _build_group(name, axes, labels, baseline_with_counts, bin_counts)
        for name, axes in group_axes.items()
    }
    del labels, baseline_with_counts
    return groups, axes_metadata


def _wrap_degrees(values):
    return (values + 180.0) % 360.0 - 180.0


def _metric_statistics(values, metric):
    valid = np.isfinite(values)
    selected = values[valid]
    prefix = f"delta_{metric}"
    result = {
        f"{metric}_valid_count": int(selected.size),
        f"{prefix}_p10": None,
        f"{prefix}_median": None,
        f"{prefix}_p90": None,
    }
    if selected.size == 0:
        if metric == "hue":
            result["delta_hue_circular_center"] = None
        return result

    if metric != "hue":
        p10, median, p90 = np.quantile(selected, (0.1, 0.5, 0.9))
        result[f"{prefix}_p10"] = float(p10)
        result[f"{prefix}_median"] = float(median)
        result[f"{prefix}_p90"] = float(p90)
        return result

    wrapped = _wrap_degrees(selected)
    radians = np.deg2rad(wrapped)
    mean_sine = float(np.mean(np.sin(radians)))
    mean_cosine = float(np.mean(np.cos(radians)))
    resultant = math.hypot(mean_sine, mean_cosine)
    if resultant <= HUE_COHERENCE_EPSILON:
        result["delta_hue_circular_center"] = None
        return result

    center = math.degrees(math.atan2(mean_sine, mean_cosine))
    residuals = _wrap_degrees(wrapped - center)
    residual_quantiles = np.quantile(residuals, (0.1, 0.5, 0.9))
    endpoints = _wrap_degrees(center + residual_quantiles)
    result["delta_hue_p10"] = float(endpoints[0])
    result["delta_hue_median"] = float(endpoints[1])
    result["delta_hue_p90"] = float(endpoints[2])
    result["delta_hue_circular_center"] = float(_wrap_degrees(center))
    return result


def summarize(deltas):
    """Return global paired-delta statistics, with independent valid masks."""
    missing = set(METRICS) - set(deltas)
    if missing:
        raise ValueError(f"Missing delta coordinates: {', '.join(sorted(missing))}")
    arrays = {name: _as_flat_float(deltas[name], name) for name in METRICS}
    lengths = {array.size for array in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("Delta coordinate arrays must have matching lengths")
    return {
        name: _metric_statistics(arrays[name], name)
        for name in METRICS
    }


def group_rows(groups, deltas):
    """Summarize paired coordinate deltas in each reusable baseline cell.

    `deltas` contains one flat array per metric for a single control value.
    A non-finite metric affects only that metric's count and percentile fields.
    """
    missing = set(METRICS) - set(deltas)
    if missing:
        raise ValueError(f"Missing delta coordinates: {', '.join(sorted(missing))}")
    arrays = {name: _as_flat_float(deltas[name], name) for name in METRICS}
    lengths = {array.size for array in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("Delta coordinate arrays must have matching lengths")
    pixel_count = lengths.pop()
    result = {}

    for name, group in groups.items():
        order = group["order"]
        if order.size != pixel_count:
            raise ValueError("Delta arrays do not match baseline group size")
        rows = []
        for record in group["records"]:
            pixel_indices = order[record["start"]:record["stop"]]
            row = dict(record["baseline"])
            for metric in METRICS:
                row.update(_metric_statistics(arrays[metric][pixel_indices], metric))
            rows.append(row)
        result[name] = rows
    return result
