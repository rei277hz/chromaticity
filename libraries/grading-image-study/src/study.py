"""Compare paired EXR images in modCAM16 coordinates."""

import argparse
import csv
import json
import mmap
from os.path import realpath
from pathlib import Path
from struct import unpack_from

import OpenEXR
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from color_tools.color_core import linear, modcam16


VIEWING_REFERENCE_NITS = 203.0
BIN_COUNT = 16
APPEARANCE_SATURATION_AXIS_SCALE = 34.09902169100728 / 75.0
APPEARANCE_PEAK_NITS = 1000.0
APPEARANCE_LIGHTNESS_KNEE = 100.0
APPEARANCE_LIGHTNESS_KNEE_POSITION = 0.8
APPEARANCE_LIGHTNESS_KNEE_SOFTNESS = 0.15
def _control_value(value, description):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{description} must be a finite number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{description} must be a finite number")
    return result


def _read_dataset_metadata(dataset_dir):
    path = dataset_dir / "metadata.json"
    try:
        metadata = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to read dataset metadata at {path}: {error}") from error

    if not isinstance(metadata, dict):
        raise ValueError(f"{path}: dataset metadata must be a JSON object")
    control_name = metadata.get("control_name")
    if not isinstance(control_name, str) or not control_name.strip():
        raise ValueError(f"{path}: control_name must be a nonempty string")

    baseline_value = _control_value(
        metadata.get("baseline_value"), f"{path}: baseline_value"
    )
    viewing_reference_nits = _control_value(
        metadata.get("viewing_reference_nits", VIEWING_REFERENCE_NITS),
        f"{path}: viewing_reference_nits",
    )
    if viewing_reference_nits <= 0.0:
        raise ValueError(f"{path}: viewing_reference_nits must be positive")

    input_rgb = metadata.get("input_rgb", "Linear Rec.709")
    if not isinstance(input_rgb, str) or not input_rgb.strip():
        raise ValueError(f"{path}: input_rgb must be a nonempty string")
    input_rgb = input_rgb.strip()
    if input_rgb not in linear.SPACES:
        supported = ", ".join(sorted(linear.SPACES))
        raise ValueError(
            f"{path}: input_rgb {input_rgb!r} is unsupported. "
            f"Choose one of {supported}"
        )

    image_entries = metadata.get("images")
    if not isinstance(image_entries, list) or len(image_entries) < 2:
        raise ValueError(f"{path}: images must contain at least two entries")

    image_records = []
    values = set()
    root = Path(realpath(dataset_dir))
    for index, entry in enumerate(image_entries):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: images[{index}] must be an object")
        value = _control_value(
            entry.get("value"), f"{path}: images[{index}].value"
        )
        filename = entry.get("file")
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"{path}: images[{index}].file must be a nonempty path")
        image_path = Path(realpath(dataset_dir / filename))
        if not image_path.is_relative_to(root):
            raise ValueError(f"{path}: image paths must stay inside the dataset folder")
        if not image_path.is_file():
            raise ValueError(f"{path}: image file does not exist: {filename}")
        if value in values:
            raise ValueError(f"{path}: duplicate control value {value:g}")
        values.add(value)
        image_records.append((value, image_path))

    if baseline_value not in values:
        raise ValueError(f"{path}: baseline_value has no matching image")

    image_records.sort(key=lambda record: record[0])
    metadata["control_name"] = control_name.strip()
    metadata["baseline_value"] = baseline_value
    metadata["viewing_reference_nits"] = viewing_reference_nits
    metadata["input_rgb"] = input_rgb
    return metadata, image_records


def _read_cstring(data, offset):
    end = data.find(b"\0", offset)
    if end < 0:
        raise ValueError("unterminated OpenEXR header string")
    return data[offset:end], end + 1


def _repair_adobe_xmp_prefix(data, path):
    """Make a length-prefixed Adobe XMP string safe for OpenEXR's UTF-8 reader."""
    if len(data) < 8 or unpack_from("<I", data)[0] != 20000630:
        raise ValueError(f"{path}: invalid or truncated OpenEXR header")
    if unpack_from("<I", data, 4)[0] & 0x1000:
        raise ValueError(f"{path}: expected a single-part image")

    offset = 8
    while True:
        name, offset = _read_cstring(data, offset)
        if not name:
            return
        attribute_type, offset = _read_cstring(data, offset)
        if offset + 4 > len(data):
            raise ValueError(f"{path}: truncated OpenEXR attribute size")
        size = unpack_from("<I", data, offset)[0]
        offset += 4
        end = offset + size
        if end > len(data):
            raise ValueError(f"{path}: truncated OpenEXR attribute value")

        if name == b"adobe:xmp" and attribute_type == b"string" and size >= 4:
            value = data[offset:end]
            try:
                value.decode("utf-8")
            except UnicodeDecodeError:
                embedded_size = unpack_from("<I", value)[0]
                if embedded_size != size - 4:
                    raise ValueError(f"{path}: invalid Adobe XMP length prefix")
                value[4:].decode("utf-8")
                data[offset:offset + 4] = b"    "
        offset = end


def _point(value):
    if hasattr(value, "x") and hasattr(value, "y"):
        return int(value.x), int(value.y)
    return tuple(int(component) for component in value)


def _window_bounds(header, name):
    window = header.get(name)
    if window is None:
        return None
    lower = getattr(window, "min", None)
    upper = getattr(window, "max", None)
    if lower is not None and upper is not None:
        return _point(lower), _point(upper)
    if isinstance(window, (tuple, list)) and len(window) == 2:
        return _point(window[0]), _point(window[1])
    if isinstance(window, dict) and "min" in window and "max" in window:
        return _point(window["min"]), _point(window["max"])
    return repr(window)


def _text_metadata(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _read_exr(path):
    try:
        with path.open("rb") as source:
            with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as data:
                _repair_adobe_xmp_prefix(data, path)
                with OpenEXR.File(data, separate_channels=True) as exr:
                    if len(exr.parts) != 1:
                        raise ValueError(f"{path}: expected a single-part image")
                    part = exr.parts[0]
                    channels = part.channels
                    if not all(name in channels for name in ("R", "G", "B")):
                        raise ValueError(f"{path}: expected R, G, and B channels")

                    rgb_arrays = []
                    sampling = {}
                    for name in ("R", "G", "B"):
                        channel = channels[name]
                        if (channel.xSampling, channel.ySampling) != (1, 1):
                            raise ValueError(f"{path}: {name} must be sampled at every pixel")
                        pixels = np.asarray(channel.pixels)
                        if pixels.ndim != 2 or pixels.dtype.kind != "f":
                            raise ValueError(f"{path}: {name} must be a floating-point plane")
                        rgb_arrays.append(np.array(pixels, dtype=np.float64, copy=True))
                        sampling[name] = [int(channel.xSampling), int(channel.ySampling)]

                    if any(array.shape != rgb_arrays[0].shape for array in rgb_arrays[1:]):
                        raise ValueError(f"{path}: RGB channel dimensions differ")

                    alpha = None
                    if "A" in channels:
                        channel = channels["A"]
                        if (channel.xSampling, channel.ySampling) != (1, 1):
                            raise ValueError(f"{path}: alpha must be sampled at every pixel")
                        pixels = np.asarray(channel.pixels)
                        if pixels.ndim != 2 or pixels.shape != rgb_arrays[0].shape:
                            raise ValueError(f"{path}: alpha dimensions differ from RGB")
                        if pixels.dtype.kind != "f":
                            raise ValueError(f"{path}: alpha must be floating point")
                        alpha = np.array(pixels, dtype=np.float64, copy=True)
                        sampling["A"] = [int(channel.xSampling), int(channel.ySampling)]

                    header = part.header
                    metadata = {
                        key: _text_metadata(header[key])
                        for key in ("colorSpace", "oiio:ColorSpace")
                        if key in header
                    }
                    chromaticities = header.get("chromaticities")
                    if chromaticities is not None:
                        metadata["chromaticities"] = _text_metadata(chromaticities)

                    return {
                        "rgb": np.stack(rgb_arrays, axis=-1),
                        "alpha": alpha,
                        "shape": rgb_arrays[0].shape,
                        "data_window": _window_bounds(header, "dataWindow"),
                        "display_window": _window_bounds(header, "displayWindow"),
                        "sampling": sampling,
                        "metadata": metadata,
                    }
    except (OSError, RuntimeError) as error:
        raise ValueError(f"{path}: unable to read EXR: {error}") from error


def _load_images(dataset_dir):
    metadata, image_records = _read_dataset_metadata(dataset_dir)
    records = [
        (value, path, _read_exr(path))
        for value, path in image_records
    ]
    reference = records[0][2]
    for control_value, path, image in records[1:]:
        if image["shape"] != reference["shape"]:
            raise ValueError(
                f"{path.name}: pixel dimensions differ from control value "
                f"{records[0][0]:g}"
            )
        for window_name in ("data_window", "display_window"):
            if image[window_name] != reference[window_name]:
                raise ValueError(
                    f"{path.name}: {window_name} differs from control value "
                    f"{records[0][0]:g}"
                )

    rgb = np.stack([image["rgb"] for _, _, image in records])
    alpha_present = [image["alpha"] is not None for _, _, image in records]
    if any(alpha_present) and not all(alpha_present):
        raise ValueError("EXR alpha channels must be present in every image or none")
    alpha = (
        np.stack([image["alpha"] for _, _, image in records])
        if all(alpha_present)
        else None
    )
    return metadata, records, rgb, alpha


def _rgb_to_modcam16_cones(input_rgb):
    rgb_to_xyz = np.asarray(linear.rgb_to_xyz(input_rgb), dtype=np.float64)
    white_xyz = np.asarray(linear.xyz(linear.SPACES[input_rgb][1]), dtype=np.float64)
    cat16 = np.asarray(linear.CAT16, dtype=np.float64)
    normalized_cat16 = cat16 / (cat16 @ white_xyz)[:, None]
    return normalized_cat16 @ rgb_to_xyz


def _appearance(rgb, conversion, viewing_reference_nits):
    pixels = rgb.reshape(-1, 3)
    with np.errstate(over="ignore", invalid="ignore"):
        cones = pixels @ conversion.T
        encoded = modcam16.encode_cones(cones, reference=viewing_reference_nits)
        lightness = np.asarray(encoded.ja, dtype=np.float64).reshape(-1)
        chroma = np.hypot(encoded.q[:, 1], encoded.q[:, 2]).reshape(-1)
    return lightness, chroma


def _saturation(lightness, chroma, neutral_limit, lightness_limit):
    result = np.full(lightness.shape, np.nan, dtype=np.float64)
    neutral = chroma <= neutral_limit
    result[neutral] = 0.0
    defined = (~neutral) & (np.abs(lightness) > lightness_limit)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        result[defined] = chroma[defined] / np.abs(lightness[defined])
    result[~np.isfinite(result)] = np.nan
    return result


def _equal_population_bins(values, maximum_bins):
    bin_count = min(maximum_bins, values.size)
    order = np.argsort(values, kind="stable")
    ranks = np.arange(values.size)
    indices = np.empty(values.size, dtype=np.int16)
    indices[order] = np.minimum(ranks * bin_count // values.size, bin_count - 1)
    counts = np.bincount(indices, minlength=bin_count)
    medians = np.asarray([
        np.median(values[indices == index]) for index in range(bin_count)
    ])
    return indices, counts, medians


def _percentiles(values):
    if values.size == 0:
        return None, None, None
    low, median, high = np.quantile(values, (0.1, 0.5, 0.9))
    return float(low), float(median), float(high)


def _coordinate_trends(control_values, baseline_index, lightness, chroma, coordinate,
                       coordinate_bins, lightness_bins, coordinate_bin_count,
                       coordinate_name):
    lightness_bin_count = int(np.max(lightness_bins)) + 1
    coordinate_change = np.full(
        (len(control_values), lightness_bin_count, coordinate_bin_count), np.nan
    )
    lightness_change = np.full_like(coordinate_change, np.nan)
    baseline_coordinate_medians = np.full(
        (lightness_bin_count, coordinate_bin_count), np.nan
    )
    baseline_hk_medians = np.full_like(baseline_coordinate_medians, np.nan)
    cell_counts = np.zeros_like(baseline_coordinate_medians, dtype=np.int64)
    rows = []

    for coordinate_bin in range(coordinate_bin_count):
        for lightness_bin in range(lightness_bin_count):
            members = np.flatnonzero(
                (coordinate_bins == coordinate_bin)
                & (lightness_bins == lightness_bin)
            )
            if members.size == 0:
                continue

            baseline_coordinate = coordinate[baseline_index, members]
            baseline_lightness = lightness[baseline_index, members]
            baseline_chroma = chroma[baseline_index, members]
            baseline_hk = modcam16.signed_hk(baseline_lightness, baseline_chroma)
            baseline_coordinate_median = float(np.median(baseline_coordinate))
            baseline_coordinate_medians[lightness_bin, coordinate_bin] = (
                baseline_coordinate_median
            )
            baseline_hk_medians[lightness_bin, coordinate_bin] = float(
                np.median(baseline_hk)
            )
            cell_counts[lightness_bin, coordinate_bin] = members.size

            for control_index, control_value in enumerate(control_values):
                current_coordinate = coordinate[control_index, members]
                coordinate_valid = np.isfinite(current_coordinate)
                delta_coordinate = (
                    current_coordinate[coordinate_valid]
                    - baseline_coordinate[coordinate_valid]
                )
                delta_lightness = (
                    lightness[control_index, members] - baseline_lightness
                )

                x10, xmedian, x90 = _percentiles(current_coordinate[coordinate_valid])
                dx10, dxmedian, dx90 = _percentiles(delta_coordinate)
                j10, jmedian, j90 = _percentiles(lightness[control_index, members])
                dj10, djmedian, dj90 = _percentiles(delta_lightness)
                coordinate_change[control_index, lightness_bin, coordinate_bin] = (
                    np.nan if dxmedian is None else dxmedian
                )
                lightness_change[control_index, lightness_bin, coordinate_bin] = djmedian
                row = {
                    "control_value": control_value,
                    f"{coordinate_name}_bin": coordinate_bin,
                    "lightness_bin": lightness_bin,
                    "pixel_count": int(members.size),
                    f"{coordinate_name}_valid_count": int(np.count_nonzero(coordinate_valid)),
                    f"baseline_{coordinate_name}_median": baseline_coordinate_median,
                    "baseline_lightness_median": float(np.median(baseline_lightness)),
                    "baseline_chroma_median": float(np.median(baseline_chroma)),
                    "baseline_hk_median": float(np.median(baseline_hk)),
                    f"{coordinate_name}_p10": x10,
                    f"{coordinate_name}_median": xmedian,
                    f"{coordinate_name}_p90": x90,
                    f"delta_{coordinate_name}_p10": dx10,
                    f"delta_{coordinate_name}_median": dxmedian,
                    f"delta_{coordinate_name}_p90": dx90,
                    "lightness_p10": j10,
                    "lightness_median": jmedian,
                    "lightness_p90": j90,
                    "delta_lightness_p10": dj10,
                    "delta_lightness_median": djmedian,
                    "delta_lightness_p90": dj90,
                }
                rows.append(row)

    return (
        rows,
        coordinate_change,
        lightness_change,
        baseline_coordinate_medians,
        baseline_hk_medians,
        cell_counts,
    )


def _image_summaries(control_values, baseline_index, rgb, lightness, saturation,
                     finite_rgb_common, baseline_bins, alpha):
    baseline_rgb = rgb[baseline_index].reshape(-1, 3)[finite_rgb_common]
    baseline_lightness = lightness[baseline_index]
    baseline_saturation = saturation[baseline_index]
    rows = []

    for index, control_value in enumerate(control_values):
        current_rgb = rgb[index].reshape(-1, 3)[finite_rgb_common]
        rgb_delta = np.abs(current_rgb - baseline_rgb)
        changed_pixels = np.any(current_rgb != baseline_rgb, axis=1)

        delta_lightness = lightness[index] - baseline_lightness
        lightness_stats = _percentiles(delta_lightness)

        saturation_members = baseline_bins & np.isfinite(saturation[index])
        delta_saturation = saturation[index, saturation_members] - baseline_saturation[saturation_members]
        saturation_stats = _percentiles(delta_saturation)

        alpha_delta = None
        if alpha is not None:
            finite_alpha_common = np.isfinite(alpha).all(axis=0)
            if np.any(finite_alpha_common):
                alpha_delta = float(np.max(np.abs(
                    alpha[index][finite_alpha_common]
                    - alpha[baseline_index][finite_alpha_common]
                )))

        rows.append({
            "control_value": control_value,
            "changed_rgb_pixels": int(np.count_nonzero(changed_pixels)),
            "rgb_samples": int(np.count_nonzero(finite_rgb_common)),
            "mean_abs_rgb_delta": float(np.mean(rgb_delta)) if rgb_delta.size else None,
            "max_abs_rgb_delta": float(np.max(rgb_delta)) if rgb_delta.size else None,
            "lightness_samples": int(delta_lightness.size),
            "delta_lightness_p10": lightness_stats[0],
            "delta_lightness_median": lightness_stats[1],
            "delta_lightness_p90": lightness_stats[2],
            "saturation_samples": int(delta_saturation.size),
            "delta_saturation_p10": saturation_stats[0],
            "delta_saturation_median": saturation_stats[1],
            "delta_saturation_p90": saturation_stats[2],
            "undefined_saturation_samples": int(np.count_nonzero(~np.isfinite(saturation[index]))),
            "alpha_max_abs_delta": alpha_delta,
        })
    return rows


def _undefined_saturation_rows(control_values, baseline_index, baseline_undefined,
                               lightness, saturation):
    rows = []
    members = np.flatnonzero(baseline_undefined)
    baseline_lightness = lightness[baseline_index, members]
    for index, control_value in enumerate(control_values):
        delta_lightness = lightness[index, members] - baseline_lightness
        current_saturation = saturation[index, members]
        stats = _percentiles(delta_lightness)
        rows.append({
            "control_value": control_value,
            "baseline_undefined_pixel_count": int(members.size),
            "saturation_defined_count": int(np.count_nonzero(np.isfinite(current_saturation))),
            "delta_lightness_p10": stats[0],
            "delta_lightness_median": stats[1],
            "delta_lightness_p90": stats[2],
        })
    return rows


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path.name}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_change_heatmaps(output_dir, control_values, control_name, values, saturation_medians,
                          lightness_medians, title, colorbar_label, filename):
    finite = values[np.isfinite(values)]
    color_limit = float(np.quantile(np.abs(finite), 0.98)) if finite.size else 0.0
    if color_limit == 0.0:
        color_limit = 1e-12

    column_count = min(4, len(control_values))
    row_count = (len(control_values) + column_count - 1) // column_count
    figure, axes = plt.subplots(
        row_count, column_count, figsize=(4 * column_count, 3.75 * row_count),
        squeeze=False, constrained_layout=True,
    )
    image = None
    for index, (axis, control_value) in enumerate(
        zip(axes.flat, control_values, strict=False)
    ):
        image = axis.pcolormesh(
            np.arange(len(saturation_medians) + 1),
            np.arange(len(lightness_medians) + 1),
            np.ma.masked_invalid(values[index]),
            shading="flat",
            cmap="coolwarm",
            vmin=-color_limit,
            vmax=color_limit,
        )
        axis.set_title(f"{control_name} {control_value:g}")
        saturation_ticks = np.linspace(
            0, len(saturation_medians) - 1, min(5, len(saturation_medians)), dtype=int
        )
        lightness_ticks = np.linspace(
            0, len(lightness_medians) - 1, min(5, len(lightness_medians)), dtype=int
        )
        axis.set_xticks(
            saturation_ticks + 0.5,
            [f"{saturation_medians[tick]:.3g}" for tick in saturation_ticks],
            rotation=45,
            ha="right",
        )
        axis.set_yticks(
            lightness_ticks + 0.5,
            [f"{lightness_medians[tick]:.3g}" for tick in lightness_ticks],
        )
    for axis in axes.flat[len(control_values):]:
        axis.set_visible(False)
    figure.suptitle(title)
    figure.supxlabel("Baseline saturation C/|J_A| median per quantile bin")
    figure.supylabel("Baseline J_A median per quantile bin")
    figure.colorbar(image, ax=axes.ravel().tolist(), label=colorbar_label, shrink=0.85)
    figure.savefig(output_dir / filename, dpi=160, facecolor="white")
    plt.close(figure)


def _appearance_peak_j(viewing_reference_nits):
    fl, _ = modcam16.viewing(viewing_reference_nits)
    white_power = fl ** modcam16.POWER
    white_response = white_power / (27.13 + white_power)
    peak_power = (
        fl * (APPEARANCE_PEAK_NITS / viewing_reference_nits)
    ) ** modcam16.POWER
    peak_response = peak_power / (27.13 + peak_power)
    return float((peak_response / white_response) ** modcam16.GAMMA)


def _appearance_saturation_position(saturation):
    saturation = np.asarray(saturation, dtype=np.float64)
    return saturation / np.hypot(APPEARANCE_SATURATION_AXIS_SCALE, saturation)


def _appearance_lightness_position(j_hk, peak_j):
    """Map signed J_HK through the nonlinear appearance lightness scale."""
    softness = APPEARANCE_LIGHTNESS_KNEE_SOFTNESS

    def smooth_positive(value):
        return 0.5 * (value + np.hypot(value, softness))

    black_offset = smooth_positive(-1.0)
    knee_offset = smooth_positive(0.0) - black_offset
    maximum = peak_j
    max_offset = smooth_positive(maximum - 1.0) - black_offset
    slope_change = (
        (1.0 - APPEARANCE_LIGHTNESS_KNEE_POSITION * maximum)
        / (max_offset - maximum * knee_offset)
    )
    low_slope = APPEARANCE_LIGHTNESS_KNEE_POSITION - slope_change * knee_offset
    value = np.asarray(j_hk, dtype=np.float64) / APPEARANCE_LIGHTNESS_KNEE
    highlight = smooth_positive(value - 1.0) - black_offset
    return low_slope * value + slope_change * highlight


def _unique_cell_positions(x_positions, y_positions, cell_counts):
    point_lookup = {}
    point_cells = []
    point_x = []
    point_y = []

    for row, column in zip(*np.nonzero(
        (cell_counts > 0) & np.isfinite(x_positions) & np.isfinite(y_positions)
    ), strict=True):
        coordinate = (float(x_positions[row, column]), float(y_positions[row, column]))
        point_index = point_lookup.get(coordinate)
        if point_index is None:
            point_index = len(point_cells)
            point_lookup[coordinate] = point_index
            point_cells.append([])
            point_x.append(coordinate[0])
            point_y.append(coordinate[1])
        point_cells[point_index].append((row, column))

    return point_cells, np.asarray(point_x), np.asarray(point_y)


def _plot_binned_lightness_change(output_dir, control_values, control_name,
                                  viewing_reference_nits, lightness_change,
                                  pixel_lightness_change,
                                  coordinate_medians, hk_lightness_medians, cell_counts,
                                  coordinate_bins, lightness_bins, x_axis,
                                  color_limit, filename):
    peak_j = _appearance_peak_j(viewing_reference_nits)
    y_positions = np.clip(
        _appearance_lightness_position(hk_lightness_medians, peak_j), 0.0, 1.0
    )
    if x_axis == "saturation":
        x_positions = _appearance_saturation_position(coordinate_medians)
        x_maximum = 1.0
        x_label = "Compressed modCAM16 saturation"
        title = "Binned J_A change by compressed modCAM16 saturation"
        x_mapping = "s / hypot(k, s), where s=C/abs(J_A)"
        saturation_scale = APPEARANCE_SATURATION_AXIS_SCALE
    else:
        x_positions = coordinate_medians
        x_maximum = float(np.nanmax(x_positions))
        if not np.isfinite(x_maximum) or x_maximum <= 0.0:
            x_maximum = 1.0
        x_label = "modCAM16 chroma C"
        title = "Binned J_A change by uncompressed modCAM16 chroma"
        x_mapping = "raw C = hypot(a, b), without compression"
        saturation_scale = None

    y_positions = np.where(cell_counts > 0, y_positions, np.nan)
    x_positions = np.where(cell_counts > 0, x_positions, np.nan)
    column_count = min(4, len(control_values))
    row_count = (len(control_values) + column_count - 1) // column_count
    figure, axes = plt.subplots(
        row_count, column_count, figsize=(4 * column_count, 4 * row_count),
        squeeze=False, constrained_layout=True,
    )
    point_cells, point_x, point_y = _unique_cell_positions(
        x_positions, y_positions, cell_counts
    )
    duplicate_cell_groups = [
        cells for cells in point_cells if len(cells) > 1
    ]
    duplicate_members = []
    for cells in duplicate_cell_groups:
        members = np.zeros(coordinate_bins.shape, dtype=bool)
        for row, column in cells:
            members |= (coordinate_bins == column) & (lightness_bins == row)
        duplicate_members.append(members)

    for control_index, (axis, control_value) in enumerate(
        zip(axes.flat, control_values, strict=False)
    ):
        point_values = []
        duplicate_index = 0
        for cells in point_cells:
            if len(cells) == 1:
                row, column = cells[0]
                point_values.append(lightness_change[control_index, row, column])
            else:
                point_values.append(float(np.median(
                    pixel_lightness_change[control_index, duplicate_members[duplicate_index]]
                )))
                duplicate_index += 1
        point_values = np.asarray(point_values)
        fill = axis.scatter(
            point_x,
            point_y,
            c=point_values,
            cmap="coolwarm",
            vmin=-color_limit,
            vmax=color_limit,
            s=64,
            marker="s",
            linewidths=0.35,
            edgecolors="white",
        )

        axis.set_title(f"{control_name} {control_value:g}")
        axis.set_xlim(-0.025 * x_maximum, 1.025 * x_maximum)
        axis.set_ylim(-0.025, 1.025)
        if x_axis == "saturation":
            x_ticks = np.asarray((0.0, 0.25, 0.5, 0.75, 1.0))
            axis.set_xticks(x_ticks, [f"{tick:g}" for tick in x_ticks])
        j_ticks = np.asarray((0.0, 1.0, peak_j))
        axis.set_yticks(
            _appearance_lightness_position(100.0 * j_ticks, peak_j),
            [f"{tick:.3g}" for tick in j_ticks],
        )
    for axis in axes.flat[len(control_values):]:
        axis.set_visible(False)

    figure.suptitle(title)
    figure.supxlabel(x_label)
    figure.supylabel("J_HK / 100 (nonlinear lightness scale)")
    figure.colorbar(fill, ax=axes.ravel().tolist(),
                    label="Median ΔJ_A from reference", shrink=0.86)
    figure.savefig(output_dir / filename, dpi=160, facecolor="white")
    plt.close(figure)
    return {
        "x_axis": x_axis,
        "x_mapping": x_mapping,
        "saturation_axis_scale": saturation_scale,
        "peak_nits": APPEARANCE_PEAK_NITS,
        "viewing_reference_nits": viewing_reference_nits,
        "peak_j": peak_j,
        "lightness_knee_j_hk": APPEARANCE_LIGHTNESS_KNEE,
        "lightness_knee_position": APPEARANCE_LIGHTNESS_KNEE_POSITION,
        "x_maximum": x_maximum,
        "color_limit_absolute_p98_shared": color_limit,
        "occupied_joint_bin_count": int(np.count_nonzero(cell_counts)),
        "plotted_marker_count": len(point_cells),
        "field": "median signed delta J_A from reference per occupied joint bin",
    }


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _format_value(value):
    return "n/a" if value is None else f"{value:.6g}"


def _write_report(path, dataset_metadata, records, image_summary,
                  thresholds, sample_counts, bin_summary, binned_plots,
                  chroma_bin_summary):
    control_name = dataset_metadata["control_name"]
    baseline_value = dataset_metadata["baseline_value"]
    viewing_reference_nits = dataset_metadata["viewing_reference_nits"]
    dataset_name = dataset_metadata.get("dataset_name", "Image series")
    summary_table = [
        "| {value:g} | {changed} | {rgb_mean} | {dja} | {dja10} to {dja90} | "
        "{ds} | {ds10} to {ds90} | {undefined} |".format(
            value=row["control_value"],
            changed=row["changed_rgb_pixels"],
            rgb_mean=_format_value(row["mean_abs_rgb_delta"]),
            dja=_format_value(row["delta_lightness_median"]),
            dja10=_format_value(row["delta_lightness_p10"]),
            dja90=_format_value(row["delta_lightness_p90"]),
            ds=_format_value(row["delta_saturation_median"]),
            ds10=_format_value(row["delta_saturation_p10"]),
            ds90=_format_value(row["delta_saturation_p90"]),
            undefined=row["undefined_saturation_samples"],
        )
        for row in image_summary
    ]
    image_table = [
        "| {value:g} | `{name}` | {width}×{height} | {channels} | {metadata} |".format(
            value=control_value,
            name=path.name,
            width=image["shape"][1],
            height=image["shape"][0],
            channels=", ".join(image["sampling"]),
            metadata=", ".join(
                f"{key}={value}" for key, value in image["metadata"].items()
            ) or "no color-space attribute",
        )
        for control_value, path, image in records
    ]
    alpha_description = (
        "No alpha channel is present in these images."
        if records[0][2]["alpha"] is None
        else (
            "Alpha is compared where it is finite in every image. It does not weight "
            "the modCAM16 coordinates, which use RGB."
        )
    )
    baseline_summary = next(
        row for row in image_summary if row["control_value"] == baseline_value
    )
    low_summary = image_summary[0]
    high_summary = image_summary[-1]
    saturation_marginal_counts = (
        bin_summary["saturation_bin_counts"] + bin_summary["lightness_bin_counts"]
    )
    chroma_marginal_counts = (
        chroma_bin_summary["chroma_bin_counts"]
        + chroma_bin_summary["lightness_bin_counts"]
    )

    report = f"""# Grading Image Study

## Dataset

{dataset_name}

The `{control_name}` series contains {len(records)} images. Each image position is paired across control values. The image at control value {baseline_value:g} defines the reference. The analysis measures changes at the other supplied values relative to it.

| {control_name} | Changed RGB pixels | Mean absolute RGB delta | Median ΔJ_A | 10th–90th percentile ΔJ_A | Median Δsaturation | 10th–90th percentile Δsaturation | Undefined saturation |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(summary_table)}

Changed RGB pixels count positions where at least one channel differs from the reference image. Mean and maximum absolute RGB deltas are in the input RGB channel units. The median ΔJ_A is {_format_value(baseline_summary['delta_lightness_median'])} at the reference value, {_format_value(low_summary['delta_lightness_median'])} at the minimum supplied value, and {_format_value(high_summary['delta_lightness_median'])} at the maximum supplied value.

The saturation summaries use {sample_counts['saturation_plot_pixels']:,} pixels with defined reference saturation. {sample_counts['undefined_baseline_saturation']:,} pixels with undefined reference saturation are summarized separately. The chroma analysis includes all {sample_counts['chroma_plot_pixels']:,} pixels with finite modCAM16 coordinates. {sample_counts['nonfinite_rgb_pixels']:,} pixel positions with non-finite RGB in at least one image and {sample_counts['invalid_appearance_pixels']:,} positions with non-finite modCAM16 coordinates were excluded.

Saturation uses {bin_summary['actual_saturation_bins']} equal-population saturation bins and {bin_summary['actual_lightness_bins']} lightness bins. The marginal counts range from {min(saturation_marginal_counts):,} to {max(saturation_marginal_counts):,} pixels, with {bin_summary['occupied_joint_cells']} occupied joint cells. The independent chroma analysis uses {chroma_bin_summary['actual_chroma_bins']} raw-chroma bins and {chroma_bin_summary['actual_lightness_bins']} lightness bins. Its marginal counts range from {min(chroma_marginal_counts):,} to {max(chroma_marginal_counts):,} pixels, with {chroma_bin_summary['occupied_joint_cells']} occupied joint cells. Per-cell counts are in the corresponding coordinate-trend CSV files.

## Coordinate definition

The images are analyzed as {dataset_metadata['input_rgb']}, normalized to that RGB space's declared white point. The analysis converts RGB values to the normalized CAT16 cone basis and applies `color_tools.color_core.modcam16.encode_cones` with a {viewing_reference_nits:.0f}-nit reference. It uses signed achromatic lightness `J_A`, raw chroma `C = hypot(a, b)`, and saturation `C/|J_A|`. Saturation is calculated from uncompressed chroma. Compression is applied only to the saturation plot's x coordinate. Exact and near-neutrals, including black, with `C ≤ {thresholds['neutral']:.6g}` are assigned saturation 0 by convention. Chromatic samples with `|J_A| ≤ {thresholds['lightness']:.6g}` have undefined saturation and are excluded from saturation bins. Their finite chroma remains in the raw-chroma analysis.

Saturation and lightness are independently grouped into up to 16 equal-population rank bins using reference-image values from samples with defined saturation. The raw-chroma plot independently bins `C` and `J_A` across all common finite samples. Stable pixel order breaks coordinate ties, so identical values may be split across adjacent bins. Bin counts on each axis therefore differ by at most one. Joint cells can be empty or have unequal counts because the coordinates are correlated. Each pixel retains its reference bin across the control sweep. The CSV files record actual cell counts, coordinate medians, and 10th–90th percentile ranges.

## Images

| {control_name} | File | Dimensions | Channels | Color metadata |
| ---: | --- | ---: | --- | --- |
{chr(10).join(image_table)}

All images have matching data and display windows. {alpha_description} EXR color attributes are recorded when present.

## Trend plots

The heatmaps show median changes from the reference across the reference-image saturation and lightness bins. Their color ranges are symmetric and use the 98th percentile of absolute bin changes. The two appearance-coordinate plots show the same signed ΔJ_A values as binned samples. One uses compressed saturation `s / hypot(k, s)`, where `s = C/|J_A|` and `k = {binned_plots['saturation']['saturation_axis_scale']:.6g}`. The other uses uncompressed modCAM16 chroma `C = hypot(a, b)`. Each appearance-coordinate plot independently bins its x coordinate and `J_A`. Cell locations use each cell's median baseline x coordinate and median pixel `J_HK`. Exact coordinate overlaps combine pixel-level ΔJ_A values by their median. The saturation plot has {binned_plots['saturation']['occupied_joint_bin_count']} occupied bins at {binned_plots['saturation']['plotted_marker_count']} marker positions. The chroma plot has {binned_plots['chroma']['occupied_joint_bin_count']} occupied bins at {binned_plots['chroma']['plotted_marker_count']} marker positions. The y-axis maps `J_HK` through a nonlinear lightness scale calibrated to a {binned_plots['saturation']['peak_nits']:.0f}-nit peak. Both plots share a symmetric color range.

![Lightness change heatmaps](lightness-change-heatmaps.png)

![Saturation change heatmaps](saturation-change-heatmaps.png)

![Binned J_A lift by compressed saturation](saturation-lightness-binned.png)

![Binned J_A lift by chroma](chroma-lightness-binned.png)

## Interpretation

These measurements describe how the sampled image colors move through modCAM16 across the supplied control values.

## Reproduce

From the repository root, run:

```sh
buck2 build --remote-only //libraries/grading-image-study:analysis \\
  --out libraries/grading-image-study/results/high-chroma-color-lightness-lift
```

Each dataset folder contains a `metadata.json` file and the images listed in it. The tool produces this report, CSV summaries, JSON metadata, binned plots, and `pixel-trends.npz`.
"""
    path.write_text(report)


def _analyze(dataset_dir, output_dir):
    dataset_metadata, records, rgb, alpha = _load_images(dataset_dir)
    control_values = tuple(value for value, _, _ in records)
    baseline_value = dataset_metadata["baseline_value"]
    baseline_index = control_values.index(baseline_value)
    control_name = dataset_metadata["control_name"]
    viewing_reference_nits = dataset_metadata["viewing_reference_nits"]
    height, width = rgb.shape[1:3]
    pixel_count = height * width
    control_count = len(control_values)
    conversion = _rgb_to_modcam16_cones(dataset_metadata["input_rgb"])

    flat_rgb = rgb.reshape(control_count, pixel_count, 3)
    finite_rgb_by_control = np.isfinite(flat_rgb).all(axis=-1)
    finite_rgb_common = finite_rgb_by_control.all(axis=0)
    finite_pixel_indices = np.flatnonzero(finite_rgb_common)
    if finite_pixel_indices.size == 0:
        raise ValueError("No pixel positions have finite RGB across the image series")

    lightness_valid = []
    chroma_valid = []
    invalid_appearance_by_control = []
    for index in range(control_count):
        sample_rgb = flat_rgb[index, finite_pixel_indices]
        lightness, chroma = _appearance(
            sample_rgb, conversion, viewing_reference_nits
        )
        valid = np.isfinite(lightness) & np.isfinite(chroma)
        invalid_appearance_by_control.append(int(np.count_nonzero(~valid)))
        lightness_valid.append(lightness)
        chroma_valid.append(chroma)

    appearance_valid_by_control = [
        np.isfinite(lightness) & np.isfinite(chroma)
        for lightness, chroma in zip(lightness_valid, chroma_valid, strict=True)
    ]
    common_appearance_valid = np.logical_and.reduce(appearance_valid_by_control)
    invalid_appearance_positions = int(np.count_nonzero(~common_appearance_valid))
    if not np.any(common_appearance_valid):
        raise ValueError("No pixel positions have finite modCAM16 coordinates across the series")

    pixel_indices = finite_pixel_indices[common_appearance_valid]
    lightness = np.stack([values[common_appearance_valid] for values in lightness_valid])
    chroma = np.stack([values[common_appearance_valid] for values in chroma_valid])
    baseline_scale = max(
        1.0,
        float(np.max(np.abs(lightness[baseline_index]))),
        float(np.max(chroma[baseline_index])),
    )
    neutral_limit = 1e-12 * baseline_scale
    lightness_limit = max(
        1e-8, 1e-8 * float(np.max(np.abs(lightness[baseline_index])))
    )
    saturation = np.stack([
        _saturation(lightness[index], chroma[index], neutral_limit, lightness_limit)
        for index in range(control_count)
    ])

    baseline_undefined = ~np.isfinite(saturation[baseline_index])
    baseline_binned = ~baseline_undefined
    if not np.any(baseline_binned):
        raise ValueError("No reference pixels have a defined saturation coordinate")

    saturation_bins, saturation_bin_counts, saturation_bin_medians = (
        _equal_population_bins(saturation[baseline_index, baseline_binned], BIN_COUNT)
    )
    saturation_lightness_bins, saturation_lightness_bin_counts, saturation_lightness_bin_medians = (
        _equal_population_bins(lightness[baseline_index, baseline_binned], BIN_COUNT)
    )
    chroma_bins, chroma_bin_counts, chroma_bin_medians = _equal_population_bins(
        chroma[baseline_index], BIN_COUNT
    )
    chroma_lightness_bins, chroma_lightness_bin_counts, chroma_lightness_bin_medians = (
        _equal_population_bins(lightness[baseline_index], BIN_COUNT)
    )
    baseline_bin_indices = np.column_stack((saturation_bins, saturation_lightness_bins))
    baseline_chroma_bin_indices = np.column_stack((chroma_bins, chroma_lightness_bins))

    (
        saturation_trends,
        saturation_coordinate_change,
        saturation_lightness_change,
        cell_saturation_medians,
        cell_saturation_hk_medians,
        saturation_cell_counts,
    ) = _coordinate_trends(
        control_values,
        baseline_index,
        lightness[:, baseline_binned],
        chroma[:, baseline_binned],
        saturation[:, baseline_binned],
        saturation_bins,
        saturation_lightness_bins,
        len(saturation_bin_counts),
        "saturation",
    )
    (
        chroma_trends,
        _,
        chroma_lightness_change,
        cell_chroma_medians,
        cell_chroma_hk_medians,
        chroma_cell_counts,
    ) = _coordinate_trends(
        control_values,
        baseline_index,
        lightness,
        chroma,
        chroma,
        chroma_bins,
        chroma_lightness_bins,
        len(chroma_bin_counts),
        "chroma",
    )
    image_summary = _image_summaries(
        control_values,
        baseline_index,
        rgb,
        lightness,
        saturation,
        finite_rgb_common,
        baseline_binned,
        alpha,
    )
    undefined_rows = _undefined_saturation_rows(
        control_values,
        baseline_index,
        baseline_undefined,
        lightness,
        saturation,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "summary.csv", image_summary)
    _write_csv(output_dir / "saturation-coordinate-trends.csv", saturation_trends)
    _write_csv(output_dir / "chroma-coordinate-trends.csv", chroma_trends)
    _write_csv(output_dir / "undefined-saturation.csv", undefined_rows)
    _plot_change_heatmaps(
        output_dir, control_values, control_name, saturation_lightness_change,
        saturation_bin_medians, saturation_lightness_bin_medians,
        "modCAM16 lightness change by baseline coordinate",
        "Median ΔJ_A", "lightness-change-heatmaps.png",
    )
    _plot_change_heatmaps(
        output_dir, control_values, control_name, saturation_coordinate_change,
        saturation_bin_medians, saturation_lightness_bin_medians,
        "modCAM16 saturation change by baseline coordinate",
        "Median Δsaturation", "saturation-change-heatmaps.png",
    )
    finite_lightness_lifts = np.concatenate((
        saturation_lightness_change[np.isfinite(saturation_lightness_change)],
        chroma_lightness_change[np.isfinite(chroma_lightness_change)],
    ))
    lift_color_limit = float(np.quantile(np.abs(finite_lightness_lifts), 0.98))
    if lift_color_limit == 0.0:
        lift_color_limit = 1e-12
    saturation_binned_plot = _plot_binned_lightness_change(
        output_dir,
        control_values,
        control_name,
        viewing_reference_nits,
        saturation_lightness_change,
        lightness[:, baseline_binned]
        - lightness[baseline_index, baseline_binned][None, :],
        cell_saturation_medians,
        cell_saturation_hk_medians,
        saturation_cell_counts,
        saturation_bins,
        saturation_lightness_bins,
        "saturation",
        lift_color_limit,
        "saturation-lightness-binned.png",
    )
    chroma_binned_plot = _plot_binned_lightness_change(
        output_dir,
        control_values,
        control_name,
        viewing_reference_nits,
        chroma_lightness_change,
        lightness - lightness[baseline_index][None, :],
        cell_chroma_medians,
        cell_chroma_hk_medians,
        chroma_cell_counts,
        chroma_bins,
        chroma_lightness_bins,
        "chroma",
        lift_color_limit,
        "chroma-lightness-binned.png",
    )

    binned_pixel_indices = pixel_indices[baseline_binned]
    np.savez_compressed(
        output_dir / "pixel-trends.npz",
        control_value=np.asarray(control_values, dtype=np.float64),
        baseline_value=np.asarray(baseline_value, dtype=np.float64),
        width=np.asarray(width, dtype=np.int32),
        height=np.asarray(height, dtype=np.int32),
        pixel_indices=pixel_indices.astype(np.int64),
        binned_pixel_indices=binned_pixel_indices.astype(np.int64),
        baseline_bin_indices=baseline_bin_indices.astype(np.int16),
        baseline_chroma_bin_indices=baseline_chroma_bin_indices.astype(np.int16),
        baseline_saturation=saturation[baseline_index, baseline_binned],
        baseline_chroma=chroma[baseline_index, baseline_binned],
        baseline_lightness=lightness[baseline_index, baseline_binned],
        saturation=saturation[:, baseline_binned],
        chroma=chroma[:, baseline_binned],
        lightness=lightness[:, baseline_binned],
        chroma_binned_pixel_indices=pixel_indices.astype(np.int64),
        chroma_plot_chroma=chroma,
        chroma_plot_lightness=lightness,
        undefined_baseline_pixel_indices=pixel_indices[baseline_undefined].astype(np.int64),
        undefined_baseline_lightness=lightness[:, baseline_undefined],
        saturation_bin_counts=saturation_bin_counts.astype(np.int64),
        chroma_bin_counts=chroma_bin_counts.astype(np.int64),
        lightness_bin_counts=saturation_lightness_bin_counts.astype(np.int64),
        chroma_lightness_bin_counts=chroma_lightness_bin_counts.astype(np.int64),
        saturation_bin_medians=saturation_bin_medians,
        chroma_bin_medians=chroma_bin_medians,
        lightness_bin_medians=saturation_lightness_bin_medians,
        chroma_lightness_bin_medians=chroma_lightness_bin_medians,
    )

    alpha_summary = {"channels_present": False}
    if alpha is not None:
        alpha_finite_by_control = np.isfinite(alpha)
        alpha_finite_common = alpha_finite_by_control.all(axis=0)
        alpha_summary = {
            "channels_present": True,
            "finite_pixels_at_every_control_value": int(np.count_nonzero(alpha_finite_common)),
            "nonfinite_pixels_by_control_value": {
                f"{value:g}": int(pixel_count - alpha_finite_by_control[index].sum())
                for index, value in enumerate(control_values)
            },
            "baseline_min": (
                float(np.min(alpha[baseline_index][alpha_finite_common]))
                if np.any(alpha_finite_common) else None
            ),
            "baseline_max": (
                float(np.max(alpha[baseline_index][alpha_finite_common]))
                if np.any(alpha_finite_common) else None
            ),
            "max_abs_change_by_control_value": (
                [
                    float(np.max(np.abs(alpha[index][alpha_finite_common]
                                         - alpha[baseline_index][alpha_finite_common])))
                    for index in range(control_count)
                ]
                if np.any(alpha_finite_common) else [None] * control_count
            ),
        }

    analysis_metadata = {
        "dataset_name": dataset_metadata.get("dataset_name", dataset_dir.name),
        "control_name": control_name,
        "baseline_value": baseline_value,
        "control_values": list(control_values),
        "input_rgb": dataset_metadata["input_rgb"],
        "modcam16_reference_nits": viewing_reference_nits,
        "image_dimensions": {"width": width, "height": height},
        "data_window": records[0][2]["data_window"],
        "display_window": records[0][2]["display_window"],
        "coordinate_formula": (
            "J_A, raw C=hypot(a,b), saturation=C/abs(J_A); only the saturation "
            "plot x coordinate is compressed"
        ),
        "neutral_chroma_threshold": neutral_limit,
        "near_zero_lightness_threshold": lightness_limit,
        "baseline_saturation_bin_medians": saturation_bin_medians.tolist(),
        "baseline_chroma_bin_medians": chroma_bin_medians.tolist(),
        "baseline_lightness_bin_medians": saturation_lightness_bin_medians.tolist(),
        "sample_counts": {
            "total_pixels": pixel_count,
            "finite_rgb_at_every_control_value": int(finite_rgb_common.sum()),
            "finite_modcam16_at_every_control_value": int(
                np.count_nonzero(common_appearance_valid)
            ),
            "saturation_plot_pixels": int(np.count_nonzero(baseline_binned)),
            "chroma_plot_pixels": int(lightness.shape[1]),
            "undefined_baseline_saturation": int(np.count_nonzero(baseline_undefined)),
            "nonfinite_rgb_pixels": int(pixel_count - finite_rgb_common.sum()),
            "invalid_appearance_pixels": invalid_appearance_positions,
            "nonfinite_rgb_by_control_value": {
                f"{value:g}": int(pixel_count - finite_rgb_by_control[index].sum())
                for index, value in enumerate(control_values)
            },
            "invalid_appearance_by_control_value": {
                f"{value:g}": invalid_appearance_by_control[index]
                for index, value in enumerate(control_values)
            },
        },
        "saturation_bins": {
            "requested_per_axis": BIN_COUNT,
            "actual_saturation_bins": len(saturation_bin_counts),
            "actual_lightness_bins": len(saturation_lightness_bin_counts),
            "saturation_bin_counts": saturation_bin_counts.tolist(),
            "lightness_bin_counts": saturation_lightness_bin_counts.tolist(),
            "occupied_joint_cells": int(np.count_nonzero(saturation_cell_counts)),
        },
        "chroma_bins": {
            "requested_per_axis": BIN_COUNT,
            "actual_chroma_bins": len(chroma_bin_counts),
            "actual_lightness_bins": len(chroma_lightness_bin_counts),
            "chroma_bin_counts": chroma_bin_counts.tolist(),
            "lightness_bin_counts": chroma_lightness_bin_counts.tolist(),
            "occupied_joint_cells": int(np.count_nonzero(chroma_cell_counts)),
        },
        "binned_plots": {
            "saturation": saturation_binned_plot,
            "chroma": chroma_binned_plot,
            "shared_color_limit_absolute_p98": lift_color_limit,
        },
        "alpha": alpha_summary,
        "files": [
            {
                "control_value": control_value,
                "name": path.name,
                "channels": list(image["sampling"]),
                "channel_sampling": image["sampling"],
                "metadata": image["metadata"],
                "alpha_min": (
                    float(np.min(image["alpha"][np.isfinite(image["alpha"])]))
                    if image["alpha"] is not None and np.isfinite(image["alpha"]).any()
                    else None
                ),
                "alpha_max": (
                    float(np.max(image["alpha"][np.isfinite(image["alpha"])]))
                    if image["alpha"] is not None and np.isfinite(image["alpha"]).any()
                    else None
                ),
            }
            for control_value, path, image in records
        ],
        "summary": image_summary,
    }
    _write_json(output_dir / "analysis.json", analysis_metadata)
    _write_report(
        output_dir / "study.md",
        dataset_metadata,
        records,
        image_summary,
        {"neutral": neutral_limit, "lightness": lightness_limit},
        analysis_metadata["sample_counts"],
        analysis_metadata["saturation_bins"],
        analysis_metadata["binned_plots"],
        analysis_metadata["chroma_bins"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    _analyze(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
