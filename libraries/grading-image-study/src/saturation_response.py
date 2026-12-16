"""Measure saturation-slider response curves across baseline hue directions."""

import argparse
import csv
import json
import mmap
import tempfile
from pathlib import Path

import OpenEXR
import numpy as np

import chart_study
import chart_statistics
import saturation_response_report
from study import _repair_adobe_xmp_prefix, _window_bounds


IMAGE_COUNT = 9
HUE_BIN_COUNT = 24
HUE_BIN_WIDTH = 360.0 / HUE_BIN_COUNT
SATURATION_BIN_COUNT = chart_statistics.RANK_BIN_COUNT
JA_SHIFT_BIN_COUNT = 9
JA_SHIFT_MINIMUM = 0.0
JA_SHIFT_MAXIMUM = 200.0
HUE_SHIFT_MINIMUM_CHROMA = 1.0
INVALID_BIN = np.uint8(255)


def _read_catalog(dataset_dir):
    catalog_path = dataset_dir / "metadata.json"
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to read dataset catalog {catalog_path}: {error}") from error

    if not isinstance(catalog, dict):
        raise ValueError(f"{catalog_path}: catalog must be a JSON object")
    dataset_name = catalog.get("dataset_name", dataset_dir.name)
    control_name = catalog.get("control_name")
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError(f"{catalog_path}: dataset_name must be nonempty")
    if not isinstance(control_name, str) or not control_name.strip():
        raise ValueError(f"{catalog_path}: control_name must be nonempty")
    if catalog.get("input_encoding") != chart_study.EXPECTED_ENCODING:
        raise ValueError(
            f"{catalog_path}: input_encoding must be {chart_study.EXPECTED_ENCODING!r}"
        )

    baseline_value = chart_study._number(catalog.get("baseline_value"), "baseline_value")
    if baseline_value != 0.0:
        raise ValueError(f"{catalog_path}: baseline_value must be 0")
    viewing_reference_nits = chart_study._number(
        catalog.get("viewing_reference_nits", 203.0), "viewing_reference_nits"
    )
    if viewing_reference_nits <= 0.0:
        raise ValueError("viewing_reference_nits must be positive")

    entries = catalog.get("images")
    if not isinstance(entries, list) or len(entries) != IMAGE_COUNT:
        raise ValueError(f"The saturation response catalog must list exactly {IMAGE_COUNT} EXR files")

    root = dataset_dir.resolve()
    records = []
    values = set()
    listed_paths = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"images[{index}] must be an object")
        value = chart_study._number(entry.get("value"), f"images[{index}].value")
        filename = entry.get("file")
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"images[{index}].file must be a nonempty filename")
        path = (dataset_dir / filename).resolve()
        if path.parent != root:
            raise ValueError("Image paths must refer to files in the dataset folder")
        if path.suffix.casefold() != ".exr":
            raise ValueError(f"{filename}: expected an EXR filename")
        if value in values:
            raise ValueError(f"Duplicate control value {value:g}")
        if path in listed_paths:
            raise ValueError(f"Duplicate image path {filename}")
        if not path.is_file():
            raise ValueError(f"EXR file does not exist: {filename}")
        values.add(value)
        listed_paths.add(path)
        records.append((value, path))

    if baseline_value not in values:
        raise ValueError("The catalog must include an image for baseline value 0")
    actual_paths = {
        path.resolve()
        for path in dataset_dir.iterdir()
        if path.is_file() and path.suffix.casefold() == ".exr"
    }
    if actual_paths != listed_paths:
        raise ValueError("The dataset must contain exactly the nine catalogued EXRs")

    records.sort(key=lambda record: record[0])
    return {
        "dataset_name": dataset_name.strip(),
        "control_name": control_name.strip(),
        "baseline_value": baseline_value,
        "viewing_reference_nits": viewing_reference_nits,
        "input_encoding": catalog["input_encoding"],
    }, records


def _image_shape(path):
    """Read image dimensions and reject unsupported multi-part EXRs."""
    try:
        with path.open("rb") as source:
            with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as data:
                _repair_adobe_xmp_prefix(data, path)
                with OpenEXR.File(data, separate_channels=True) as exr:
                    if len(exr.parts) != 1:
                        raise ValueError(f"{path.name}: expected a single-part EXR")
                    bounds = _window_bounds(exr.parts[0].header, "dataWindow")
                    if not isinstance(bounds, tuple) or len(bounds) != 2:
                        raise ValueError(f"{path.name}: missing or invalid dataWindow")
                    lower, upper = bounds
                    width = upper[0] - lower[0] + 1
                    height = upper[1] - lower[1] + 1
                    if width <= 0 or height <= 0:
                        raise ValueError(f"{path.name}: invalid dataWindow dimensions")
                    return height, width
    except (OSError, RuntimeError) as error:
        raise ValueError(f"{path}: unable to read EXR header: {error}") from error


def _create_features(path, label, pixel_count, shape, directory, conversion,
                     viewing_reference_nits, thresholds=None, expected_windows=None):
    features = {
        name: np.memmap(
            directory / f"{label}-{name}.dat",
            mode="w+",
            dtype=np.float64,
            shape=(pixel_count,),
        )
        for name in chart_statistics.METRICS
    }

    def store_chunk(start, stop, xyz):
        neutral_limit, lightness_limit = thresholds or (0.0, 0.0)
        coordinates = chart_study._coordinates(
            xyz, conversion, viewing_reference_nits, neutral_limit, lightness_limit
        )
        for name in chart_statistics.METRICS:
            features[name][start:stop] = coordinates[name]

    info = chart_study._process_exr(path, shape, expected_windows, store_chunk)
    for feature in features.values():
        feature.flush()
    return features, info


def _baseline_groups(baseline):
    pixel_count = baseline["lightness"].size
    hue_labels = np.full(pixel_count, INVALID_BIN, dtype=np.uint8)
    source_saturation_labels = np.full(pixel_count, INVALID_BIN, dtype=np.uint8)
    hue = baseline["hue"]
    source_saturation = baseline["saturation"]
    valid = np.isfinite(hue) & np.isfinite(source_saturation)
    if not np.any(valid):
        raise ValueError("The baseline contains no pixels with defined hue and saturation")

    hue_labels[valid] = np.minimum(
        np.floor(hue[valid] / HUE_BIN_WIDTH).astype(np.uint8), HUE_BIN_COUNT - 1
    )
    hue_bins = []
    saturation_bins = []
    for hue_index in range(HUE_BIN_COUNT):
        indices = np.flatnonzero(hue_labels == hue_index)
        values = np.asarray(source_saturation[indices], dtype=np.float64)
        local_labels, axis = chart_statistics._rank_bins(values)
        source_saturation_labels[indices] = local_labels
        hue_bins.append({
            "bin": hue_index,
            "lower_degrees": hue_index * HUE_BIN_WIDTH,
            "upper_degrees": (hue_index + 1) * HUE_BIN_WIDTH,
            "center_degrees": (hue_index + 0.5) * HUE_BIN_WIDTH,
            "pixel_count": int(indices.size),
        })
        for item in axis["bins"]:
            saturation_bins.append({
                "hue_bin": hue_index,
                "saturation_bin": item["bin"],
                "minimum": item["minimum"],
                "maximum": item["maximum"],
                "median": item["median"],
                "baseline_count": item["count"],
            })

    codes = np.full(pixel_count, HUE_BIN_COUNT * SATURATION_BIN_COUNT, dtype=np.uint16)
    grouped = valid & (source_saturation_labels != INVALID_BIN)
    codes[grouped] = (
        hue_labels[grouped].astype(np.uint16) * SATURATION_BIN_COUNT
        + source_saturation_labels[grouped].astype(np.uint16)
    )
    code_limit = HUE_BIN_COUNT * SATURATION_BIN_COUNT
    counts = np.bincount(codes, minlength=code_limit + 1)
    order = np.argsort(codes, kind="stable").astype(np.uint32)
    offsets = np.empty(code_limit + 2, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    return hue_bins, saturation_bins, order, offsets, int(np.count_nonzero(grouped))


def _baseline_hue_shift_groups(baseline):
    """Group eligible baseline pixels by equal-population J_A and hue bins."""
    lightness = baseline["lightness"]
    chroma = baseline["chroma"]
    hue = baseline["hue"]
    eligible = np.isfinite(lightness) & np.isfinite(chroma) & np.isfinite(hue)
    eligible &= (lightness >= JA_SHIFT_MINIMUM) & (lightness <= JA_SHIFT_MAXIMUM)
    eligible &= chroma >= HUE_SHIFT_MINIMUM_CHROMA
    if not np.any(eligible):
        raise ValueError(
            "The baseline has no defined hues with J_A in [0, 200] and chroma C >= 1"
        )

    lightness_labels = np.full(lightness.size, INVALID_BIN, dtype=np.uint8)
    labels, lightness_axis = chart_statistics._rank_bins(
        np.asarray(lightness[eligible], dtype=np.float64), JA_SHIFT_BIN_COUNT
    )
    lightness_labels[eligible] = labels
    ja_bins = list(lightness_axis["bins"])
    while len(ja_bins) < JA_SHIFT_BIN_COUNT:
        ja_bins.append({
            "bin": len(ja_bins),
            "count": 0,
            "minimum": None,
            "maximum": None,
            "median": None,
        })

    hue_labels = np.full(lightness.size, INVALID_BIN, dtype=np.uint8)
    hue_labels[eligible] = np.minimum(
        np.floor(hue[eligible] / HUE_BIN_WIDTH).astype(np.uint8), HUE_BIN_COUNT - 1
    )
    hue_bins = [
        {
            "bin": hue_index,
            "lower_degrees": hue_index * HUE_BIN_WIDTH,
            "upper_degrees": (hue_index + 1) * HUE_BIN_WIDTH,
            "center_degrees": (hue_index + 0.5) * HUE_BIN_WIDTH,
        }
        for hue_index in range(HUE_BIN_COUNT)
    ]

    code_limit = JA_SHIFT_BIN_COUNT * HUE_BIN_COUNT
    codes = np.full(lightness.size, code_limit, dtype=np.uint16)
    grouped = eligible & (lightness_labels != INVALID_BIN)
    codes[grouped] = (
        lightness_labels[grouped].astype(np.uint16) * HUE_BIN_COUNT
        + hue_labels[grouped].astype(np.uint16)
    )
    counts = np.bincount(codes, minlength=code_limit + 1)
    order = np.argsort(codes, kind="stable").astype(np.uint32)
    offsets = np.empty(code_limit + 2, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    return ja_bins, hue_bins, order, offsets, int(np.count_nonzero(grouped))


def _stats(values):
    if values.size == 0:
        return None, None, None
    p10, median, p90 = np.quantile(values, (0.1, 0.5, 0.9))
    return float(p10), float(median), float(p90)


def _curve_rows(control_value, baseline, current_lightness, current_saturation,
                saturation_bins, order, offsets):
    saturation_rows = []
    lightness_rows = []
    for item in saturation_bins:
        hue_index = item["hue_bin"]
        saturation_index = item["saturation_bin"]
        code = hue_index * SATURATION_BIN_COUNT + saturation_index
        indices = order[offsets[code]:offsets[code + 1]]
        base_lightness = np.asarray(baseline["lightness"][indices])
        current_light = np.asarray(current_lightness[indices])
        valid_lightness = np.isfinite(base_lightness) & np.isfinite(current_light)
        delta_lightness = current_light[valid_lightness] - base_lightness[valid_lightness]
        light_p10, light_median, light_p90 = _stats(delta_lightness)
        lightness_rows.append({
            "control_value": control_value,
            **item,
            "valid_pair_count": int(delta_lightness.size),
            "delta_ja_p10": light_p10,
            "delta_ja_median": light_median,
            "delta_ja_p90": light_p90,
        })

        current_sat = np.asarray(current_saturation[indices])
        valid_saturation = np.isfinite(current_sat)
        dest_p10, dest_median, dest_p90 = _stats(current_sat[valid_saturation])
        saturation_rows.append({
            "control_value": control_value,
            **item,
            "valid_pair_count": int(np.count_nonzero(valid_saturation)),
            "destination_saturation_p10": dest_p10,
            "destination_saturation_median": dest_median,
            "destination_saturation_p90": dest_p90,
        })
    return saturation_rows, lightness_rows


def _hue_shift_rows(control_value, baseline_hue, current_hue, ja_bins, hue_bins,
                    order, offsets):
    rows = []
    for ja_bin in ja_bins:
        for hue_bin in hue_bins:
            code = ja_bin["bin"] * HUE_BIN_COUNT + hue_bin["bin"]
            indices = order[offsets[code]:offsets[code + 1]]
            source_hue = np.asarray(baseline_hue[indices])
            destination_hue = np.asarray(current_hue[indices])
            valid = np.isfinite(source_hue) & np.isfinite(destination_hue)
            delta = chart_study.hue_delta(destination_hue[valid], source_hue[valid])
            statistics = chart_statistics._metric_statistics(delta, "hue")
            rows.append({
                "control_value": control_value,
                "ja_bin": ja_bin["bin"],
                "ja_minimum": ja_bin["minimum"],
                "ja_maximum": ja_bin["maximum"],
                "ja_median": ja_bin["median"],
                "hue_bin": hue_bin["bin"],
                "hue_lower_degrees": hue_bin["lower_degrees"],
                "hue_upper_degrees": hue_bin["upper_degrees"],
                "hue_center_degrees": hue_bin["center_degrees"],
                "baseline_count": int(indices.size),
                "valid_pair_count": statistics["hue_valid_count"],
                "delta_hue_circular_center": statistics["delta_hue_circular_center"],
                "delta_hue_p10": statistics["delta_hue_p10"],
                "delta_hue_median": statistics["delta_hue_median"],
                "delta_hue_p90": statistics["delta_hue_p90"],
            })
    return rows


def _write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def analyze(dataset_dir, output_dir):
    """Produce saturation, lightness, and hue response curves from a nine-image sweep."""
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    catalog, records = _read_catalog(dataset_dir)
    baseline_path = dict(records)[catalog["baseline_value"]]
    shape = _image_shape(baseline_path)
    height, width = shape
    pixel_count = height * width
    output_dir.mkdir(parents=True, exist_ok=True)

    saturation_rows = []
    lightness_rows = []
    hue_shift_rows = []
    files = []
    control_counts = []
    with tempfile.TemporaryDirectory(prefix="saturation-response-", dir=output_dir) as temporary:
        temporary_dir = Path(temporary)
        conversion = chart_study._conversion_matrix()
        baseline, baseline_info = _create_features(
            baseline_path, "baseline", pixel_count, shape, temporary_dir,
            conversion, catalog["viewing_reference_nits"],
        )
        neutral_limit, lightness_limit = chart_study._baseline_thresholds(baseline)
        chart_study._finish_reference(baseline, neutral_limit, lightness_limit)
        expected_windows = {
            name: baseline_info[name] for name in ("data_window", "display_window")
        }
        hue_bins, saturation_bins, order, offsets, eligible_count = _baseline_groups(
            baseline
        )
        ja_shift_bins, shift_hue_bins, shift_order, shift_offsets, shift_eligible_count = (
            _baseline_hue_shift_groups(baseline)
        )

        for image_index, (control_value, path) in enumerate(records):
            if control_value == catalog["baseline_value"]:
                current = baseline
                image_info = baseline_info
            else:
                current, image_info = _create_features(
                    path, f"control-{image_index}", pixel_count, shape, temporary_dir,
                    conversion, catalog["viewing_reference_nits"],
                    (neutral_limit, lightness_limit), expected_windows,
                )
            current_lightness = current["lightness"]
            current_saturation = current["saturation"]
            saturation_for_control, lightness_for_control = _curve_rows(
                control_value, baseline, current_lightness, current_saturation,
                saturation_bins, order, offsets,
            )
            saturation_rows.extend(saturation_for_control)
            lightness_rows.extend(lightness_for_control)
            hue_shift_for_control = _hue_shift_rows(
                control_value, baseline["hue"], current["hue"],
                ja_shift_bins, shift_hue_bins, shift_order, shift_offsets,
            )
            hue_shift_rows.extend(hue_shift_for_control)
            control_counts.append({
                "control_value": control_value,
                "saturation_valid_pairs": int(sum(row["valid_pair_count"]
                                                   for row in saturation_for_control)),
                "lightness_valid_pairs": int(sum(row["valid_pair_count"]
                                                  for row in lightness_for_control)),
                "hue_shift_valid_pairs": int(sum(row["valid_pair_count"]
                                                  for row in hue_shift_for_control)),
            })
            files.append({
                "control_value": control_value,
                "name": path.name,
                "width": image_info["width"],
                "height": image_info["height"],
                "channels": image_info["channels"],
                "channel_types": image_info["channel_types"],
                "channel_sampling": image_info["channel_sampling"],
                "compression": image_info["compression"],
                "metadata": image_info["metadata"],
                "data_window": image_info["data_window"],
                "display_window": image_info["display_window"],
            })
            if current is not baseline:
                del current

        analysis = {
            "schema_version": 1,
            **catalog,
            "control_values": [value for value, _path in records],
            "width": width,
            "height": height,
            "files": files,
            "hue_bins": hue_bins,
            "source_saturation_bins": saturation_bins,
            "hue_shift": {
                "ja_minimum": JA_SHIFT_MINIMUM,
                "ja_maximum": JA_SHIFT_MAXIMUM,
                "ja_bin_count_requested": JA_SHIFT_BIN_COUNT,
                "ja_bin_strategy": "tie-preserving equal-population rank bins over eligible baseline J_A values",
                "ja_bins": ja_shift_bins,
                "hue_bin_count": HUE_BIN_COUNT,
                "hue_bin_width_degrees": HUE_BIN_WIDTH,
                "baseline_minimum_chroma": HUE_SHIFT_MINIMUM_CHROMA,
                "baseline_eligible_pixels": shift_eligible_count,
                "hue_delta": "shortest signed destination-minus-baseline rotation in [-180, 180) degrees",
                "summary": "wrap-aware median and p10-p90 interval per slider, J_A bin, and baseline hue bin",
            },
            "curve_bin_count_requested": SATURATION_BIN_COUNT,
            "curve_bin_strategy": "tie-preserving equal-population bins within each 15-degree baseline hue sector",
            "baseline_valid_curve_pixels": eligible_count,
            "sample_counts_by_control": control_counts,
            "neutral_chroma_threshold": neutral_limit,
            "near_zero_lightness_threshold": lightness_limit,
            "coordinate_formula": {
                "source_hue": "baseline atan2(b, a), wrapped to [0, 360) degrees",
                "source_saturation": "baseline C / abs(J_A)",
                "destination_saturation": "current C / abs(J_A), with neutral samples assigned zero",
                "delta_ja": "current J_A minus baseline J_A",
                "viewing_reference_nits": catalog["viewing_reference_nits"],
            },
        }

        saturation_fields = (
            "control_value", "hue_bin", "hue_lower_degrees", "hue_upper_degrees",
            "hue_center_degrees", "saturation_bin", "source_saturation_min",
            "source_saturation_max", "source_saturation_median", "baseline_count",
            "valid_pair_count", "destination_saturation_p10",
            "destination_saturation_median", "destination_saturation_p90",
        )
        lightness_fields = (
            "control_value", "hue_bin", "hue_lower_degrees", "hue_upper_degrees",
            "hue_center_degrees", "saturation_bin", "source_saturation_min",
            "source_saturation_max", "source_saturation_median", "baseline_count",
            "valid_pair_count", "delta_ja_p10", "delta_ja_median", "delta_ja_p90",
        )
        hue_shift_fields = (
            "control_value", "ja_bin", "ja_minimum", "ja_maximum", "ja_median",
            "hue_bin", "hue_lower_degrees", "hue_upper_degrees",
            "hue_center_degrees", "baseline_count", "valid_pair_count",
            "delta_hue_circular_center", "delta_hue_p10", "delta_hue_median",
            "delta_hue_p90",
        )
        for row in saturation_rows:
            row.update({
                "hue_lower_degrees": hue_bins[row["hue_bin"]]["lower_degrees"],
                "hue_upper_degrees": hue_bins[row["hue_bin"]]["upper_degrees"],
                "hue_center_degrees": hue_bins[row["hue_bin"]]["center_degrees"],
                "source_saturation_min": row.pop("minimum"),
                "source_saturation_max": row.pop("maximum"),
                "source_saturation_median": row.pop("median"),
            })
        for row in lightness_rows:
            row.update({
                "hue_lower_degrees": hue_bins[row["hue_bin"]]["lower_degrees"],
                "hue_upper_degrees": hue_bins[row["hue_bin"]]["upper_degrees"],
                "hue_center_degrees": hue_bins[row["hue_bin"]]["center_degrees"],
                "source_saturation_min": row.pop("minimum"),
                "source_saturation_max": row.pop("maximum"),
                "source_saturation_median": row.pop("median"),
            })
        _write_csv(output_dir / "saturation-response-curves.csv", saturation_rows,
                   saturation_fields)
        _write_csv(output_dir / "lightness-response-curves.csv", lightness_rows,
                   lightness_fields)
        _write_csv(output_dir / "hue-shift-by-lightness.csv", hue_shift_rows,
                   hue_shift_fields)
        _write_json(output_dir / "analysis.json", analysis)
        saturation_response_report.write_report(
            output_dir, analysis, saturation_rows, lightness_rows, hue_shift_rows
        )
        return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    analyze(arguments.input_dir, arguments.output_dir)


if __name__ == "__main__":
    main()
