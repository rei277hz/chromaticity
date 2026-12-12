"""Compare paired image controls by control-zero modCAM16 hue and lightness."""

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
import saturation_by_hue_lightness_report
from study import _repair_adobe_xmp_prefix, _window_bounds


CONTROL_VALUES = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
HUE_BIN_COUNT = 24
INVALID_CODE = np.uint16(65535)
PLOT_LIGHTNESS_MIN = 0.0
PLOT_LIGHTNESS_MAX = 200.0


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

    baseline_value = chart_study._number(
        catalog.get("baseline_value"), "baseline_value"
    )
    if baseline_value != 0:
        raise ValueError(f"{catalog_path}: baseline_value must be 0")
    viewing_reference_nits = chart_study._number(
        catalog.get("viewing_reference_nits", 203.0), "viewing_reference_nits"
    )
    if viewing_reference_nits <= 0:
        raise ValueError("viewing_reference_nits must be positive")

    entries = catalog.get("images")
    if not isinstance(entries, list) or len(entries) != len(CONTROL_VALUES):
        raise ValueError("The saturation dataset catalog must list exactly nine EXR files")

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

    if values != set(CONTROL_VALUES):
        raise ValueError("The nine controls must run from -2 through +2 in 0.5 steps")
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
    }, records


def _image_shape(path):
    """Read the dimensions from the data window without decoding image pixels."""
    try:
        with path.open("rb") as source:
            with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as data:
                _repair_adobe_xmp_prefix(data, path)
                with OpenEXR.File(data, separate_channels=True) as exr:
                    if len(exr.parts) != 1:
                        raise ValueError(f"{path.name}: expected a single-part EXR")
                    header = exr.parts[0].header
                    bounds = _window_bounds(header, "dataWindow")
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


def _create_features(path, label, pixel_count, output_dir, conversion,
                     viewing_reference_nits, shape, expected_windows=None):
    features = {
        name: np.memmap(
            output_dir / f"{label}-{name}.dat",
            mode="w+",
            dtype=np.float64,
            shape=(pixel_count,),
        )
        for name in chart_study.METRICS
    }

    def store_chunk(start, stop, xyz):
        coordinates = chart_study._coordinates(
            xyz, conversion, viewing_reference_nits, 0.0, 0.0
        )
        for name in chart_study.METRICS:
            features[name][start:stop] = coordinates[name]

    info = chart_study._process_exr(path, shape, expected_windows, store_chunk)
    for feature in features.values():
        feature.flush()
    return features, info


def _bin_baseline(baseline, output_dir, neutral_limit):
    pixel_count = baseline["lightness"].size
    hue_eligible = np.memmap(
        output_dir / "hue-eligible.dat",
        mode="w+",
        dtype=np.bool_,
        shape=(pixel_count,),
    )
    saturation_eligible = np.memmap(
        output_dir / "saturation-eligible.dat",
        mode="w+",
        dtype=np.bool_,
        shape=(pixel_count,),
    )
    all_saturation_eligible = np.memmap(
        output_dir / "all-saturation-eligible.dat",
        mode="w+",
        dtype=np.bool_,
        shape=(pixel_count,),
    )
    hue_eligible_count = 0
    saturation_eligible_count = 0
    all_saturation_eligible_count = 0
    neutral_count = 0
    for start in range(0, pixel_count, chart_study.CHUNK_SIZE):
        stop = min(start + chart_study.CHUNK_SIZE, pixel_count)
        ja = baseline["lightness"][start:stop]
        chroma = baseline["chroma"][start:stop]
        hue = baseline["hue"][start:stop]
        saturation = baseline["saturation"][start:stop]
        neutral = np.isfinite(ja) & np.isfinite(chroma) & (chroma <= neutral_limit)
        neutral_count += int(np.count_nonzero(neutral))
        valid_saturation = np.isfinite(ja) & np.isfinite(saturation)
        in_lightness_range = (
            (ja >= PLOT_LIGHTNESS_MIN) & (ja <= PLOT_LIGHTNESS_MAX)
        )
        valid_hue = valid_saturation & np.isfinite(hue)
        plot_saturation = valid_saturation & in_lightness_range
        plot_hue = valid_hue & in_lightness_range
        all_saturation_eligible[start:stop] = valid_saturation
        saturation_eligible[start:stop] = plot_saturation
        hue_eligible[start:stop] = plot_hue
        all_saturation_eligible_count += int(np.count_nonzero(valid_saturation))
        saturation_eligible_count += int(np.count_nonzero(plot_saturation))
        hue_eligible_count += int(np.count_nonzero(plot_hue))
    hue_eligible.flush()
    saturation_eligible.flush()
    all_saturation_eligible.flush()

    if hue_eligible_count == 0 or saturation_eligible_count == 0:
        raise ValueError(
            "The control=0 image has no valid samples in the requested J_A range"
        )

    hue_positions = np.flatnonzero(hue_eligible)
    lightness_values = np.asarray(baseline["lightness"][hue_positions])
    lightness_labels, lightness_axes = chart_statistics._rank_bins(lightness_values)
    del lightness_values

    hue_labels = np.full(hue_eligible_count, chart_statistics.INVALID_BIN, dtype=np.uint8)
    hue_values = np.remainder(
        np.asarray(baseline["hue"][hue_positions]), 360.0
    )
    hue_labels[:] = np.minimum(
        np.floor(hue_values / (360.0 / HUE_BIN_COUNT)).astype(np.uint8),
        HUE_BIN_COUNT - 1,
    )
    del hue_values

    lightness_count = lightness_axes["actual_bin_count"]
    cell_count = HUE_BIN_COUNT * lightness_count
    codes = np.memmap(
        output_dir / "baseline-codes.dat",
        mode="w+",
        dtype=np.uint16,
        shape=(pixel_count,),
    )
    codes[:] = INVALID_CODE
    codes[hue_positions] = (
        hue_labels.astype(np.uint16) * lightness_count
        + lightness_labels.astype(np.uint16)
    )
    codes.flush()
    baseline_counts = np.bincount(
        np.asarray(codes[codes != INVALID_CODE], dtype=np.int64),
        minlength=cell_count,
    )
    saturation_positions = np.flatnonzero(saturation_eligible)
    saturation_lightness_values = np.asarray(
        baseline["lightness"][saturation_positions]
    )
    saturation_lightness_labels, saturation_lightness_axes = chart_statistics._rank_bins(
        saturation_lightness_values
    )
    del saturation_lightness_values
    saturation_values = np.asarray(baseline["saturation"][saturation_positions])
    saturation_labels, saturation_axes = chart_statistics._rank_bins(saturation_values)
    del saturation_values

    saturation_count = saturation_axes["actual_bin_count"]
    saturation_lightness_count = saturation_lightness_axes["actual_bin_count"]
    saturation_codes = np.memmap(
        output_dir / "baseline-saturation-codes.dat",
        mode="w+",
        dtype=np.uint16,
        shape=(pixel_count,),
    )
    saturation_codes[:] = INVALID_CODE
    saturation_codes[saturation_positions] = (
        saturation_labels.astype(np.uint16) * saturation_lightness_count
        + saturation_lightness_labels.astype(np.uint16)
    )
    saturation_codes.flush()
    saturation_cell_count = saturation_count * saturation_lightness_count
    saturation_counts = np.bincount(
        np.asarray(saturation_codes[saturation_codes != INVALID_CODE], dtype=np.int64),
        minlength=saturation_cell_count,
    )
    hue_bins = [
        {
            "bin": index,
            "lower_degrees": float(index * 15.0),
            "upper_degrees": float((index + 1) * 15.0),
        }
        for index in range(HUE_BIN_COUNT)
    ]
    del hue_positions, hue_labels, lightness_labels
    del saturation_positions, saturation_labels, saturation_lightness_labels
    return (
        hue_eligible, codes, baseline_counts, hue_bins, lightness_axes,
        saturation_eligible, all_saturation_eligible, saturation_codes,
        saturation_counts, saturation_axes, saturation_lightness_axes,
        hue_eligible_count, saturation_eligible_count,
        all_saturation_eligible_count, neutral_count,
    )


def _cell_rows(control_value, deltas, codes, baseline_counts, hue_bins,
               lightness_bins):
    summary_values = np.asarray(deltas[np.isfinite(deltas)])
    valid_count = int(summary_values.size)
    summary_quantiles = (
        np.quantile(summary_values, (0.1, 0.5, 0.9))
        if valid_count
        else (None, None, None)
    )
    summary = {
        "control_value": control_value,
        "valid_pair_count": valid_count,
        "delta_saturation_p10": _float_or_none(summary_quantiles[0]),
        "delta_saturation_median": _float_or_none(summary_quantiles[1]),
        "delta_saturation_p90": _float_or_none(summary_quantiles[2]),
        "positive_count": int(np.count_nonzero(summary_values > 0.0)),
        "negative_count": int(np.count_nonzero(summary_values < 0.0)),
        "zero_count": int(np.count_nonzero(summary_values == 0.0)),
    }

    valid = np.isfinite(deltas) & (codes != INVALID_CODE)
    valid_codes = np.asarray(codes[valid], dtype=np.uint16)
    valid_deltas = np.asarray(deltas[valid])
    cell_valid_count = int(valid_codes.size)
    cell_count = HUE_BIN_COUNT * len(lightness_bins)
    cell_ranges = [(0, 0)] * cell_count
    order = np.empty(0, dtype=np.int64)
    if cell_valid_count:
        order = np.argsort(valid_codes, kind="stable")
        sorted_codes = valid_codes[order]
        starts = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
        stops = np.r_[starts[1:], cell_valid_count]
        for start, stop in zip(starts, stops):
            cell_ranges[int(sorted_codes[start])] = (int(start), int(stop))

    rows = []
    lightness_count = len(lightness_bins)
    for hue_bin, hue in enumerate(hue_bins):
        for lightness_bin, lightness in enumerate(lightness_bins):
            cell_code = hue_bin * lightness_count + lightness_bin
            start, stop = cell_ranges[cell_code]
            values = (
                valid_deltas[order[start:stop]]
                if stop > start
                else np.empty(0, dtype=np.float64)
            )
            quantiles = np.quantile(values, (0.1, 0.5, 0.9)) if values.size else (None, None, None)
            rows.append({
                "control_value": control_value,
                "hue_bin": hue_bin,
                "hue_lower_degrees": hue["lower_degrees"],
                "hue_upper_degrees": hue["upper_degrees"],
                "lightness_bin": lightness_bin,
                "lightness_min": lightness["minimum"],
                "lightness_max": lightness["maximum"],
                "lightness_median": lightness["median"],
                "baseline_count": int(baseline_counts[cell_code]),
                "valid_pair_count": int(values.size),
                "delta_saturation_p10": _float_or_none(quantiles[0]),
                "delta_saturation_median": _float_or_none(quantiles[1]),
                "delta_saturation_p90": _float_or_none(quantiles[2]),
            })
    del valid_codes, valid_deltas
    return summary, rows


def _coordinate_cell_rows(control_value, deltas, codes, baseline_counts,
                          coordinate, coordinate_bins, lightness_bins):
    valid = np.isfinite(deltas) & (codes != INVALID_CODE)
    values = np.asarray(deltas[valid])
    valid_codes = np.asarray(codes[valid], dtype=np.uint16)
    order = (
        np.argsort(valid_codes, kind="stable")
        if values.size
        else np.empty(0, dtype=np.int64)
    )
    sorted_codes = valid_codes[order]
    starts = (
        np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
        if values.size
        else np.empty(0, dtype=np.int64)
    )
    stops = np.r_[starts[1:], values.size] if values.size else starts
    ranges = {
        int(code): (int(start), int(stop))
        for code, start, stop in zip(sorted_codes[starts], starts, stops)
    }

    rows = []
    lightness_count = len(lightness_bins)
    for coordinate_bin, coordinate_entry in enumerate(coordinate_bins):
        for lightness_bin, lightness_entry in enumerate(lightness_bins):
            cell_code = coordinate_bin * lightness_count + lightness_bin
            start, stop = ranges.get(cell_code, (0, 0))
            cell_values = (
                values[order[start:stop]]
                if stop > start
                else np.empty(0, dtype=np.float64)
            )
            quantiles = (
                np.quantile(cell_values, (0.1, 0.5, 0.9))
                if cell_values.size
                else (None, None, None)
            )
            rows.append({
                "control_value": control_value,
                f"{coordinate}_bin": coordinate_bin,
                f"{coordinate}_min": coordinate_entry["minimum"],
                f"{coordinate}_max": coordinate_entry["maximum"],
                f"{coordinate}_median": coordinate_entry["median"],
                "lightness_bin": lightness_bin,
                "lightness_min": lightness_entry["minimum"],
                "lightness_max": lightness_entry["maximum"],
                "lightness_median": lightness_entry["median"],
                "baseline_count": int(baseline_counts[cell_code]),
                "valid_pair_count": int(cell_values.size),
                "delta_saturation_p10": _float_or_none(quantiles[0]),
                "delta_saturation_median": _float_or_none(quantiles[1]),
                "delta_saturation_p90": _float_or_none(quantiles[2]),
            })
    return rows


def _float_or_none(value):
    return None if value is None else float(value)


def _write_csv(path, rows):
    fields = (
        "control_value", "hue_bin", "hue_lower_degrees", "hue_upper_degrees",
        "lightness_bin", "lightness_min", "lightness_max", "lightness_median",
        "baseline_count", "valid_pair_count", "delta_saturation_p10",
        "delta_saturation_median", "delta_saturation_p90",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_coordinate_csv(path, rows, coordinate):
    fields = (
        "control_value", f"{coordinate}_bin", f"{coordinate}_min",
        f"{coordinate}_max", f"{coordinate}_median", "lightness_bin",
        "lightness_min", "lightness_max", "lightness_median", "baseline_count",
        "valid_pair_count", "delta_saturation_p10", "delta_saturation_median",
        "delta_saturation_p90",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def analyze(dataset_dir, output_dir):
    """Analyze a nine-image control sweep in paired control-zero coordinates."""
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    catalog, records = _read_catalog(dataset_dir)
    baseline_path = dict(records)[catalog["baseline_value"]]
    height, width = _image_shape(baseline_path)
    shape = (height, width)
    pixel_count = height * width
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="saturation-study-", dir=output_dir) as temp:
        temporary_dir = Path(temp)
        conversion = chart_study._conversion_matrix()
        baseline, baseline_info = _create_features(
            baseline_path, "control-zero", pixel_count, temporary_dir,
            conversion, catalog["viewing_reference_nits"], shape,
        )
        neutral_limit, lightness_limit = chart_study._baseline_thresholds(baseline)
        chart_study._finish_reference(baseline, neutral_limit, lightness_limit)
        expected_windows = {
            name: baseline_info[name] for name in ("data_window", "display_window")
        }
        (hue_eligible, codes, baseline_counts, hue_bins, lightness_axes,
         saturation_eligible, all_saturation_eligible, saturation_codes,
         saturation_counts, saturation_axes, saturation_lightness_axes,
         hue_eligible_count, saturation_eligible_count,
         all_saturation_eligible_count, neutral_count) = _bin_baseline(
             baseline, temporary_dir, neutral_limit
         )
        lightness_bins = lightness_axes["bins"]
        all_rows = []
        saturation_rows = []
        summary = []
        files = []
        for control_value, path in records:
            delta_path = temporary_dir / f"delta-{control_value:g}.dat"
            deltas = np.memmap(
                delta_path, mode="w+", dtype=np.float64, shape=(pixel_count,)
            )
            if control_value == 0.0:
                deltas[:] = np.nan
                deltas[all_saturation_eligible] = 0.0
                image_info = baseline_info
            else:
                def store_delta(start, stop, xyz):
                    coordinates = chart_study._coordinates(
                        xyz,
                        conversion,
                        catalog["viewing_reference_nits"],
                        neutral_limit,
                        lightness_limit,
                    )
                    current = coordinates["saturation"]
                    reference = baseline["saturation"][start:stop]
                    valid_pair = np.isfinite(current) & np.isfinite(reference)
                    target = deltas[start:stop]
                    target[:] = np.nan
                    target[valid_pair] = current[valid_pair] - reference[valid_pair]

                image_info = chart_study._process_exr(
                    path, shape, expected_windows, store_delta
                )
            deltas.flush()
            control_summary, rows = _cell_rows(
                control_value, deltas, codes, baseline_counts,
                hue_bins, lightness_bins,
            )
            summary.append(control_summary)
            all_rows.extend(rows)
            saturation_rows.extend(_coordinate_cell_rows(
                control_value, deltas, saturation_codes, saturation_counts,
                "saturation", saturation_axes["bins"],
                saturation_lightness_axes["bins"],
            ))
            files.append({
                "control_value": control_value,
                "name": path.name,
                "width": image_info["width"],
                "height": image_info["height"],
                "channels": image_info["channels"],
                "channel_types": image_info["channel_types"],
                "compression": image_info["compression"],
                "metadata": image_info["metadata"],
                "data_window": image_info["data_window"],
                "display_window": image_info["display_window"],
            })
            del deltas

        all_hue_count = int(np.count_nonzero(
            np.isfinite(baseline["lightness"])
            & np.isfinite(baseline["saturation"])
            & np.isfinite(baseline["hue"])
        ))
        undefined_count = max(0, pixel_count - all_hue_count - neutral_count)
        analysis = {
            **catalog,
            "control_values": list(CONTROL_VALUES),
            "width": width,
            "height": height,
            "files": files,
            "hue_bins": hue_bins,
            "lightness_bins": lightness_bins,
            "eligible_count": hue_eligible_count,
            "saturation_eligible_count": saturation_eligible_count,
            "all_saturation_eligible_count": all_saturation_eligible_count,
            "plot_lightness_range": {
                "minimum_ja": PLOT_LIGHTNESS_MIN,
                "maximum_ja": PLOT_LIGHTNESS_MAX,
                "display_scale": "J_A / 100",
                "display_minimum": PLOT_LIGHTNESS_MIN / 100.0,
                "display_maximum": PLOT_LIGHTNESS_MAX / 100.0,
            },
            "neutral_count": neutral_count,
            "undefined_count": undefined_count,
            "neutral_chroma_threshold": neutral_limit,
            "near_zero_lightness_threshold": lightness_limit,
            "axes": {"lightness": lightness_axes},
            "saturation_axes": {
                "saturation": saturation_axes,
                "lightness": saturation_lightness_axes,
            },
            "summary": summary,
            "coordinate_formula": {
                "saturation": "C / abs(J_A), with neutral samples assigned zero",
                "delta_saturation": "current saturation minus control=0 saturation",
                "hue": "atan2(b, a), wrapped to [0, 360) degrees",
                "lightness": "signed modCAM16 J_A",
            },
        }
        _write_csv(output_dir / "saturation-change-by-hue-lightness.csv", all_rows)
        _write_coordinate_csv(
            output_dir / "saturation-change-by-saturation-lightness.csv",
            saturation_rows,
            "saturation",
        )
        _write_json(output_dir / "analysis.json", analysis)
        saturation_by_hue_lightness_report.write_report(
            output_dir, analysis, all_rows, saturation_rows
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
