"""Analyze paired XYZ EXRs from an appearance-space control sweep."""

import argparse
import csv
import json
import mmap
import tempfile
from pathlib import Path

import OpenEXR
import numpy as np

from color_tools.color_core import linear, modcam16

import chart_report
import chart_statistics
from study import _repair_adobe_xmp_prefix, _text_metadata, _window_bounds


CONTROL_VALUES = tuple(range(-2, 6))
METRICS = chart_statistics.METRICS
CHUNK_SIZE = 1 << 18
EXPECTED_ENCODING = "Linear CIE XYZ D65"


def hue_delta(current, reference):
    """Return shortest signed angular deltas in [-180, 180) degrees."""
    current = np.asarray(current, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    return (current - reference + 180.0) % 360.0 - 180.0


def _number(value, description):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{description} must be a finite number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{description} must be a finite number")
    return result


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
    if catalog.get("input_encoding") != EXPECTED_ENCODING:
        raise ValueError(
            f"{catalog_path}: input_encoding must be {EXPECTED_ENCODING!r}"
        )

    baseline_value = _number(catalog.get("baseline_value"), "baseline_value")
    if baseline_value != 0.0:
        raise ValueError(f"{catalog_path}: baseline_value must be 0")
    viewing_reference_nits = _number(
        catalog.get("viewing_reference_nits", 203.0), "viewing_reference_nits"
    )
    if viewing_reference_nits <= 0.0:
        raise ValueError("viewing_reference_nits must be positive")

    entries = catalog.get("images")
    if not isinstance(entries, list) or len(entries) != len(CONTROL_VALUES):
        raise ValueError("The graded chart dataset must list exactly eight EXR files")

    root = dataset_dir.resolve()
    records = []
    values = set()
    listed_paths = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"images[{index}] must be an object")
        value = _number(entry.get("value"), f"images[{index}].value")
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
        raise ValueError("The eight controls must have values from -2 through +5")
    actual_paths = {
        path.resolve()
        for path in dataset_dir.iterdir()
        if path.is_file() and path.suffix.casefold() == ".exr"
    }
    if actual_paths != listed_paths:
        raise ValueError("The dataset must contain exactly the eight catalogued EXRs")

    records.sort(key=lambda record: record[0])
    return {
        "dataset_name": dataset_name.strip(),
        "control_name": control_name.strip(),
        "baseline_value": baseline_value,
        "viewing_reference_nits": viewing_reference_nits,
    }, records


def _compression_name(value):
    for name in (
        "NO_COMPRESSION",
        "RLE_COMPRESSION",
        "ZIPS_COMPRESSION",
        "ZIP_COMPRESSION",
        "PIZ_COMPRESSION",
        "PXR24_COMPRESSION",
        "B44_COMPRESSION",
        "B44A_COMPRESSION",
        "DWAA_COMPRESSION",
        "DWAB_COMPRESSION",
    ):
        if getattr(OpenEXR, name, object()) == value:
            return name.removesuffix("_COMPRESSION")
    return getattr(value, "name", str(value))


def _image_info(path, part, channel_names):
    header = part.header
    channels = part.channels
    planes = {}
    channel_types = {}
    sampling = {}
    reference_shape = None
    for name in channel_names:
        channel = channels[name]
        if (channel.xSampling, channel.ySampling) != (1, 1):
            raise ValueError(f"{path.name}: channel {name} must cover every pixel")
        pixels = np.asarray(channel.pixels)
        if pixels.ndim != 2 or pixels.dtype.kind != "f":
            raise ValueError(f"{path.name}: channel {name} must be a floating-point plane")
        if reference_shape is None:
            reference_shape = pixels.shape
        elif pixels.shape != reference_shape:
            raise ValueError(f"{path.name}: channel dimensions differ")
        planes[name] = pixels.reshape(-1)
        channel_types[name] = pixels.dtype.name
        sampling[name] = [int(channel.xSampling), int(channel.ySampling)]

    shape = reference_shape
    metadata = {
        key: _text_metadata(header[key])
        for key in ("colorSpace", "oiio:ColorSpace", "chromaticities")
        if key in header
    }
    compression = _compression_name(header.get("compression", "unknown"))
    info = {
        "name": path.name,
        "width": int(shape[1]),
        "height": int(shape[0]),
        "data_window": _window_bounds(header, "dataWindow"),
        "display_window": _window_bounds(header, "displayWindow"),
        "channels": list(channels),
        "channel_types": channel_types,
        "channel_sampling": sampling,
        "compression": compression,
        "metadata": metadata,
    }
    return planes, info


def _process_exr(path, expected_size, expected_windows, on_chunk):
    try:
        with path.open("rb") as source:
            with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as data:
                _repair_adobe_xmp_prefix(data, path)
                with OpenEXR.File(data, separate_channels=True) as exr:
                    if len(exr.parts) != 1:
                        raise ValueError(f"{path.name}: expected a single-part EXR")
                    part = exr.parts[0]
                    channels = part.channels
                    if not all(name in channels for name in ("R", "G", "B")):
                        raise ValueError(f"{path.name}: expected R, G and B channels")
                    channel_names = [name for name in ("R", "G", "B", "A") if name in channels]
                    planes, info = _image_info(path, part, channel_names)
                    if isinstance(expected_size, tuple):
                        expected_height, expected_width = expected_size
                        dimensions_match = (
                            info["width"] == expected_width
                            and info["height"] == expected_height
                        )
                        expected_description = (
                            f"{expected_width}×{expected_height} pixels"
                        )
                    else:
                        dimensions_match = (
                            info["width"] == expected_size
                            and info["height"] == expected_size
                        )
                        expected_description = (
                            f"{expected_size}×{expected_size} pixels"
                        )
                    if not dimensions_match:
                        raise ValueError(
                            f"{path.name}: expected {expected_description}, "
                            f"found {info['width']}×{info['height']}"
                        )
                    if expected_windows is not None:
                        for window_name in ("data_window", "display_window"):
                            if info[window_name] != expected_windows[window_name]:
                                raise ValueError(f"{path.name}: {window_name} differs from control=0")

                    pixel_count = info["width"] * info["height"]
                    for start in range(0, pixel_count, CHUNK_SIZE):
                        stop = min(start + CHUNK_SIZE, pixel_count)
                        xyz = np.empty((stop - start, 3), dtype=np.float64)
                        for index, channel_name in enumerate(("R", "G", "B")):
                            xyz[:, index] = planes[channel_name][start:stop]
                        on_chunk(start, stop, xyz)
                    return info
    except (OSError, RuntimeError) as error:
        raise ValueError(f"{path}: unable to read EXR: {error}") from error


def _conversion_matrix():
    white_xyz = np.asarray(linear.xyz(linear.D65), dtype=np.float64)
    cat16 = np.asarray(linear.CAT16, dtype=np.float64)
    return cat16 / (cat16 @ white_xyz)[:, None]


def _coordinates(xyz, conversion, viewing_reference_nits, neutral_limit,
                 lightness_limit):
    pixel_count = xyz.shape[0]
    result = {
        name: np.full(pixel_count, np.nan, dtype=np.float64)
        for name in METRICS
    }
    finite_xyz = np.isfinite(xyz).all(axis=1)
    if not np.any(finite_xyz):
        return result

    encoded = modcam16.encode_cones(
        xyz[finite_xyz] @ conversion.T,
        reference=viewing_reference_nits,
    )
    lightness = np.asarray(encoded.ja, dtype=np.float64)
    opponent = np.asarray(encoded.q[:, 1:], dtype=np.float64)
    chroma = np.hypot(opponent[:, 0], opponent[:, 1])
    hue = np.degrees(np.arctan2(opponent[:, 1], opponent[:, 0])) % 360.0

    result["lightness"][finite_xyz] = lightness
    result["chroma"][finite_xyz] = chroma
    result["hue"][finite_xyz] = hue
    neutral = chroma <= neutral_limit
    saturation = np.full(lightness.shape, np.nan, dtype=np.float64)
    saturation[neutral] = 0.0
    valid_saturation = (~neutral) & (np.abs(lightness) > lightness_limit)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        saturation[valid_saturation] = (
            chroma[valid_saturation] / np.abs(lightness[valid_saturation])
        )
    hue[neutral] = np.nan
    result["saturation"][finite_xyz] = saturation
    result["hue"][finite_xyz] = hue

    for values in result.values():
        values[~np.isfinite(values)] = np.nan
    return result


def _baseline_thresholds(baseline):
    lightness = baseline["lightness"]
    chroma = baseline["chroma"]
    maximum_lightness = 0.0
    maximum_chroma = 0.0
    finite_count = 0
    for start in range(0, lightness.size, CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, lightness.size)
        lightness_chunk = np.abs(lightness[start:stop])
        chroma_chunk = chroma[start:stop]
        finite = np.isfinite(lightness_chunk) & np.isfinite(chroma_chunk)
        finite_count += int(np.count_nonzero(finite))
        if np.any(finite):
            maximum_lightness = max(
                maximum_lightness,
                float(np.max(lightness_chunk[finite])),
            )
            maximum_chroma = max(
                maximum_chroma,
                float(np.max(chroma_chunk[finite])),
            )
    if finite_count == 0:
        raise ValueError("The control=0 image has no finite modCAM16 samples")
    scale = max(1.0, maximum_lightness, maximum_chroma)
    return 1e-12 * scale, max(1e-8, 1e-8 * maximum_lightness)


def _coordinates_from_ja_chroma(lightness, chroma, neutral_limit, lightness_limit):
    saturation = np.full(lightness.shape, np.nan, dtype=np.float64)
    neutral = np.isfinite(chroma) & (chroma <= neutral_limit)
    saturation[neutral] = 0.0
    valid = np.isfinite(lightness) & np.isfinite(chroma) & ~neutral
    valid &= np.abs(lightness) > lightness_limit
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        saturation[valid] = chroma[valid] / np.abs(lightness[valid])
    return saturation


def _make_feature_arrays(path, label, size, output_dir, conversion,
                         viewing_reference_nits, thresholds=None,
                         expected_windows=None):
    pixel_count = size * size
    features = {
        name: np.memmap(
            Path(output_dir) / f"{label}-{name}.dat",
            mode="w+",
            dtype=np.float64,
            shape=(pixel_count,),
        )
        for name in METRICS
    }

    def store_chunk(start, stop, xyz):
        neutral_limit, lightness_limit = thresholds or (0.0, 0.0)
        coordinates = _coordinates(
            xyz,
            conversion,
            viewing_reference_nits,
            neutral_limit,
            lightness_limit,
        )
        for name in METRICS:
            features[name][start:stop] = coordinates[name]

    info = _process_exr(path, size, expected_windows, store_chunk)
    for array in features.values():
        array.flush()
    return features, info


def _finish_reference(features, neutral_limit, lightness_limit):
    lightness = features["lightness"]
    chroma = features["chroma"]
    for start in range(0, lightness.size, CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, lightness.size)
        features["saturation"][start:stop] = _coordinates_from_ja_chroma(
            lightness[start:stop],
            chroma[start:stop],
            neutral_limit,
            lightness_limit,
        )
        neutral = chroma[start:stop] <= neutral_limit
        hue = features["hue"][start:stop]
        hue[neutral] = np.nan
    for array in features.values():
        array.flush()


def _store_deltas(current, reference, start, stop, deltas):
    for name in ("lightness", "chroma", "saturation"):
        current_values = current[name]
        reference_values = reference[name][start:stop]
        delta = deltas[name][start:stop]
        delta[:] = np.nan
        valid = np.isfinite(current_values) & np.isfinite(reference_values)
        delta[valid] = current_values[valid] - reference_values[valid]

    current_hue = current["hue"]
    reference_hue = reference["hue"][start:stop]
    delta_hue = deltas["hue"][start:stop]
    delta_hue[:] = np.nan
    valid_hue = np.isfinite(current_hue) & np.isfinite(reference_hue)
    delta_hue[valid_hue] = hue_delta(
        current_hue[valid_hue], reference_hue[valid_hue]
    )


def _control_deltas(path, value, references, size, info, conversion,
                    viewing_reference_nits, neutral_limit, lightness_limit,
                    deltas_by_reference):

    def store_chunk(start, stop, xyz):
        coordinates = _coordinates(
            xyz,
            conversion,
            viewing_reference_nits,
            neutral_limit,
            lightness_limit,
        )
        for name, reference in references.items():
            deltas = deltas_by_reference[name]
            if name == "control_zero" and value == 0.0:
                for metric in METRICS:
                    delta = deltas[metric][start:stop]
                    delta[:] = 0.0
                    delta[~np.isfinite(reference[metric][start:stop])] = np.nan
            else:
                _store_deltas(coordinates, reference, start, stop, deltas)

    return _process_exr(
        path,
        size,
        {name: info[name] for name in ("data_window", "display_window")},
        store_chunk,
    )


def _write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _flatten_summary(value, pixel_count, deltas):
    row = {"control_value": value, "pixel_count": pixel_count}
    for metric, statistics in chart_statistics.summarize(deltas).items():
        row.update(statistics)
    return row


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def analyze(dataset_dir, output_dir, expected_size=1024):
    """Compare eight XYZ images with their shared control=0 reference."""
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size <= 0:
        raise ValueError("expected_size must be a positive integer")
    catalog, records = _read_catalog(dataset_dir)
    pixel_count = expected_size * expected_size
    baseline_path = dict(records)[catalog["baseline_value"]]
    conversion = _conversion_matrix()
    output_dir.mkdir(parents=True, exist_ok=True)

    temporary = tempfile.TemporaryDirectory(prefix="chart-study-", dir=output_dir)
    temporary_dir = Path(temporary.name)
    baseline, baseline_info = _make_feature_arrays(
        baseline_path,
        "control-zero",
        expected_size,
        temporary_dir,
        conversion,
        catalog["viewing_reference_nits"],
    )
    try:
        neutral_limit, lightness_limit = _baseline_thresholds(baseline)
        _finish_reference(baseline, neutral_limit, lightness_limit)
        expected_windows = {
            name: baseline_info[name]
            for name in ("data_window", "display_window")
        }
        groups, axes = chart_statistics.build_groups(baseline)
        deltas = {
            metric: np.memmap(
                temporary_dir / f"control-zero-delta-{metric}.dat",
                mode="w+",
                dtype=np.float64,
                shape=(pixel_count,),
            )
            for metric in METRICS
        }
        summary = []
        trends = {
            name: [] for name in ("saturation", "chroma", "hue", "joint")
        }
        file_rows = {}

        for value, path in records:
            image_info = _control_deltas(
                path,
                value,
                {"control_zero": baseline},
                expected_size,
                baseline_info,
                conversion,
                catalog["viewing_reference_nits"],
                neutral_limit,
                lightness_limit,
                {"control_zero": deltas},
            )
            file_rows[value] = {
                "control_value": value,
                "name": path.name,
                "width": image_info["width"],
                "height": image_info["height"],
                "channels": image_info["channels"],
                "channel_types": image_info["channel_types"],
                "channel_sampling": image_info["channel_sampling"],
                "compression": image_info["compression"],
                "metadata": image_info["metadata"],
            }
            summary.append(_flatten_summary(value, pixel_count, deltas))
            group_rows = chart_statistics.group_rows(groups, deltas)
            for group_name, rows in group_rows.items():
                for row in rows:
                    trends[group_name].append({"control_value": value, **row})

        output_dir.mkdir(parents=True, exist_ok=True)
        files = [file_rows[value] for value, _ in records]
        trend_filenames = {
            "saturation": "saturation-coordinate-trends.csv",
            "chroma": "chroma-coordinate-trends.csv",
            "hue": "hue-coordinate-trends.csv",
            "joint": "hue-saturation-lightness-trends.csv",
        }
        for name, rows in trends.items():
            _write_csv(output_dir / trend_filenames[name], rows)
        _write_csv(output_dir / "summary.csv", summary)
        finite_appearance_count = 0
        for start in range(0, pixel_count, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, pixel_count)
            finite_appearance = np.isfinite(baseline["lightness"][start:stop])
            finite_appearance &= np.isfinite(baseline["chroma"][start:stop])
            finite_appearance_count += int(np.count_nonzero(finite_appearance))

        analysis = {
            **catalog,
            "control_values": list(CONTROL_VALUES),
            "width": expected_size,
            "height": expected_size,
            "axes": axes,
            "summary": summary,
            "files": files,
            "neutral_chroma_threshold": neutral_limit,
            "near_zero_lightness_threshold": lightness_limit,
            "image_windows": expected_windows,
            "sample_counts": {
                "total_pixels": pixel_count,
                "invalid_appearance_positions": pixel_count - finite_appearance_count,
            },
            "trend_row_counts": {name: len(rows) for name, rows in trends.items()},
            "coordinate_formula": {
                "lightness": "signed modCAM16 J_A",
                "chroma": "hypot(a, b)",
                "saturation": "C / abs(J_A), with neutral samples assigned zero",
                "hue": "atan2(b, a), wrapped to [0, 360) degrees",
                "hue_delta": "(current - baseline + 180) mod 360 - 180",
                "xyz_encoding": EXPECTED_ENCODING,
            },
        }
        _write_json(output_dir / "analysis.json", analysis)
        chart_report.write_report(output_dir, analysis, trends)
        return analysis
    finally:
        temporary.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-size", type=int, default=1024)
    args = parser.parse_args()
    analyze(args.input_dir, args.output_dir, expected_size=args.expected_size)


if __name__ == "__main__":
    main()
