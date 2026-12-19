"""Project linear Rec.2020 photos onto the Kodak lattice or XYZ chart."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
from colour.models import log_decoding_Cineon, log_encoding_Cineon
from scipy.spatial import cKDTree

from color_tools.color_core import linear as color
from color_tools.grading_image_study.chart_io import read_rgb
from color_tools.perceptual_grade_lut_fit import chart_weights, cpu, xyz
from color_tools.perceptual_grade_lut_fit.chart_weights import EXPOSURES
from color_tools.perceptual_grade_lut_fit.weights import (
    LATTICE_SIZE,
    VERTEX_COUNT,
    write_profile,
)


CHUNK_PIXELS = 262_144
REC2020_TO_XYZ = np.asarray(color.rgb_to_xyz("Linear Rec.2020"), dtype=np.float64)
REC2020_TO_REC709 = (
    np.asarray(color.xyz_to_rgb("Linear Rec.709"), dtype=np.float64)
    @ REC2020_TO_XYZ
)
REC2020_CHROMATICITIES = tuple(
    component
    for primary in (*color.SPACES["Linear Rec.2020"][0], color.D65)
    for component in primary
)
_CINEON_LINEAR_LIMITS = np.asarray(log_decoding_Cineon(np.array([0., 1.])))
_AXIS_STRIDES = np.array([1, LATTICE_SIZE, LATTICE_SIZE ** 2], dtype=np.int64)


def _validate_header(header, path):
    chromaticities = header.get("chromaticities")
    if chromaticities is not None and not np.allclose(
        np.asarray(chromaticities, dtype=np.float64),
        REC2020_CHROMATICITIES,
        rtol=0.,
        atol=2e-6,
    ):
        raise ValueError(f"{path}: EXR chromaticities conflict with Rec.2020-D65")

    for key in (
        "colorSpace",
        "color_space",
        "colorspace",
        "colorInteropID",
        "oiio:ColorSpace",
    ):
        value = header.get(key)
        if value is None:
            continue
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        # Some Adobe EXRs include a 32-bit length inside the string attribute.
        if isinstance(value, str) and len(value) >= 4 and value[1:4] == "\0\0\0":
            if ord(value[0]) == len(value[4:].encode("utf-8")):
                value = value[4:]
        if not isinstance(value, str) or value.strip().casefold() not in {
            "lin_rec2020_scene",
            "linear rec.2020",
            "linear rec. 2020",
            "rec.2020 linear",
            "rec. 2020 linear",
        }:
            raise ValueError(f"{path}: conflicting {key} metadata {value!r}")

    if header.get("acesImageContainerFlag", 0):
        raise ValueError(f"{path}: ACES image containers are not Rec.2020-D65")


def _read_rgb(path):
    rgb, header = read_rgb(path)
    _validate_header(header, path)
    if any(channel.dtype != np.float16 for channel in rgb):
        raise ValueError(f"{path}: expected 16-bit floating-point RGB channels")
    return rgb


def _add_tetrahedral_mass(weights, code, mass):
    """Split samples among a cell's four tetrahedron vertices."""
    scaled = np.clip(code, 0., 1.) * (LATTICE_SIZE - 1)
    lower = np.minimum(np.floor(scaled).astype(np.int64), LATTICE_SIZE - 2)
    fraction = scaled - lower
    order = np.argsort(-fraction, axis=1, kind="stable")
    sorted_fraction = np.take_along_axis(fraction, order, axis=1)

    base = lower @ _AXIS_STRIDES
    first = base + _AXIS_STRIDES[order[:, 0]]
    second = first + _AXIS_STRIDES[order[:, 1]]
    third = base + np.sum(_AXIS_STRIDES)
    barycentric = np.column_stack((
        1. - sorted_fraction[:, 0],
        sorted_fraction[:, 0] - sorted_fraction[:, 1],
        sorted_fraction[:, 1] - sorted_fraction[:, 2],
        sorted_fraction[:, 2],
    )) * mass

    for indices, contribution in zip(
        (base, first, second, third), barycentric.T, strict=True
    ):
        weights += np.bincount(
            indices, weights=contribution, minlength=VERTEX_COUNT
        )


def generate_weights(photo_paths, chunk_pixels=CHUNK_PIXELS):
    """Return a normalized weight vector for the selected EXR files."""
    photo_paths = tuple(sorted((Path(path) for path in photo_paths), key=lambda path: path.name))
    if not photo_paths:
        raise ValueError("no EXR photos selected")
    if any(path.suffix.casefold() != ".exr" or not path.is_file() for path in photo_paths):
        raise ValueError("every selected photo must be an existing EXR file")
    if chunk_pixels <= 0:
        raise ValueError("chunk_pixels must be positive")

    weights = np.zeros(VERTEX_COUNT, dtype=np.float64)
    photo_mass = 1. / len(photo_paths)
    for path in photo_paths:
        channels = _read_rgb(path)
        pixel_count = channels[0].size
        pixel_mass = photo_mass / pixel_count
        flat = tuple(channel.reshape(-1) for channel in channels)
        for start in range(0, pixel_count, chunk_pixels):
            end = min(start + chunk_pixels, pixel_count)
            source = np.stack([channel[start:end] for channel in flat], axis=1)
            rec709 = source.astype(np.float64) @ REC2020_TO_REC709.T
            for exposure, exposure_mass in EXPOSURES:
                exposed = rec709 * (2. ** exposure)
                below_range = exposed <= _CINEON_LINEAR_LIMITS[0]
                above_range = exposed >= _CINEON_LINEAR_LIMITS[1]
                exposed = np.clip(exposed, *_CINEON_LINEAR_LIMITS)
                code = log_encoding_Cineon(exposed)
                code = np.where(below_range, 0., np.where(above_range, 1., code))
                _add_tetrahedral_mass(
                    weights, code, pixel_mass * exposure_mass
                )

    total = weights.sum()
    if not np.isfinite(total) or total <= 0.:
        raise ValueError("photo sampling produced no finite lattice mass")
    return weights / total


def _add_chart_mass(weights, tree, samples, mass):
    """Deposit all mass on exact hits, otherwise normalize inverse squared distances."""
    distances, indices = tree.query(samples, k=4)
    nearest = distances[:, 0]
    # The relative form avoids overflow when the closest distance is tiny.
    ratios = np.divide(nearest[:, None], distances, out=np.ones_like(distances),
                       where=distances != 0.)
    fractions = ratios * ratios
    fractions *= mass / fractions.sum(axis=1, keepdims=True)
    weights += np.bincount(indices.ravel(), fractions.ravel(), minlength=len(weights))
    return float(nearest.sum() * mass)


def _project_photo(path, halves, chunk_pixels):
    trees = [cKDTree(points) for points in halves]
    weights = [np.zeros(len(points)) for points in halves]
    distances = np.zeros(2)
    flat = tuple(plane.ravel() for plane in _read_rgb(path))
    count = flat[0].size
    for start in range(0, count, chunk_pixels):
        source = np.stack([channel[start:start + chunk_pixels] for channel in flat], axis=1)
        scene = source.astype(np.float64) @ REC2020_TO_XYZ.T
        for exposure, mass in EXPOSURES:
            samples = xyz.reference_ucs(scene * (2. ** exposure))
            for i, tree in enumerate(trees):
                distances[i] += _add_chart_mass(weights[i], tree, samples, mass / count)
    return weights, distances


def generate_chart_weights(paths, chart, *, workers=1, chunk_pixels=CHUNK_PIXELS):
    """Project every exposure onto both halves separately in stable photo order."""
    paths = sorted(paths, key=lambda path: path.name)
    if not paths or chunk_pixels < 1:
        raise ValueError("Expected photos and a positive chunk size")
    masks = chart.halves()
    coords = xyz.reference_ucs(chart.pixels)
    halves = [coords[mask] for mask in masks]
    if min(map(len, halves)) < 4:
        raise ValueError("Each split needs at least four samples")
    weights = np.zeros(len(coords))
    distances = np.zeros(2)

    def accumulate(results):
        for projected, distance in results:
            for mask, values in zip(masks, projected, strict=True):
                weights[mask] += values / len(paths)
            distances[:] += distance / len(paths)

    if workers == 1:
        accumulate(_project_photo(path, halves, chunk_pixels) for path in paths)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
            jobs = [pool.submit(_project_photo, path, halves, chunk_pixels) for path in paths]
            accumulate(job.result() for job in jobs)
    return weights, distances


def photo_paths(directory):
    """Select all direct EXR children in a directory in stable filename order."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"photos directory does not exist: {directory}")
    paths = sorted(
        (path for path in directory.iterdir()
         if path.is_file() and path.suffix.casefold() == ".exr"),
        key=lambda path: path.name,
    )
    if not paths:
        raise ValueError(f"no EXR photos found in {directory}")
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", required=True, type=Path)
    parser.add_argument("--chart", type=Path, help="Generated XYZ chart directory")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    selected = photo_paths(args.photos)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.chart is not None:
        chart = xyz.load_chart(args.chart)
        workers = len(cpu.partitions(len(selected), None, cpus_per_worker=1))
        weights, distances = generate_chart_weights(selected, chart, workers=workers)
        output = args.output_dir / chart_weights.PROFILE_NAME
        chart_weights.write_profile(output, chart, weights, len(selected), distances)
        chart_weights.load_profile(output, chart)
        print(f"Generated {output} from {len(selected)} photos, mean distances {distances}")
        return output
    vector = generate_weights(selected)
    output = args.output_dir / "photo_weights.npz"
    write_profile(output, vector, len(selected))
    print(
        f"Generated {output} from {len(selected)} photos: "
        f"{np.count_nonzero(vector)} supported vertices, {output.stat().st_size} bytes"
    )
    return output


if __name__ == "__main__":
    main()
