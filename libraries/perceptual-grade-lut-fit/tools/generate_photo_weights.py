"""Generate red-fastest 33-cubed lattice weights from linear Rec.2020 EXRs."""

import argparse
import mmap
from pathlib import Path
from struct import unpack_from

import OpenEXR
import numpy as np
from colour.models import log_decoding_Cineon, log_encoding_Cineon

from color_tools.color_core import linear as color
from color_tools.perceptual_grade_lut_fit.weights import (
    LATTICE_SIZE,
    VERTEX_COUNT,
    write_profile,
)


EXPOSURES = ((-2, .1), (-1, .2), (0, .4), (1, .2), (2, .1))
CHUNK_PIXELS = 262_144
REC2020_TO_REC709 = (
    np.asarray(color.xyz_to_rgb("Linear Rec.709"), dtype=np.float64)
    @ np.asarray(color.rgb_to_xyz("Linear Rec.2020"), dtype=np.float64)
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


def _read_cstring(data, offset):
    end = data.find(b"\0", offset)
    if end < 0:
        raise ValueError("unterminated OpenEXR header string")
    return data[offset:end], end + 1


def _repair_adobe_xmp_prefix(data, path):
    """Make Adobe's binary XMP length prefix safe for OpenEXR's UTF-8 binding."""
    if len(data) < 8:
        raise ValueError(f"{path}: truncated OpenEXR header")
    if unpack_from("<I", data)[0] != 20000630:
        raise ValueError(f"{path}: invalid OpenEXR magic number")

    version = unpack_from("<I", data, 4)[0]
    if version & 0x1000:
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
                    raise ValueError(
                        f"{path}: invalid UTF-8 in adobe:xmp without a valid length prefix"
                    )
                try:
                    value[4:].decode("utf-8")
                except UnicodeDecodeError as error:
                    raise ValueError(
                        f"{path}: invalid UTF-8 in adobe:xmp payload"
                    ) from error
                data[offset:offset + 4] = b"    "
        offset = end


def _read_rgb(path):
    try:
        with path.open("rb") as source:
            with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as data:
                _repair_adobe_xmp_prefix(data, path)
                with OpenEXR.File(data, separate_channels=True) as exr:
                    if len(exr.parts) != 1:
                        raise ValueError(f"{path}: expected a single-part image")
                    part = exr.parts[0]
                    _validate_header(part.header, path)
                    channels = part.channels
                    if not all(name in channels for name in ("R", "G", "B")):
                        raise ValueError(f"{path}: expected R, G, and B channels")
                    if any((channels[name].xSampling, channels[name].ySampling) != (1, 1)
                           for name in ("R", "G", "B")):
                        raise ValueError(f"{path}: RGB channels must be sampled at every pixel")
                    rgb = tuple(np.asarray(channels[name].pixels) for name in ("R", "G", "B"))
    except (OSError, RuntimeError) as error:
        raise ValueError(f"{path}: unable to read EXR image: {error}") from error

    if any(channel.dtype != np.float16 for channel in rgb):
        raise ValueError(f"{path}: expected 16-bit floating-point RGB channels")
    if any(channel.ndim != 2 or channel.shape != rgb[0].shape for channel in rgb):
        raise ValueError(f"{path}: RGB channels must be equally-sized 2D arrays")
    if any(not np.isfinite(channel).all() for channel in rgb):
        raise ValueError(f"{path}: RGB channels contain non-finite values")
    if rgb[0].size == 0:
        raise ValueError(f"{path}: image has no pixels")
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
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    selected = photo_paths(args.photos)
    vector = generate_weights(selected)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "photo_weights.npz"
    write_profile(output, vector, len(selected))
    print(
        f"Generated {output} from {len(selected)} photos: "
        f"{np.count_nonzero(vector)} supported vertices, {output.stat().st_size} bytes"
    )
    return output


if __name__ == "__main__":
    main()
