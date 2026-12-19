"""Shared lossless XYZ chart exchange and floating-point EXR input."""
from hashlib import sha256
import mmap
from struct import unpack_from

import OpenEXR
import numpy as np


def fingerprint(pixels, region, holdout):
    """Bind the split to the decoded row-major XYZ values across EXR encoders."""
    digest = sha256(np.ascontiguousarray(pixels, dtype="<f4"))
    digest.update(np.ascontiguousarray(region, dtype=np.uint8))
    digest.update(np.ascontiguousarray(holdout, dtype=np.uint8))
    return digest.hexdigest()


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


def read_rgb(path):
    """Read finite full-resolution floating RGB planes, ignoring optional alpha."""
    try:
        with path.open("rb") as source:
            with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as data:
                _repair_adobe_xmp_prefix(data, path)
                with OpenEXR.File(data, separate_channels=True) as exr:
                    if len(exr.parts) != 1:
                        raise ValueError(f"{path}: expected a single-part image")
                    part = exr.parts[0]
                    header = dict(part.header)
                    channels = part.channels
                    if not all(name in channels for name in ("R", "G", "B")):
                        raise ValueError(f"{path}: expected R, G, and B channels")
                    if any((channels[name].xSampling, channels[name].ySampling) != (1, 1)
                           for name in ("R", "G", "B")):
                        raise ValueError(f"{path}: RGB channels must be sampled at every pixel")
                    rgb = tuple(np.asarray(channels[name].pixels) for name in ("R", "G", "B"))
    except (OSError, RuntimeError) as error:
        raise ValueError(f"{path}: unable to read EXR image: {error}") from error

    if any(channel.dtype not in (np.float16, np.float32) for channel in rgb):
        raise ValueError(f"{path}: expected HALF or FLOAT RGB channels")
    if any(channel.ndim != 2 or channel.shape != rgb[0].shape for channel in rgb):
        raise ValueError(f"{path}: RGB channels must be equally-sized 2D arrays")
    if any(not np.isfinite(channel).all() for channel in rgb):
        raise ValueError(f"{path}: RGB channels contain non-finite values")
    if rgb[0].size == 0:
        raise ValueError(f"{path}: image has no pixels")
    return rgb, header


def write_xyz(path, pixels, size):
    """Write and verify a square float32 linear XYZ D65 chart in row-major order."""
    pixels = np.asarray(pixels, dtype=np.float32)
    if pixels.shape != (size * size, 3) or not np.isfinite(pixels).all():
        raise ValueError("Expected one finite XYZ triple per chart pixel")
    channels = {
        name: np.ascontiguousarray(pixels[:, index].reshape(size, size))
        for index, name in enumerate(("R", "G", "B"))
    }
    header = {
        "compression": OpenEXR.ZIP_COMPRESSION,
        "colorSpace": "Linear CIE XYZ D65",
        "oiio:ColorSpace": "Linear CIE XYZ D65",
        "comments": (
            "R stores X, G stores Y, and B stores Z. "
            "Values are linear CIE XYZ relative to D65."
        ),
    }
    with OpenEXR.File(header, channels) as image:
        image.write(str(path))
    _verify_exr(path, pixels, size)


def _verify_exr(path, pixels, size):
    with OpenEXR.File(str(path), separate_channels=True) as image:
        if len(image.parts) != 1:
            raise ValueError("The chart EXR must contain one image part")
        part = image.parts[0]
        if part.header.get("colorSpace") != "Linear CIE XYZ D65":
            raise ValueError("The chart EXR must identify its XYZ D65 encoding")
        if part.header.get("compression") != OpenEXR.ZIP_COMPRESSION:
            raise ValueError("The chart EXR must use ZIP compression")
        for index, name in enumerate(("R", "G", "B")):
            if name not in part.channels:
                raise ValueError(f"The chart EXR is missing channel {name}")
            channel_pixels = np.asarray(part.channels[name].pixels)
            if channel_pixels.shape != (size, size):
                raise ValueError(f"The chart EXR channel {name} has the wrong size")
            if channel_pixels.dtype != np.float32:
                raise ValueError(f"The chart EXR channel {name} must be float32")
            if not np.array_equal(channel_pixels.reshape(-1), pixels[:, index]):
                difference = np.abs(
                    channel_pixels.reshape(-1).astype(np.float64)
                    - pixels[:, index].astype(np.float64)
                )
                raise ValueError(
                    f"The chart EXR channel {name} failed readback with "
                    f"{np.count_nonzero(difference)} unequal values and "
                    f"maximum absolute difference {np.max(difference):g}"
                )
