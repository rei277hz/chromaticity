"""Write deterministic Linear Rec.2020 float EXR frames for native playback."""

import hashlib
from pathlib import Path
import struct
import zlib

import numpy as np


DIGIT_LEVELS = (.005, .015, .035, .07, .13, .24, .42, .72)
WITNESS_RGB = (.12, .28, .08)
_DIGIT_COUNT = 4
_SYMBOL_COUNT = len(DIGIT_LEVELS)
_ZIP_BLOCK_ROWS = 16
_BODY_COLORS = (
    (.004, .004, .004), (.015, .01, .002), (.12, .024, .01), (.11, .095, .018),
    (.085, .40, .027), (.02, .34, .31), (.02, .051, .42), (.36, .051, .52),
    (.57, .16, .22), (.60, .45, .39), (.75, .75, .75), (2.1, 1.5, 1.7),
)


def marker_centers(width, height):
    """Return source pixel centers, ordered from the least significant digit."""
    return _swatch_centers(width, height, _DIGIT_COUNT + 1)


def calibration_centers(width, height):
    """Return centers for the eight digit levels, followed by the fixed witness."""
    return _swatch_centers(width, height, _SYMBOL_COUNT + 1)


def _swatch_centers(width, height, count):
    return tuple(((21 - count + 2 * index) * width // 40, height // 2)
                 for index in range(count))


def _attribute(name, value_type, value):
    return name + b"\0" + value_type + b"\0" + struct.pack("<I", len(value)) + value


def _header(width, height):
    # EXR scanlines store each named channel consecutively, in header order.
    channels = b"".join(name + b"\0" + struct.pack("<iB3xii", 2, 0, 1, 1)
                        for name in (b"B", b"G", b"R")) + b"\0"
    window = struct.pack("<4i", 0, 0, width - 1, height - 1)
    chromaticities = struct.pack("<8f", .708, .292, .170, .797, .131, .046, .3127, .3290)
    attributes = (
        (b"channels", b"chlist", channels),
        (b"compression", b"compression", b"\x03"),
        (b"dataWindow", b"box2i", window),
        (b"displayWindow", b"box2i", window),
        (b"lineOrder", b"lineOrder", b"\x00"),
        (b"pixelAspectRatio", b"float", struct.pack("<f", 1.)),
        (b"screenWindowCenter", b"v2f", struct.pack("<2f", 0., 0.)),
        (b"screenWindowWidth", b"float", struct.pack("<f", 1.)),
        (b"chromaticities", b"chromaticities", chromaticities),
    )
    return (struct.pack("<II", 20000630, 2)
            + b"".join(_attribute(*attribute) for attribute in attributes) + b"\0")


def _body_row(width, band):
    palette = np.asarray(_BODY_COLORS, dtype="<f4")
    bins = np.arange(width) * len(palette) // width
    gain = 2. ** ((band - 3) / 3)
    return (palette[(bins + 5 * band) % len(palette)] * gain).T.astype("<f4")


def _swatch_row(background, width, levels):
    row = background.copy()
    colors = [*((level, level, level) for level in levels), WITNESS_RGB]
    for index, color in enumerate(colors):
        left = (20 - len(colors) + 2 * index) * width // 40
        right = (22 - len(colors) + 2 * index) * width // 40
        row[:, left:right] = np.asarray(color, dtype="<f4")[::-1, None]
    return row


def _zip_scanlines(row, count):
    raw = row.tobytes() * count
    source = np.frombuffer(raw, dtype=np.uint8)
    shuffled = np.concatenate((source[::2], source[1::2]))
    predicted = np.empty_like(shuffled)
    predicted[0] = shuffled[0]
    # OpenEXR ZIP groups alternating bytes, then stores biased byte differences.
    np.subtract(shuffled[1:], shuffled[:-1], out=predicted[1:])
    predicted[1:] += 128
    compressed = zlib.compress(predicted, level=4)
    return compressed if len(compressed) < len(raw) else raw


def _image_structure(width, height):
    if width < 40 or height < _ZIP_BLOCK_ROWS:
        raise ValueError("Preview source is too small for frame markers")
    first_marker = 46 * height // (100 * _ZIP_BLOCK_ROWS) * _ZIP_BLOCK_ROWS
    last_marker = (54 * height + 99) // 100
    rows = [_body_row(width, band) for band in range(8)]
    blocks = []
    for y in range(0, height, _ZIP_BLOCK_ROWS):
        count = min(_ZIP_BLOCK_ROWS, height - y)
        payload = None
        if not first_marker <= y < last_marker:
            band = (y + count // 2) * len(rows) // height
            payload = _zip_scanlines(rows[band], count)
        blocks.append((y, count, payload))
    return _header(width, height), blocks, rows[len(rows) // 2]


def _frame_data(header, blocks, swatch_row):
    marker_counts = {count for _y, count, payload in blocks if payload is None}
    marker_payloads = {count: _zip_scanlines(swatch_row, count) for count in marker_counts}
    offset_format = f"<{len(blocks)}Q"
    offset = len(header) + struct.calcsize(offset_format)
    offsets = []
    chunks = []
    for y, count, payload in blocks:
        if payload is None:
            payload = marker_payloads[count]
        offsets.append(offset)
        chunk_header = struct.pack("<ii", y, len(payload))
        chunks.extend((chunk_header, payload))
        offset += len(chunk_header) + len(payload)
    return b"".join((header, struct.pack(offset_format, *offsets), *chunks))


def write_calibration(directory, width: int, height: int) -> Path:
    """Write an image containing every marker symbol and the fixed witness."""
    header, blocks, background = _image_structure(width, height)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "calibration.exr"
    path.write_bytes(_frame_data(header, blocks, _swatch_row(background, width, DIGIT_LEVELS)))
    return path


def write_sequence(directory, width: int, height: int, frame_count: int) -> tuple[Path, str]:
    """Return the first numbered frame and the SHA-256 of the ordered sequence."""
    if not 1 <= frame_count < _SYMBOL_COUNT**_DIGIT_COUNT:
        raise ValueError("Preview sequence exceeds the frame marker range")
    header, blocks, background = _image_structure(width, height)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for old_frame in directory.glob("frame-*.exr"):
        old_frame.unlink()

    digest = hashlib.sha256(struct.pack("<III", width, height, frame_count))
    for frame in range(1, frame_count + 1):
        digits = (DIGIT_LEVELS[(frame // _SYMBOL_COUNT**index) % _SYMBOL_COUNT]
                  for index in range(_DIGIT_COUNT))
        data = _frame_data(header, blocks, _swatch_row(background, width, digits))
        (directory / f"frame-{frame:04d}.exr").write_bytes(data)
        digest.update(data)
    return directory / "frame-0001.exr", digest.hexdigest()
