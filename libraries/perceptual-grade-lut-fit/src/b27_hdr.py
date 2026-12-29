"""Full-range Rec.2100-PQ review PNGs and BT.2124 visibility screening."""
import struct
import zlib

import numpy as np


CICP = bytes((9, 16, 0, 1))  # BT.2020 primaries, ST 2084, identity matrix, full range
DISTANCE = 5.
SCREEN = dict(metric="DeltaEITP", distance=DISTANCE, block=4, minimum=.005, local_blocks=16, local_minimum=.5)
_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_M1, _M2 = 2610 / 16384, 2523 / 32
_C1, _C2, _C3 = 3424 / 4096, 2413 / 128, 2392 / 128


def pq(nits):
    """ST 2084 inverse EOTF for absolute display light in cd/m²."""
    p = (np.clip(nits, 0., 10000.) / 10000.)**_M1
    return ((_C1 + _C2 * p) / (1. + _C3 * p))**_M2


def _nits(code):
    p = code**(1. / _M2)
    return 10000. * (np.maximum(p - _C1, 0.) / (_C2 - _C3 * p))**(1. / _M1)


_PEAK = pq(1000.)
_NITS = _nits(np.arange(65536) / 65535.)


def quantize(codes):
    """Round native PQ codes once, with the color picker's 1,000-nit ceiling.

    The picker's 2.03 multiplier converts display-linear 203-nit units into
    100-nit units. Both HDR views here already supply absolute PQ codes.
    """
    codes = np.asarray(codes, dtype=np.float64)
    if not np.isfinite(codes).all():
        raise ValueError("Nonfinite HDR display codes")
    return (np.clip(codes, 0., _PEAK) * 65535. + .5).astype(np.uint16)


def _chunk(tag, data):
    return (struct.pack(">I", len(data)) + tag + data +
            struct.pack(">I", zlib.crc32(data, zlib.crc32(tag))))


def _dimensions(pixels):
    if pixels.ndim != 3 or pixels.shape[2] != 3 or not pixels.size or pixels.dtype != np.uint16:
        raise ValueError("Expected nonempty uint16 RGB pixels")
    return pixels.shape[:2]


def encode(pixels):
    """Write the picker's RGB16 chunk layout, with a zero filter byte per row."""
    height, width = _dimensions(pixels)
    header = struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0)
    rows = np.empty((height, 1 + 6 * width), dtype=np.uint8)
    rows[:, 0] = 0
    rows[:, 1:].view(">u2")[:] = pixels.reshape(height, 3 * width)
    return b"".join((_SIGNATURE, _chunk(b"IHDR", header), _chunk(b"cICP", CICP),
                     _chunk(b"IDAT", zlib.compress(rows, 1)), _chunk(b"IEND", b"")))


def decode(data):
    """Verify and read exactly the study's RGB16 PNG format without truncating to 8 bits."""
    if not data.startswith(_SIGNATURE):
        raise ValueError("Invalid PNG signature")
    pos = len(_SIGNATURE)

    def read(tag):
        nonlocal pos
        if data[pos + 4:pos + 8] != tag:
            raise ValueError(f"Expected PNG chunk {tag}")
        size, = struct.unpack_from(">I", data, pos)
        end = pos + 8 + size
        if end + 4 > len(data) or zlib.crc32(memoryview(data)[pos + 4:end]) != struct.unpack_from(">I", data, end)[0]:
            raise ValueError(f"Invalid PNG checksum for {tag}")
        start, pos = pos + 8, end + 4
        return memoryview(data)[start:end]

    header = read(b"IHDR")
    if header[8:] != bytes((16, 2, 0, 0, 0)) or read(b"cICP") != CICP:
        raise ValueError("Expected full-range Rec.2100-PQ RGB16")
    width, height = struct.unpack_from(">II", header)
    raw = zlib.decompress(read(b"IDAT"))
    if read(b"IEND") or pos != len(data) or not width or not height or len(raw) != height * (1 + 6 * width):
        raise ValueError("Invalid PNG dimensions or ending")
    rows = np.frombuffer(raw, np.uint8).reshape(height, -1)
    if rows[:, 0].any():
        raise ValueError("Expected unfiltered scanlines")
    return rows[:, 1:].view(">u2").reshape(height, width, 3).astype(np.uint16)


# ITU-R BT.2100 PQ branch. The LMS matrix acts on linear Rec.2020 RGB.
_RGB_LMS = np.array([[1688, 2146, 262], [683, 2951, 462], [99, 309, 3688]]) / 4096.
_LMS_ICTCP = np.array([[2048, 2048, 0], [6610, -13613, 7003], [17933, -17390, -543]]) / 4096.


def reduced(pixels):
    """Average quantized RGB in linear nits before converting each block to ICtCp."""
    height, width = _dimensions(pixels)
    block = SCREEN["block"]
    y, x = np.arange(0, height, block), np.arange(0, width, block)
    sums = np.add.reduceat(_NITS[pixels], y, axis=0)
    sums = np.add.reduceat(sums, x, axis=1)
    count = np.minimum(block, height - y)[:, None] * np.minimum(block, width - x)
    rgb = sums / count[..., None]
    return pq(rgb @ _RGB_LMS.T) @ _LMS_ICTCP.T


def visibility(a, b):
    """Measure changed blocks across the frame and in the most affected full 64×64 window."""
    if a.shape != b.shape:
        raise ValueError("Mismatched HDR pair dimensions")
    delta = (a - b) * (720., 360., 720.)  # BT.2124 weights Ct by one half
    changed = np.linalg.norm(delta, axis=-1) >= DISTANCE
    sums = np.pad(changed, ((1, 0), (1, 0))).cumsum(axis=0, dtype=np.int32).cumsum(axis=1)
    n = SCREEN["local_blocks"]
    tiles = sums[n:, n:] - sums[:-n, n:] - sums[n:, :-n] + sums[:-n, :-n]
    return float(changed.mean()), int(tiles.max(initial=0)) / n**2
