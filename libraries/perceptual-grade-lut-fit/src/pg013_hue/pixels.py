"""Verify the delivered PNG encoding and locate visible transitions within each panel."""
import struct
import zlib

import numpy as np

from . import charts as c
from .metrics import lengths, refine
from .render import pq


def decode_sdr(data, profile):
    """Read the exact sRGB RGB16 Sub-filter format, preserving low bits."""
    if not data.startswith(pq._SIGNATURE):
        raise ValueError("Expected a PNG")
    pos = len(pq._SIGNATURE)
    chunks = {}
    for name in (b"IHDR", b"iCCP", b"IDAT", b"IEND"):
        size, tag = struct.unpack_from(">I4s", data, pos)
        stop = pos + 8 + size
        if tag != name or zlib.crc32(memoryview(data)[pos+4:stop]) != struct.unpack_from(">I", data, stop)[0]:
            raise ValueError(f"Missing or corrupt {name}")
        chunks[name] = memoryview(data)[pos+8:stop]
        pos = stop + 4
    if chunks[b"IEND"] or pos != len(data) or chunks[b"IHDR"][8:] != bytes((16, 2, 0, 0, 0)):
        raise ValueError("Expected non-interlaced RGB16")
    icc = chunks[b"iCCP"]
    if icc[:6] != b"sRGB\0\0" or zlib.decompress(icc[6:]) != profile:
        raise ValueError("Unexpected sRGB display profile")
    w, h = struct.unpack_from(">II", chunks[b"IHDR"])
    rows = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(h, 6*w+1)
    if not (rows[:, 0] == 1).all():
        raise ValueError("Expected the Sub filter")
    rgb = np.cumsum(rows[:, 1:].reshape(h, w, 6), axis=1, dtype=np.uint8)
    return rgb.view(">u2").astype(np.uint16)


def scan(pixels, panel, perceptual):
    # No artificial wrap in the enlarged windows or across panel dividers.
    region = pixels[panel.rect]
    steps = np.empty((panel.height, panel.width - 1))
    bends = np.empty((panel.height, panel.width - 2))
    for y in range(0, panel.height, 64):
        d = np.diff(perceptual(region[y:y+64] / 65535.), axis=1)
        steps[y:y+64] = lengths(d)
        bends[y:y+64] = lengths(np.diff(d, axis=1))
    y, x = map(int, np.unravel_index(steps.argmax(), steps.shape))
    return dict(samples=steps.size, x=panel.left+x, y=panel.top+y,
                peak=float(steps[y, x]), peak_bend=float(bends.max()),
                p99=float(np.percentile(steps, 99)), p999=float(np.percentile(steps, 99.9)),
                plateau=float((steps == 0.).mean()), codes=region[y, x:x+2].tolist())


def probe(h, j, m, stages, perceptual, other_views):
    """Narrow the actual adjacent-pixel interval, keeping the biggest display step.

    Track PG and the same input through peer transforms at both ends, so
    an abrupt display response can be distinguished from an abrupt PG output.
    """
    levels = []
    start, end = h
    for _ in range(6):
        angles = np.linspace(start, end, 5)
        q, scene, display = stages(j, m, angles)
        steps = lengths(np.diff(perceptual(display), axis=0))
        i = int(steps.argmax())
        start, end = angles[i:i+2]
        pair = scene[i:i+2]
        rel = lengths(pair[1] - pair[0]) / max(lengths(pair).max(), 1.e-15)
        pg_step = lengths((q[i+1] - q[i]) / [j, c.envelope(j), c.envelope(j)])
        levels.append(dict(start=start, end=end, pg_step=pg_step, relative_rgb_step=rel,
                           display_step=steps[i], peers=other_views(pair),
                           distinct_float32=bool(np.any(np.diff(pair.astype(np.float32), axis=0)))))
    return levels


def analyze(data, profile, hdr, perceptual, stages, other_views):
    pixels = pq.decode(data) if hdr else decode_sdr(data, profile)
    if pixels.shape != (c.HEIGHT, c.WIDTH, 3) or (hdr and pixels.max() > pq.quantize(pq.pq(1000.))):
        raise ValueError("Invalid chart size or HDR code")
    panels = {}
    for panel in c.PANELS:
        result = scan(pixels, panel, perceptual)
        x, y = result["x"] - panel.left, result["y"] - panel.top
        j, m = (float(column[y]) for column in panel.levels())
        h = panel.hue[x:x+2]
        pg, scene, display = stages(j, m, h)
        def before(angle):
            return perceptual(stages(j, m, angle)[2])
        result.update(nits=c.spec.nits(j), radius=m/c.envelope(j), hues=h.tolist(),
                      output_jm=np.stack([pg[:, 0], lengths(pg[:, 1:])], axis=1).tolist(),
                      scene_rgb=scene.tolist(), float_codes=display.tolist(),
                      float_step=float(lengths(np.diff(perceptual(display), axis=0))[0]),
                      refinement=refine(before, float(h.mean()), floor=.001, spacing=float(h[1]-h[0])))
        if result["refinement"]["kind"] == "persistent step candidate":
            result["probe"] = probe(h, j, m, stages, perceptual, other_views)
        panels[panel.name] = result
    return panels
