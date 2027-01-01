"""Render one PG Output setting and share its signed signal across matched views."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import zlib

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np
import PyOpenColorIO as ocio

from color_tools.perceptual_grade_lut_fit import b27_hdr as pq, review_render as review
from . import charts as c


def to_srgb(linear):
    x = np.clip(linear, 0., 1.)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * x**(1. / 2.4) - .055)


def encode_sdr(pixels, profile):
    """Lossless RGB16 with Blender's actual sRGB display profile."""
    h, w = pq._dimensions(pixels)
    data = pixels.astype(">u2").view(np.uint8).reshape(h, w * 6)
    # PNG Sub filter, with a six-byte stride for RGB16.
    rows = np.empty((h, 1 + w * 6), dtype=np.uint8)
    rows[:, 0] = 1
    rows[:, 1:7] = data[:, :6]
    rows[:, 7:] = data[:, 6:] - data[:, :-6]
    return b"".join((pq._SIGNATURE, pq._chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)),
                     pq._chunk(b"iCCP", b"sRGB\x00\x00" + zlib.compress(profile)),
                     pq._chunk(b"IDAT", zlib.compress(rows, 4)), pq._chunk(b"IEND", b"")))


def quantize(codes, hdr):
    if not np.isfinite(codes).all():
        raise ValueError("Nonfinite display output")
    return pq.quantize(codes) if hdr else np.floor(np.clip(codes, 0., 1.) * 65535. + .5).astype(np.uint16)


class Display:
    """Only the final display encoding can clip. No pre-DRT gamut clipping."""

    def __init__(self, color, opendrt):
        self.host = opendrt
        self.profile = (color / "icc/srgb_rec709_display.icc").read_bytes()
        self.processors = review.processors(color)
        aces = ocio.Config.CreateFromFile(review.ACES_CONFIG)
        self.processors["ACES_HDR"] = aces.getProcessor(
            "ACEScg", "Rec.2100-PQ - Display", "ACES 2.0 - HDR 1000 nits (Rec.2020)",
            ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()
        self.to_709 = review.XYZ_TO_RGB["rec709"] @ np.linalg.inv(review.XYZ_TO_RGB["ap1"])
        self.pipeline = dict(ocio=ocio.__version__, aces=review.ACES_CONFIG,
                             config=review.fingerprint(color / "config.ocio"),
                             opendrt=review.fingerprint(opendrt), icc=sha256(self.profile).hexdigest())

    def codes(self, view, gamut, rgb):
        if not np.isfinite(rgb).all():
            raise ValueError("Nonfinite scene RGB")
        if gamut == "ap1" and c.NATIVE[view] == "rec709":
            rgb = rgb @ self.to_709.T
        elif gamut != c.NATIVE[view]:
            raise ValueError("Unexpected input space")
        if view == "Direct":
            return to_srgb(rgb)
        if view == "OpenDRT_HDR":
            out = review.stream([self.host, "--hdr"], rgb)
        else:
            out = review.display_codes(view, rgb, self.processors, self.host)
        if not np.isfinite(out).all():
            raise ValueError(f"Nonfinite transform output in {view}")
        if view in c.HDR:
            # These are already absolute ST 2084 codes, including the 203-nit convention.
            return np.clip(out.astype(np.float64), 0., pq.pq(1000.))
        return review.srgb(out, review.VIEWS[view][2])


def render(output, gamut, look, display):
    views = [v for g, k, v in c.renditions() if g == gamut and k == look]
    if not views:
        raise ValueError("No requested views")
    sheets = {v: np.zeros((c.HEIGHT, c.WIDTH, 3), dtype=np.uint16) for v in views}
    signal = sha256()
    for panel in c.PANELS:
        for start in range(0, panel.height, 64):
            source = panel.rows(start, start + 64)
            q = c.compress(source, c.LOOKS[look], gamut)
            rgb = c.decode(q, gamut)
            signal.update(rgb.astype("<f8", copy=False).tobytes())
            for v, sheet in sheets.items():
                codes = display.codes(v, gamut, rgb)
                sheet[panel.rect][start:start + 64] = quantize(codes, v in c.HDR)
    images = {}
    for v, sheet in sheets.items():
        data = pq.encode(sheet) if v in c.HDR else encode_sdr(sheet, display.profile)
        (output / (v + ".png")).write_bytes(data)
        images[v] = sha256(data).hexdigest()
    info = dict(gamut=gamut, setting=look, pipeline=display.pipeline, signal=signal.hexdigest(),
                images=images, atlas=sha256(c.TABLE.tobytes()).hexdigest(), chart=c.contract())
    (output / "metadata.json").write_text(json.dumps(info, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("opendrt", "color", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("gamut", choices=c.SPACES)
    parser.add_argument("setting", choices=c.LOOKS)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    render(args.output_dir, args.gamut, args.setting, Display(args.color, args.opendrt))
