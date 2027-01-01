"""Track the same hue sweeps through the review renderers and 16-bit encoding."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np

from . import charts as c, pixels
from .metrics import HUES, NITS, RADII, differences, lengths, refine, witness
from .render import Display, pq, quantize


def perceptual(codes, hdr):
    """Distances in 100 × Oklab or ΔEITP. Use red and yellow as positive axes."""
    if hdr:
        light = pq._nits(codes)
        ictcp = pq.pq(light @ pq._RGB_LMS.T) @ pq._LMS_ICTCP.T
        return ictcp[..., [0, 2, 1]] * [720., 720., -360.]
    rgb = np.where(codes <= .04045, codes / 12.92, ((codes + .055) / 1.055)**2.4)
    lms = rgb @ np.array([
        [.4122214708, .5363325363, .0514459929],
        [.2119034982, .6806995451, .1073969566],
        [.0883024619, .2817188376, .6299787005],
    ]).T
    return 100. * np.cbrt(lms) @ np.array([
        [.2104542553, .7936177850, -.0040720468],
        [1.9779984951, -2.4285922050, .4505937099],
        [.0259040371, .7827717662, -.8086757660],
    ]).T


def summarize(values):
    """Do not infer a smooth gradient where everything has clipped to a flat color."""
    steps, bends = differences(values)
    hue = np.arctan2(values[:, 2], values[:, 1])
    chromatic = lengths(values[:, 1:]) > 1.
    valid = chromatic & np.roll(chromatic, -1)
    delta = np.rad2deg((np.roll(hue, -1) - hue + np.pi) % (2*np.pi) - np.pi)
    i = int(steps.argmax())
    nearby = np.take(steps, i + np.r_[-20:0, 1:21], mode="wrap")
    return dict(step=witness(steps), bend=witness(bends),
                nearby_mean=float(nearby.mean()), p99=float(np.percentile(steps, 99)),
                plateau=float((steps == 0.).mean()), valid_hues=int(valid.sum()),
                reversals=int((valid & (delta < -.01)).sum()),
                max_reverse_deg=float(-delta[valid].min(initial=0.)),
                travel=float(steps.sum()))


def audit(gamut, look, display, renders, output):
    setting = c.LOOKS[look]
    views = [v for g, k, v in c.renditions() if (g, k) == (gamut, look)]
    rows = {v: [] for v in views}
    traces = {}
    for nits in NITS:
        j = c.spec.neutral(nits)
        q = c.compress(c.points(j, np.asarray(RADII)[:, None] * c.envelope(j), HUES), setting, gamut)
        rgb = c.decode(q, gamut)
        for view in views:
            hdr = view in c.HDR
            codes = display.codes(view, gamut, rgb)
            rgb16 = quantize(codes, hdr)
            maximum = int(quantize(np.array(1.), hdr))
            for i, radius in enumerate(RADII):
                if np.max(np.abs(q[i, :, 0])) > c.spec.neutral(10000.):
                    continue
                source, encoded = rgb[i], rgb16[i]
                pre = perceptual(codes[i], hdr)
                final = perceptual(encoded / 65535., hdr)
                rows[view].append(dict(
                    nits=nits, radius=radius, before=summarize(pre), png=summarize(final),
                    negative=float((source.min(axis=1) < 0.).mean()),
                    floor=float((encoded.min(axis=1) == 0).mean()),
                    ceiling=float((encoded.max(axis=1) == maximum).mean()),
                    black=float((encoded.max(axis=1) == 0).mean()),
                    white=float((encoded.min(axis=1) == maximum).mean()),
                    rounding=witness(lengths(pre - final))))
                if nits == 36.54 and radius in (.5, c.EXTREME):
                    traces[f"{view}_{radius}"] = np.stack(differences(final))
    panels = {}
    for view, rings in rows.items():
        hdr = view in c.HDR
        def stages(j, m, h):
            q = c.compress(c.points(j, m, h), setting, gamut)
            scene = c.decode(q, gamut)
            return q, scene, display.codes(view, gamut, scene)
        def evaluate(h):
            return perceptual(stages(j, m, h)[2], hdr)
        def other_views(pair):
            return {peer: float(lengths(np.diff(perceptual(display.codes(peer, gamut, pair), hdr), axis=0))[0])
                    for peer in views if peer != view and (peer in c.HDR) == hdr}
        panels[view] = pixels.analyze((renders / (view+".png")).read_bytes(), display.profile, hdr,
                                      lambda x: perceptual(x, hdr), stages, other_views)
        for metric in ("step", "bend"):
            r = max(rings, key=lambda row: row["before"][metric]["peak"])
            j = c.spec.neutral(r["nits"])
            m = r["radius"] * c.envelope(j)
            # The OCIO and OpenDRT input/output buffers are float32. Orders in
            # their numerical noise floor are deliberately left unclassified.
            r[metric + "_refinement"] = refine(evaluate, r["before"][metric]["hue"], floor=.001)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "display.npz", **traces)
    info = dict(gamut=gamut, look=look, views=rows, panels=panels, pipeline=display.pipeline)
    (output / "display.json").write_text(json.dumps(info, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("opendrt", "color", "output-dir", "renders"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("gamut", choices=c.SPACES)
    parser.add_argument("setting", choices=c.LOOKS)
    args = parser.parse_args()
    audit(args.gamut, args.setting, Display(args.color, args.opendrt), args.renders, args.output_dir)
