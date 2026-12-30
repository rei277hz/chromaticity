"""Compare the direction of each scored Toe edit with its own original JPEG and neutral spline."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])

import numpy as np
from PIL import Image

from . import b20_short, jmh_blind, jmh_control_study as study, jmh_controls as mc


def lightness(path, digest):
    if jmh_blind.digest(path) != digest:
        raise ValueError(f"Scored JPEG has changed: {path.name}")
    with Image.open(path) as image:
        return b20_short.oklab(image.reduce(b20_short.BLOCK))[..., 0]


def response(before, after, direction, threshold):
    """Fractions of all display blocks. Ignore changes below the threshold in either direction."""
    if before.shape != after.shape or direction not in ("deeper", "lighter"):
        raise ValueError("Invalid comparison")
    signed = (after - before) * (1. if direction == "lighter" else -1.)
    if not np.isfinite(signed).all():
        raise ValueError("Nonfinite lightness change")
    return dict(intended=float(np.mean(signed >= threshold)), opposite=float(np.mean(signed <= -threshold)),
                mean=float(signed.mean()))


def ramp(values, key, step):
    """Neutral pre-Black response at fixed input stops, independent of any photograph or display."""
    ev = np.arange(-16., 0., .0625)
    j = mc.neutral(study.REFERENCE * np.exp2(ev))
    pair = mc.matched(key, values, step)
    old = mc.curve(values)
    new = mc.curve(study.physical(values, pair))
    delta = np.log2(mc.nits(study.tone(j, new)) / mc.nits(study.tone(j, old)))
    opposite = delta * np.sign(step) > 1.e-6
    return dict(black_slope_ratio=float(new[3][0] / old[3][0]),
                opposite_starts=float(ev[opposite][0]) if opposite.any() else None,
                delta_ev={str(int(x)): float(y) for x, y in zip(ev[::16], delta[::16], strict=True)})


def analyze(rows, site, decision):
    cases, groups, ramps = [], defaultdict(list), {}
    for row in rows:
        def image(role):
            path = site / "pairs" / f'{row["pair"]}-{role}.jpg'
            return lightness(path, row["hashes"][role])

        original = image("O")
        look = row["look"]
        for side in ("A", "B"):
            key = row[side]
            for i, size in enumerate((.25, .5), 1):
                step = size if row["direction"] == "deeper" else -size
                identity = f"{key} / {look} / {step:+g}"
                if identity not in ramps:
                    ramps[identity] = ramp(decision["settings"][look], key, step)
                edited = image(side + str(i))
                case = dict(pair=row["pair"], side=side, design=key, look=look, step=step, ramp=identity,
                            preferred=row["choice"] == side,
                            **response(original, edited, row["direction"], .01),
                            larger=response(original, edited, row["direction"], b20_short.DISTANCE))
                cases.append(case)
                groups[f"{key} / {size:g}"].append(case)
    summary = {name: dict(cases=len(items), intended=median(r["intended"] for r in items),
                          opposite=median(r["opposite"] for r in items),
                          more_opposite=sum(r["opposite"] > r["intended"] for r in items),
                          below_one_percent=sum(r["intended"] + r["opposite"] < .01 for r in items))
               for name, items in groups.items()}
    return dict(summary=summary, cases=cases, ramps=ramps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("judgments", "site", "decision", "output-dir"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    data = analyze(jmh_blind.read(args.judgments), args.site, jmh_blind.read(args.decision))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "response.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
