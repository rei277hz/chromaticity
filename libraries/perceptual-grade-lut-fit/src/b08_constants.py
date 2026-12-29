"""Audit the 17 continuous B07 S3 coordinates at the archived grade settings."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b01_place, b02_color, b07_model, b08_layout as layout
from . import b08_screen as screen, control_toning, f9_layout, f9_search, tone


def _bounds(domain, i):
    """Intersect the physical box with both fixed neighbors, independent of search order."""
    v = domain.base
    if i < 14:
        return domain.inner.inner._interval(v, i, conditional=True)[:2]
    if i < 19:
        return (0. if i == 14 else v[i - 1] + layout.GAP,
                1. if i == 18 else v[i + 1] - layout.GAP)
    return b07_model.BOUNDS["detail"][i - 19]


def _placements(domains, i):
    # Only S3 has the same pivot/width law. Other families' second shape
    # parameters can encode a completely different kind of adjustment.
    samples = [d for design, d in domains if i < 19 or design.shadow_id == "detail"]
    values = np.array([d.base[i] for d in samples])
    lower, upper = np.array([_bounds(d, i) for d in samples]).T
    eps = f9_layout.EPS * np.maximum(1., upper - lower)
    return dict(count=len(values), min=float(values.min()), max=float(values.max()),
                low_hits=int(np.sum(values - lower <= eps)), high_hits=int(np.sum(upper - values <= eps)),
                near_low=int(np.sum(values - lower <= .05 * (upper - lower) + eps)),
                near_high=int(np.sum(upper - values <= .05 * (upper - lower) + eps)))


def _probe(i, value, sign):
    if i in f9_layout.EV:
        return f9_layout._native(i, f9_layout._ev(value) + .25 * sign)
    step = 2.5 if i in (5, 6) else .05 if i >= 19 else .025
    return value + sign * step


def _measure(domain, placements, evaluate, expected):
    """Express all effects as the equal-weighted mean of S3-relative per-fit changes."""
    v = domain.base
    base = np.asarray(evaluate(v))
    if (base.shape != (18,) or not np.all(base > 0.) or not np.isfinite(base).all()
            or not np.allclose(base, expected, rtol=1.e-6, atol=1.e-9)):
        raise ValueError("Fixed S3 replay disagrees with B07 training losses")

    def cost(changes):
        changed = v.copy()
        for i, x in changes.items():
            changed[i] = x
        if not domain.valid(changed):
            raise ValueError("Infeasible S3 audit probe")
        ratios = np.asarray(evaluate(changed))
        if ratios.shape != base.shape or not np.isfinite(ratios).all():
            raise ValueError("Invalid S3 probe loss")
        pct = 100. * (ratios / base - 1.)
        return dict(change_pct=float(pct.mean()), changes_pct=pct.tolist(),
                    curvature=float(layout.peaks(changed[14:19]).max()))

    constants = {}
    for i in domain.active:
        value = v[i]
        lo, hi = _bounds(domain.old, i)
        row = dict(value=value, lower=lo, upper=hi, placements=_placements(placements, i))
        if i < 9 or 14 <= i <= 18:
            height = value if i < 9 else float(b02_color.height(value, v[7]))
            nits = float(control_toning.nits(height))
            row.update(nits=nits, ev=float(np.log2(nits / tone.INPUT_WHITE_NITS)) if nits > 0. else None)
        for side, sign in (("minus", -1), ("plus", 1)):
            proposed = _probe(i, value, sign)
            x = float(np.clip(proposed, lo, hi))
            row[side] = None if abs(value - x) < 1.e-12 else dict(
                value=x, clipped=bool(x != proposed), **cost({i: x}))
        constants[layout.NAMES[i]] = row
    joint = {}
    for key, changes in (
        ("peak", {18: 1.}), ("widen", {17: .90, 18: 1.}),
        ("plateau", {17: .84, 18: .94}), ("centered", {17: (1. + v[16]) / 2., 18: 1.}),
        ("narrow", {20: .8}), ("recenter", {19: .5, 20: .8}),
    ):
        joint[key] = dict(changes={layout.NAMES[i]: x for i, x in changes.items()}, **cost(changes))
    return dict(base_ratio=float(base.mean()), base_ratios=base.tolist(), constants=constants, joint=joint,
                curvature=float(layout.peaks(v[14:19]).max()))


def audit(archive, chart, rows, inputs, workers):
    prior = screen.reference(archive, chart)
    domain = layout.Domain(prior, expanded=True)
    placements = []
    for record in archive["selection"]["placements"]:
        d = b07_model.Design.read(record["design"])
        if d.key != record["code"]:
            raise ValueError("Mismatched B07 placement")
        placements.append((d, b07_model.Domain(d, expanded=True)))
    if (len(placements) != 10 or len(domain.active) != 17
            or len({d.key for d, _ in placements}) != 10
            or not any(d.key == screen.PARENT and np.array_equal(p.base, domain.base) for d, p in placements)):
        raise ValueError("Expected ten B07 placements including the frozen S3 winner")
    pairs = [(Path(p).stem, w) for p, _, _ in inputs for w in run.OBJECTIVES]
    fits = [archive["targets"][g]["orders"][screen.PARENT][w] for g, w in pairs]
    expected = [f["loss"] / row[-1] for f, row in zip(fits, rows, strict=True)]
    fixed = f9_search.start_rows(rows, [f["unit"] for f in fits])
    solve = screen.solver(prior, workers)

    def evaluate(values):
        changed = layout.updated(prior, values)
        _, info = solve(fixed, changed, 0, fixed=True)
        return info["ratios"]

    return dict(chart=chart, reference=screen.PARENT, pairs=pairs,
                **_measure(domain, placements, evaluate, expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "chart", "calibration", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    args = parser.parse_args()
    workers = run.pin(0, 4)
    rows = b01_place.training(args)
    chart = run.read(args.calibration)["chart"]
    result = audit(run.read(args.archive), chart, rows, args.input, workers)
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
