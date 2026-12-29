"""Training-only continuous placement for T17 with Color Follows Contrast."""

import os

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import qmc

from . import alt_order_run as run, b22_fit, b25_fit, b25_follow_fit, b25_follow_model as model
from . import b25_model, b25_place, control_landmarks, control_toning, f9_layout, f9_place, tone


ACTIVE = (0, 1, 2, 3, 4, 6, 7, 8, 10)
NAMES = ("tone_low_midtones", *f9_layout.NAMES[1:11])
STEPS, STARTS = b25_place.STEPS, 4
# The other limits either preserve an exact neutral reset or reserve the
# existing minimum distance between landmarks and the fixed endpoints.
_WIDER = {(6, "lower"): .1, (6, "upper"): 320., (8, "upper"): 800.,
          (10, "lower"): .0001, (10, "upper"): .9999}
_SEARCH_KEYS = {f"{NAMES[i]}:{side}": (i, side) for i, side in _WIDER}
_RESET_LIMITS = {
    (0, "lower"): "inherited 0.01-nit neutral reset minimum",
    (0, "upper"): "50-nit input maximum for neutral reset",
    (1, "lower"): "0.1-nit input minimum for neutral reset",
    (1, "upper"): "minimum distance below White",
    (7, "lower"): "minimum distance above White and input minimum for neutral reset",
    (7, "upper"): "Highlights input maximum for neutral reset",
}


class Domain:
    """Wrap F9's ordered map and pass only the eleven native knot slots to JAX."""

    def __init__(self, design, *, continuous_shapes=False, expanded=True, widening=()):
        if continuous_shapes or design.ties or not expanded:
            raise ValueError("Follow placement uses the expanded box and independent landmarks")
        if tuple(sorted(set(widening))) != tuple(widening) or any(k not in _SEARCH_KEYS for k in widening):
            raise ValueError("Invalid Follow search-bound expansion")
        self.widening = tuple(widening)
        d = self.knots = f9_layout.Domain(design, expanded=True)
        d.active = self.active = ACTIVE
        d.index = {i: k for k, i in enumerate(d.active)}
        d.lo[0] = control_landmarks.neutral(tone.LOWER[0])
        d.hi[1] = min(d.hi[1], 100. - control_landmarks.GAP)
        d.lo[7] = max(d.lo[7], 100. + control_landmarks.GAP)
        for key in self.widening:
            i, side = _SEARCH_KEYS[key]
            (d.lo if side == "lower" else d.hi)[i] = _WIDER[i, side]
        self.base = d.base[:11].copy()

    def unit(self):
        return self.knots.unit()

    def valid(self, values):
        v = np.asarray(values)
        return (v.shape == self.base.shape and np.array_equal(v[[5, 9]], self.base[[5, 9]])
                and self.knots.valid(np.r_[v, self.knots.base[11:]]))

    def unpack(self, unit):
        values, jacobian = self.knots.unpack(unit)
        return values[:11], jacobian[:11]

    def hits(self):
        """Report active sides of search and model constraints separately."""
        v = self.base
        if not self.valid(v):
            raise ValueError("Invalid shared Follow layout for the selected domain")
        hits = {}
        for i in ACTIVE:
            for conditional in (False, True):
                lo, hi, left, right = self.knots._interval(v, i, conditional=conditional)
                tolerance = f9_layout.EPS * (hi - lo) + 1.e-13
                for side, distance, limit, neighbor in (
                        ("lower", v[i] - lo, lo, left), ("upper", hi - v[i], hi, right)):
                    if distance > tolerance:
                        continue
                    name = NAMES[i]
                    key = f"{name}:{side}"
                    if neighbor is not None:
                        kind, cause = "model", f"minimum distance from {NAMES[neighbor]}"
                    elif key in _SEARCH_KEYS:
                        kind, cause = "search", "finite placement search range"
                    else:
                        kind, cause = "model", _RESET_LIMITS.get((i, side), "minimum Toning separation")
                    hits[key] = dict(landmark=name, side=side, value=float(v[i]), limit=float(limit),
                                     kind=kind, cause=cause,
                                     can_widen=kind == "search" and key not in self.widening)
        return hits


def updated(design, values):
    return replace(design, locations=tuple(map(float, values)))


def boundaries(design, **kwargs):
    return sorted(Domain(design, **kwargs).hits())


def regularizer(design, values):
    """Keep the B09 low-midtones travel term with no regional shape terms."""
    def cost(j):
        travel = np.log2(control_toning.nits(j) / design.source_floor)
        return .035 * max(0., 3. - travel)**2

    low = values[0]
    grad = np.zeros_like(values)
    grad[0] = (cost(low + 1.e-6) - cost(low - 1.e-6)) / 2.e-6
    return float(cost(low)), grad


def seed(design, index, *, widening=()):
    if index not in range(STARTS):
        raise ValueError("Expected one of four Follow placement starts")
    domain = Domain(design, widening=widening)
    if index == 0:
        return design
    sample = qmc.Sobol(len(ACTIVE), scramble=True, seed=944).random_base2(2)[index]
    weight = .125 if index < 3 else .4
    return updated(design, domain.unpack((1. - weight) * domain.unit() + weight * sample)[0])


def optimize(design, rows, workers, steps=STEPS, *, widening=()):
    layout = SimpleNamespace(Domain=partial(Domain, widening=widening), updated=updated,
                             boundaries=partial(boundaries, widening=widening))
    return f9_place.joint(
        rows, design, steps, workers=workers, expanded=True, program=design, layout_module=layout,
        regularizer=partial(regularizer, design), row_penalty=b25_follow_fit.placement_penalty(design),
        loss_fn=partial(f9_place._loss, backend=model.Placement),
        curvature_fn=partial(f9_place._curvature, backend=model.Placement),
    )


def training(args):
    rows, inputs = b25_place.training(args)
    if not args.continuous:
        if args.fits:
            raise ValueError("Follow seed fits require their shared placement")
        d = model.design()
        starts = [np.where(d.mask(mode), unit, d.origin) for mode, unit, *_ in rows]
        for unit in starts:
            unit[model.FOLLOW] = d.origin[model.FOLLOW]
    else:
        if not args.fits:
            raise ValueError("A supplied shared placement requires matched fixed Follow fits")
        previous = run.read(args.continuous)
        if previous["inputs"] != inputs or len(previous["next"]) != 1:
            raise ValueError("Mismatched shared placement inputs")
        d = model.design_from(b25_model.Design.read(previous["next"][0]["design"]))
        starts = []
        for info, (mode, _, _, normalizer) in zip(inputs, rows, strict=True):
            item = run.read(args.fits / (info["grade"] + ".json"))
            fit = item["fit"]
            if ((item["inputs"], item["mode"], item["code"], item["design"], item["budget"]) !=
                    (info, mode, d.key, d.fields(), list(b25_fit.BUDGET))
                    or fit["penalty_weight"] != b22_fit.TRAVEL_WEIGHT or fit["normalizer"] != normalizer):
                raise ValueError("Mismatched fixed Follow training fit")
            starts.append(np.asarray(fit["unit"]))
    return d, [(mode, unit, data, ref) for unit, (mode, _, data, ref) in zip(starts, rows, strict=True)], inputs


def place(args, previous=None):
    widening = previous["widening"] if previous else []
    if previous and not widening:
        return dict(seed=args.index, unused=True)
    workers = run.pin(args.index, STARTS)
    source, rows, inputs = training(args)
    if previous and (previous["inputs"] != inputs or previous["source"] != source.fields()):
        raise ValueError("Changed Follow inputs between placement passes")
    design = seed(source, args.index, widening=widening)
    placed, info = optimize(design, rows, workers, widening=widening)
    info.pop("scales")
    cost, _ = regularizer(placed, Domain(placed, widening=widening).base)
    return dict(inputs=inputs, seed=args.index, source=source.fields(), initial=design.fields(),
                design=placed.fields(), label="Follow continuous", steps=STEPS, placement=info,
                objective=info["ratio"] + cost, expanded=list(widening))


def collect(paths, previous=None):
    seeds = sorted((run.read(p) for p in paths), key=lambda r: r["seed"])
    if [r["seed"] for r in seeds] != list(range(STARTS)):
        raise ValueError("Expected all four Follow placement starts")
    widening = previous["widening"] if previous else []
    if previous and not widening:
        if not all(r.get("unused") for r in seeds):
            raise ValueError("An unnecessary placement retry produced fits")
        return previous
    if any(r.get("unused") for r in seeds):
        raise ValueError("Missing Follow placement fits")
    first = seeds[0]
    if any((r["inputs"], r["source"], r["steps"], r["expanded"]) !=
           (first["inputs"], first["source"], STEPS, widening) or not np.isfinite(r["objective"]) for r in seeds):
        raise ValueError("Mismatched Follow placement trials")
    if previous and (first["inputs"] != previous["inputs"] or first["source"] != previous["source"]):
        raise ValueError("Changed Follow inputs between placement passes")
    hits = {}
    for r in seeds:
        sides = Domain(model.Design.read(r["design"]), widening=widening).hits()
        if sides:
            hits[str(r["seed"])] = sides
    best = min(seeds, key=lambda r: (r["objective"], r["seed"]))
    return dict(inputs=first["inputs"], source=first["source"], next=[] if hits else [best], seeds=seeds,
                blocked=hits or None,
                widening=[] if previous else sorted({key for sides in hits.values() for key, hit in sides.items()
                                                      if hit["can_widen"]}),
                previous=previous)


def main():
    p = b25_place.parser()
    for name in ("continuous", "fits", "retry"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--trial", type=Path, action="append")
    args = p.parse_args()
    previous = run.read(args.retry) if args.retry else None
    run.save(args.output_dir, collect(args.trial, previous) if args.trial else place(args, previous))


if __name__ == "__main__":
    main()
