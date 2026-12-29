"""Place the fourteen shared landmarks on the open pair or all nine training grades."""
from functools import partial
import os
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b09_layout, b25_fit, b25_follow_place as follow
from . import b25_layout as layout, b25_model, b25_place, b26_model, control_landmarks, f9_layout, f9_place
from .b25_saturation_fit import GRADES


STARTS, STEPS = 4, b25_place.STEPS
ROUND_STEPS = 300
CAP, TARGET, RETRY_TARGET = 15., 12.5, 11.
_PEAK = "regional_peak:upper"


def factory(variant, base):
    """Keep the original evaluator and its physical Grade controls unchanged."""
    if variant == "original":
        return b25_model, base
    return b26_model, b26_model.design_from(base, variant)


class Domain:
    """Combine Follow's expandable knot box with B25's five regional coordinates."""
    active = layout.ACTIVE

    def __init__(self, design, *, widening=(), continuous_shapes=False, expanded=True):
        self.widening = tuple(widening)
        if tuple(sorted(set(widening))) != self.widening:
            raise ValueError("Expected distinct sorted expansions")
        self.shared = follow.Domain(design, continuous_shapes=continuous_shapes, expanded=expanded,
                                    widening=tuple(k for k in widening if k != _PEAK))
        self.inner = layout.Domain(design)
        self.inner.knots = self.shared.knots
        self.base = self.inner.base
        self.upper = control_landmarks.neutral(160000. if _PEAK in widening else 40000.)

    def valid(self, values):
        # B25 checks the regional gaps and the two inactive knot slots.
        v = np.asarray(values)
        return (v.shape == self.base.shape and layout.PEAK[0] <= v[15] <= self.upper
                and self.inner.valid(np.r_[v[:15], layout.PEAK[0]]))

    def unit(self):
        u = self.inner.unit()
        u[-1] = (self.base[15] - layout.PEAK[0]) / (self.upper - layout.PEAK[0])
        return u

    def unpack(self, unit):
        v, jac = self.inner.unpack(unit)
        jac[15, -1] = self.upper - layout.PEAK[0]
        v[15] = layout.PEAK[0] + unit[-1] * jac[15, -1]
        return v, jac

    def hits(self):
        if not self.valid(self.base):
            raise ValueError("Invalid B26 placement")
        hits = self.shared.hits()

        def contact(i, side, limit, cause):
            name = layout.NAMES[i]
            key = f"{name}:{side}"
            hits[key] = dict(landmark=name, side=side, value=float(self.base[i]), limit=float(limit),
                             cause=cause, kind="search" if key == _PEAK else "model",
                             can_widen=key == _PEAK and key not in self.widening)

        eps = f9_layout.EPS
        if self.base[11] <= eps:
            contact(11, "lower", 0., "start of the regional axis")
        levels = np.r_[self.base[11:15], 1.]
        for i, (width, gap) in enumerate(zip(np.diff(levels), (.05, .05, .10, .10), strict=True)):
            if width <= gap + eps:
                contact(11 + i, "upper", levels[i + 1] - gap, "minimum regional interval")
                if i < 3:
                    contact(12 + i, "lower", levels[i] + gap, "minimum regional interval")
        u = self.unit()[-1]
        if u <= eps:
            contact(15, "lower", layout.PEAK[0], "unblended neutral axis")
        if u >= 1. - eps:
            contact(15, "upper", self.upper, "finite placement search range")
        return hits


def regularizer(design, v, *, target):
    """Use the original travel and curvature objective, optionally tightening the soft target."""
    native = np.r_[v[:11], design.shapes, v[11:15], 1.]
    cols = [0, 14, 15, 16, 17]
    delta = np.eye(len(native))[cols] * 1.e-6
    costs = b09_layout.costs(design, np.vstack([native, native + delta, native - delta]), target=target)
    grad = np.zeros_like(v)
    grad[[0, 11, 12, 13, 14]] = (costs[1:6] - costs[6:]) / 2.e-6
    # A plateau of zero width erases the entire full-strength shadow
    # region. Prefer room to edit dark colors without changing the domain.
    deficit = max(.04 - v[11], 0.)
    grad[11] -= 20. * deficit
    # Keep the outside tint anchors distinct from black and White in
    # J_A. A collapsed interval makes a tint change very abruptly.
    black, white = max(2. - v[2], 0.), max(v[4] - 95., 0.)
    grad[2] -= .02 * black
    grad[4] += .02 * white
    return float(costs[0]) + 10. * deficit**2 + .01 * (black**2 + white**2), grad


def optimize(design, rows, workers, *, backend, widening=(), target=CAP, steps=STEPS):
    domain = partial(Domain, widening=widening)
    adapter = SimpleNamespace(Domain=domain, updated=layout.updated,
                              boundaries=lambda d, **opts: sorted(domain(d, **opts).hits()))
    return f9_place.joint(
        rows, design, steps, workers=workers, expanded=True, program=design, layout_module=adapter,
        regularizer=partial(regularizer, design, target=target), row_penalty=b25_place.penalty(design),
        loss_fn=partial(f9_place._loss, backend=backend),
        curvature_fn=partial(f9_place._curvature, backend=backend),
    )


def check_grades(pairs, all_grades):
    if all_grades:
        if (len(pairs) != 9 or len({g for g, _ in pairs}) != 9
                or tuple(g for g, mode in pairs if mode == "xyz") != GRADES
                or sum(mode == "aces" for _, mode in pairs) != 7):
            raise ValueError("Expected both XYZ and seven distinct ACES training grades")
    elif pairs != tuple((g, "xyz") for g in GRADES):
        raise ValueError("Expected both open XYZ training grades in order")


def training(args, *, all_grades=False, view=None):
    previous = run.read(args.continuous)
    entry, = previous["next"]
    base = b25_model.Design.read(entry["design"])
    engine, d = factory(args.variant, base)
    if view and (not all_grades or args.variant != "precision"):
        raise ValueError("The OpenDRT study requires nine-grade Precision placement")
    load = view.training if view else b25_fit.training
    rows, inputs = [], []
    check_grades(tuple((Path(p).stem, mode) for p, mode, _ in args.input), all_grades)
    for path, mode, ref in args.input:
        data, pilot, info = load(args.chart, Path(path), args.profile, mode, Path(ref))
        if info not in previous["inputs"] or info["photo_count"] != 100:
            raise ValueError("Changed B25 charts or photographic weights")
        unit = np.where(base.mask(mode), pilot["fit"]["unit"], d.origin)
        if engine is b26_model:
            unit = d.transport_pilot(unit)
        rows.append((mode, unit, data, pilot["pilot"]["loss"]))
        inputs.append(info)
    if all_grades and inputs != previous["inputs"]:
        raise ValueError("Expected the same nine training inputs and order as B25")
    return engine, d, rows, inputs


def seed(d, index):
    """Reuse the nine-grade placement, a local Sobol draw and two varied B22 starts."""
    if index not in range(STARTS):
        raise ValueError("Expected one of four B26 placement starts")
    if index < 2:
        return layout.seed(d, index)
    base = layout.updated(d, layout.Domain(b25_model.design()).base)
    return layout.seed(base, index)


def retry_settings(previous):
    if previous is None:
        return [], TARGET
    return previous["widening"], RETRY_TARGET if previous["curvature_retry"] else TARGET


def place(args, previous=None, *, all_grades=False, view=None, steps=STEPS):
    widening, target = retry_settings(previous)
    if previous and not widening and target == TARGET:
        return dict(seed=args.index, unused=True)
    workers = run.pin(args.index, STARTS)
    engine, source, rows, inputs = training(args, all_grades=all_grades, view=view)
    if previous and (previous["inputs"], previous["source"], previous["variant"]) != (
            inputs, source.fields(), args.variant):
        raise ValueError("Changed placement inputs between passes")
    initial = seed(source, args.index)
    backend = view.Backend if view else engine.Placement
    d, info = optimize(initial, rows, workers, backend=backend, widening=widening, target=target, steps=steps)
    info.pop("scales")
    cost, _ = regularizer(d, Domain(d, widening=widening).base, target=target)
    return dict(variant=args.variant, inputs=inputs, seed=args.index, source=source.fields(),
                initial=initial.fields(), design=d.fields(), label="B26 " + args.variant, steps=steps,
                placement=info, objective=info["ratio"] + cost, expanded=widening, target=target,
                curvature=b09_layout.peaks(d).tolist(), **({"view": view.VIEW} if view else {}))


def collect(paths, previous=None, *, all_grades=False, view=None, steps=STEPS):
    seeds = sorted((run.read(p) for p in paths), key=lambda r: r["seed"])
    if [r["seed"] for r in seeds] != list(range(STARTS)):
        raise ValueError("Expected four B26 placement starts")
    widening, target = retry_settings(previous)
    if previous:
        if any(seed["steps"] != steps for seed in previous["seeds"]):
            raise ValueError("Changed placement budget between passes")
        if previous.get("view") != (view.VIEW if view else None):
            raise ValueError("Changed display view between placement passes")
        check_grades(tuple((r["grade"], r["mode"]) for r in previous["inputs"]), all_grades)
    if previous and not widening and target == TARGET:
        if not all(r.get("unused") for r in seeds):
            raise ValueError("Unexpected B26 retry fits")
        return previous
    if any(r.get("unused") for r in seeds):
        raise ValueError("Missing B26 placement fits")
    first = seeds[0]
    inputs, source, variant = first["inputs"], first["source"], first["variant"]
    if previous and (previous["inputs"], previous["source"], previous["variant"]) != (inputs, source, variant):
        raise ValueError("Changed placement inputs between passes")
    check_grades(tuple((r["grade"], r["mode"]) for r in inputs), all_grades)
    engine, _ = factory(variant, b25_model.design())
    hits, eligible = {}, []
    for row in seeds:
        if row.get("view") != (view.VIEW if view else None):
            raise ValueError("Mismatched placement display view")
        if ((row["inputs"], row["source"], row["variant"], row["steps"], row["expanded"], row["target"]) !=
                (inputs, source, variant, steps, widening, target) or not np.isfinite(row["objective"])):
            raise ValueError("Mismatched B26 placement trials")
        design = engine.Design.read(row["design"])
        sides = Domain(design, widening=widening).hits()
        if sides:
            hits[str(row["seed"])] = sides
        peaks = b09_layout.peaks(design)
        if not np.allclose(row["curvature"], peaks, rtol=1.e-12, atol=1.e-12):
            raise ValueError("Mismatched regional curvature")
        if max(peaks) <= CAP + 1.e-12:
            eligible.append(row)
    best = min(eligible, key=lambda r: (r["objective"], r["seed"])) if eligible and not hits else None
    expand = sorted({key for sides in hits.values() for key, hit in sides.items() if hit["can_widen"]})
    return dict(variant=variant, inputs=inputs, source=source, next=[best] if best else [], seeds=seeds,
                blocked=hits or (None if best else {"curvature": "No start at or below 15"}),
                widening=[] if previous else expand, curvature_retry=not previous and not eligible,
                previous=previous, **({"view": view.VIEW} if view else {}))


def main():
    p = b25_place.parser()
    p.add_argument("--variant", default="original")
    p.add_argument("--all-grades", action="store_true")
    p.add_argument("--opendrt", action="store_true")
    p.add_argument("--rounding", action="store_true")
    p.add_argument("--continuous", type=Path)
    p.add_argument("--retry", type=Path)
    p.add_argument("--trial", type=Path, action="append")
    args = p.parse_args()
    previous = run.read(args.retry) if args.retry else None
    view = None
    if args.opendrt:
        from . import b26_view as view
    if args.rounding and not (view and args.all_grades):
        p.error("Rounding requires all nine grades with the OpenDRT view")
    options = dict(all_grades=args.all_grades, view=view, steps=ROUND_STEPS if args.rounding else STEPS)
    result = collect(args.trial, previous, **options) if args.trial else place(args, previous, **options)
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
