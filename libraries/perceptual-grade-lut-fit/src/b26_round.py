"""Training-only photographic rounding of B26 Precision under the OpenDRT view."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b25_grid as grid, b25_layout as layout, b25_place, b25_round
from . import b26_model, b26_place as place, b26_view as view, f9_place


class Domain:
    """Reuse the exact B26 placement limits, including any expansion from a retry."""
    def __init__(self, design, expanded):
        self.design = design
        self.native = place.Domain(design, widening=expanded)
        self.knots = self.native.shared.knots
        self.peak_limits = (layout.PEAK[0], self.native.upper)
        self.base = self.native.base

    def valid(self, v):
        return self.native.valid(v)

    def interior(self, v):
        return self.valid(v) and not place.Domain(
            layout.updated(self.design, v), widening=self.native.widening).hits()


class Screen:
    """Share the B25 sampling and warm transfer, using the B26 view for every score."""
    def __init__(self, d, rows, units, workers, expanded):
        self.sample = b25_round.Screen(d, rows, units, workers)
        domain = partial(place.Domain, widening=expanded)
        self.adapter = SimpleNamespace(Domain=domain, boundaries=lambda d, **opts: sorted(domain(d, **opts).hits()))

    def score(self, v):
        return self.scores([v])[0]

    def scores(self, values):
        sample = self.sample

        def grade(item):
            mode, z, blocks, ref = item
            return [float(f9_place._loss(sample.transfer(z, v), v, blocks, mode, sample.source, False,
                                         backend=view.Backend)) / ref for v in values]

        with ThreadPoolExecutor(max_workers=sample.workers) as pool:
            return np.mean(list(pool.map(grade, sample.points)), axis=0)

    def adjust(self, v):
        sample = self.sample
        rows = [(mode, sample.transfer(z, v), data, ref) for mode, z, data, ref in sample.rows]
        _, info = f9_place.joint(
            rows, layout.updated(sample.source, v), b25_round.STEPS, fixed=True, expanded=True,
            workers=sample.workers, scales=sample.scales, program=sample.source, row_penalty=sample.travel,
            layout_module=self.adapter, loss_fn=partial(f9_place._loss, backend=view.Backend),
            curvature_fn=partial(f9_place._curvature, backend=view.Backend))
        if info["boundaries"]:
            raise ValueError("Rounded B26 screen reached a placement boundary")
        sample.scales = info["scales"]
        return info["ratio"]


def training(args):
    pairs = tuple((Path(path).stem, mode) for path, mode, _ in args.input)
    place.check_grades(pairs, all_grades=True)
    rows, inputs = [], []
    for path, mode, ref in args.input:
        data, pilot, info = view.training(args.chart, Path(path), args.profile, mode, Path(ref))
        if info["photo_count"] != 100 or (mode == "xyz" and pilot.get("view") is not None):
            raise ValueError("Mismatched B26 photo profile or pilot view")
        rows.append((mode, pilot["fit"]["unit"], data, pilot["pilot"]["loss"]))
        inputs.append(info)
    return rows, inputs


def placement(reference, inputs):
    seeds = reference["seeds"]
    if (reference.get("view") != view.VIEW or reference["inputs"] != inputs or reference["blocked"]
            or reference["variant"] != "precision" or len(reference["next"]) != 1
            or sorted(s["seed"] for s in seeds) != list(range(place.STARTS))):
        raise ValueError("Expected a complete B26 Precision OpenDRT placement on the same training inputs")
    entry, = reference["next"]
    if entry not in seeds or any(s["steps"] != place.ROUND_STEPS or s["inputs"] != inputs
                                 or s.get("view") != view.VIEW or s["expanded"] != entry["expanded"]
                                 or s["variant"] != "precision" for s in seeds):
        raise ValueError("Mismatched B26 rounding placement trials")
    d = b26_model.Design.read(entry["design"])
    if d.law != "precision" or place.Domain(d, widening=entry["expanded"]).hits():
        raise ValueError("Expected an interior Precision layout")
    return d, entry


def shortlist(studies, d, screen, provenance):
    if (sorted(s["level"] for s in studies) not in ([0, 1], [2, 2])
            or any(s.get(k) != v for s in studies for k, v in provenance.items())):
        raise ValueError("Inconsistent B26 grid studies")
    domain = Domain(d, provenance["expanded"])
    picks = grid.choose(studies)
    if not picks:
        raise ValueError("No distinct rounded layouts")
    for p in picks:
        p.update(design=layout.updated(d, p["v"]).fields(),
                 neighbors=grid.neighbors(d, p, screen, domain=domain))
    return dict(next=picks, trials=studies, fixed_reference=float(screen.score(domain.base)))


def refinement(report, index, inputs):
    if (report["selected"] is not None or report["inputs"] != inputs or report.get("view") != view.VIEW
            or not report["ranking"]):
        raise ValueError("Refinement requires a failed first screen on the same data and view")
    closest = report["ranking"][:2]
    d = b26_model.Design.read(report["models"][closest[index % len(closest)]]["design"])
    if d.law != "precision":
        raise ValueError("Expected a B26 Precision refinement center")
    return d


def main():
    parser = b25_place.parser()
    parser.add_argument("--continuous", type=Path, required=True)
    parser.add_argument("--study", type=Path, action="append")
    parser.add_argument("--refine", type=Path)
    args = parser.parse_args()
    if not args.study and args.index not in (0, 1):
        parser.error("Expected --index 0 or 1 for a grid search")
    workers = run.pin(args.index or 0, 2)
    rows, inputs = training(args)
    d, entry = placement(run.read(args.continuous), inputs)
    expanded = entry["expanded"]
    provenance = dict(inputs=inputs, view=view.VIEW, continuous=d.fields(), expanded=expanded,
                      steps=b25_round.STEPS, samples=b25_round.SAMPLES)
    screen = Screen(d, rows, entry["placement"]["units"], workers, expanded)
    if args.study:
        result = shortlist([run.read(p) for p in args.study], d, screen, provenance)
    else:
        level = args.index
        if args.refine:
            d = refinement(run.read(args.refine), args.index, inputs)
            level = 2
        result = grid.search(d, level, screen, domain=Domain(d, expanded))
    run.save(args.output_dir, dict(result, **provenance))


if __name__ == "__main__":
    main()
