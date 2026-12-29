"""Search photographic grids with dynamic knots on B22 training pixels only."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_black, alt_order_run as run, b25_grid as grid, b25_layout as layout
from . import b25_model as model, b25_place as place, control_hue_select as hue, f9_place


STEPS, SAMPLES = 30, 1024


class Screen:
    """Keep pixel programs compiled across changes to the layout."""
    def __init__(self, d, rows, units, workers):
        self.source = d
        self.workers = min(workers, len(rows))
        self.rows = f9_place.sample_rows([(mode, np.asarray(z), data, ref)
                                         for z, (mode, _, data, ref) in zip(units, rows, strict=True)], SAMPLES)
        self.points = [(mode, hue.encode_destinations(z, hue.study.CENTERS), f9_place._blocks(data), ref)
                       for mode, z, data, ref in self.rows]
        self.travel = place.penalty(d)
        self.scales = None

    def transfer(self, z, v):
        # Maintain absolute source nits and Black lift. Input EV *offsets*
        # therefore change with the destination during this warm screen.
        moved = z.copy()
        moved[alt_black.LEVEL] = min(1., z[alt_black.LEVEL] * self.source.locations[6] / v[6])
        return moved

    def score(self, v):
        return self.scores([v])[0]

    def scores(self, values):
        def grade(item):
            mode, z, blocks, ref = item
            return [float(f9_place._loss(self.transfer(z, v), v, blocks, mode, self.source, False,
                                         backend=model.Placement)) / ref for v in values]

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return np.mean(list(pool.map(grade, self.points)), axis=0)

    def adjust(self, v):
        d = layout.updated(self.source, v)
        rows = [(mode, self.transfer(z, v), data, ref) for mode, z, data, ref in self.rows]
        _, info = place.optimize(d, rows, self.workers, STEPS, fixed=True, scales=self.scales,
                                 program=self.source, travel=self.travel)
        self.scales = info["scales"]
        return info["ratio"]


def main():
    parser = place.parser()
    parser.add_argument("--continuous", type=Path, required=True)
    parser.add_argument("--study", type=Path, action="append")
    parser.add_argument("--refine", type=Path)
    args = parser.parse_args()
    workers = run.pin(args.index or 0, 2)
    rows, inputs = place.training(args)
    reference = run.read(args.continuous)
    if reference["inputs"] != inputs:
        raise ValueError("Changed placement data")
    entry, = reference["next"]
    d = model.Design.read(entry["design"])
    screen = Screen(d, rows, entry["placement"]["units"], workers)
    if args.study:
        studies = [run.read(p) for p in args.study]
        if any(s["inputs"] != inputs or s["continuous"] != entry["design"] for s in studies):
            raise ValueError("Inconsistent screen inputs")
        picks = grid.choose(studies)
        for p in picks:
            candidate = layout.updated(d, p["v"])
            p.update(design=candidate.fields(), neighbors=grid.neighbors(d, p, screen))
        if not picks:
            raise ValueError("No distinct rounded layouts")
        result = dict(next=picks, trials=studies, fixed_reference=float(screen.score(layout.Domain(d).base)))
    else:
        level = args.index
        if args.refine:
            report = run.read(args.refine)
            if report["selected"] is not None or report["inputs"] != inputs:
                raise ValueError("Refinement requires a failed first screen on the same data")
            closest = report["ranking"][:2]
            d = model.Design.read(report["models"][closest[args.index % len(closest)]]["design"])
            level = 2
        result = grid.search(d, level, screen)
    run.save(args.output_dir, dict(result, inputs=inputs, continuous=entry["design"], steps=STEPS, samples=SAMPLES))


if __name__ == "__main__":
    main()
