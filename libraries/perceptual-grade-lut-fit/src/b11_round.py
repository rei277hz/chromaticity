"""Training-only grouped photographic rounding and fixed-setting sensitivity."""
import argparse
from dataclasses import replace
from functools import lru_cache, partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_black, alt_order_run as run, b01_place, b09_layout, b10_model
from . import b11_grid as grid, b11_model as model, control_hue_select as hue, f9_place

WIDTH, STEPS, SAMPLES = 8, 30, 1024
SOURCE = "B10-008"


def parent(args):
    row = run.read(args.continuous)
    if (row["code"] != SOURCE or row["budget"] != [4, 200] or not row["moderate"]
            or row["penalty"] != .008 or row["chart"] != run.read(args.calibration)["chart"]):
        raise ValueError("Expected B10-008 and the same 256 training chart")
    src = b10_model.Design.read(row["design"])
    if src.key != SOURCE or src.authority != (1.6, 1.6):
        raise ValueError("Unexpected continuous design")
    rows = []
    for path, mode, _ in args.input:
        target = row["targets"][Path(path).stem]
        if target["mode"] != mode:
            raise ValueError("Unexpected B10 mode")
        for w in run.OBJECTIVES:
            rows.append(target["values"][w]["unit"])
    data = b01_place.training(args)
    samples = f9_place.sample_rows([(mode, np.array(z), pixels, denom)
                                    for z, (mode, _, pixels, denom) in zip(rows, data, strict=True)], SAMPLES)
    return grid.Grid(src), samples, row["chart"]


class Screen:
    """The discrete coordinates stay dynamic in JAX, including both saturation bends."""
    def __init__(self, domain, samples, workers):
        self.domain = domain
        self.workers = workers
        self.scales = None
        self.loss = partial(f9_place._loss, backend=model)
        self.points = [(mode, hue.encode_destinations(z, hue.study.CENTERS), f9_place._blocks(data))
                       for mode, z, data, _ in samples]
        self.base = self.losses(domain.source)
        if (self.base <= 0.).any():
            raise ValueError("A B10-008 training denominator is zero")
        self.rows = [(mode, z, data, ref) for (mode, z, data, _), ref in zip(samples, self.base, strict=True)]

    def transport(self, z, endpoint):
        moved = z.copy()
        moved[alt_black.LEVEL] = min(1., moved[alt_black.LEVEL] * self.domain.design.locations[6] / endpoint)
        return moved

    def losses(self, point):
        v = self.domain.native(point)
        errors = [float(self.loss(self.transport(z, point[6]), v, blocks, mode, self.domain.design, False))
                  for mode, z, blocks in self.points]
        if not np.isfinite(errors).all():
            raise ValueError("Nonfinite B11 training score")
        return np.asarray(errors)

    @lru_cache(maxsize=None)
    def score(self, point):
        return float(np.mean(self.losses(point) / self.base))

    @lru_cache(maxsize=None)
    def adjust(self, point):
        # These short warm adjustments only rank layouts. The four independent
        # per-grade starts use B10-008's full travel objective and all training rows.
        d = self.domain.model(point)
        rows = [(mode, self.transport(z, point[6]), data, loss) for mode, z, data, loss in self.rows]
        _, info = f9_place.joint(rows, d, STEPS, fixed=True, workers=self.workers, expanded=True,
                                  scales=self.scales, program=self.domain.design, layout_module=b09_layout,
                                  loss_fn=self.loss, curvature_fn=partial(f9_place._curvature, backend=model))
        self.scales = info["scales"]
        return float(info["ratio"])


def beam(domain, screen, fine):
    start = domain.nearest_legal(fine)
    kept = {start}
    seen = {start}
    history = []
    frontier = [start]

    def rank(p):
        return screen.adjust(p), p

    # Hold a place for exact grey and peak alternatives even if the direct
    # transfer is a poor initialization for their readjusted settings.
    anchors = []
    for i, ev in grid.ANCHORS.items():
        point = grid.shifted(start, [i], [ev])
        if not domain.legal(point):
            raise ValueError("Invalid photographic anchor")
        anchors.append(dict(name=grid.NAMES[i], value=ev, ratio=screen.score(point),
                            adjusted_ratio=screen.adjust(point)))
        kept.add(point)
    for sweep in (1, 2):
        for name, cols in grid.GROUPS:
            proposals = {p for current in frontier for p in domain.moves(current, cols, fine)} - seen
            seen.update(proposals)
            ordered = sorted(proposals, key=lambda p: (screen.score(p), p))
            trials = ordered[:WIDTH]
            kept.update(trials)
            frontier = sorted(set(frontier + trials), key=rank)[:WIDTH]
            history.append(dict(sweep=sweep, group=name, fine=fine, proposals=len(proposals),
                                adjusted=len(trials), best=grid.record(frontier[0])["grid"],
                                ratio=screen.adjust(frontier[0])))
    return kept, anchors, history


def study(domain, screen, fine, chart):
    kept, anchors, history = beam(domain, screen, fine)
    direct = domain.direct(fine)
    nearest = domain.nearest_legal(fine)
    candidates = []
    for point in sorted(kept | {direct}):
        candidates.append(dict(**grid.record(point), direct=point == direct, nearest=point == nearest,
                               legal=domain.legal(point), ratio=screen.score(point), adjusted_ratio=screen.adjust(point)))
    return dict(chart=chart, source=SOURCE, parent=domain.design.fields(), fine=fine,
                history=history, anchors=anchors, candidates=candidates)


def choose(studies, domain):
    coarse, fine = studies
    if (coarse["fine"] or not fine["fine"] or coarse["chart"] != fine["chart"] or
            coarse["parent"] != fine["parent"] or any(s["source"] != SOURCE for s in studies)):
        raise ValueError("Mismatched B11 grid studies")
    order = lambda r: (r["adjusted_ratio"], tuple(r["grid"][k] for k in grid.NAMES))
    pool = sorted((r for s in studies for r in s["candidates"] if r["legal"]
                   and domain.supported(tuple(r["grid"][k] for k in grid.NAMES))), key=order)
    picks = []

    def take(label, choices):
        for item in choices:
            if not any(other["grid"] == item["grid"] for other in picks):
                picks.append(dict(item, label=label))
                break

    take("Direct coarse snap", (r for r in coarse["candidates"] if r["direct"]))
    take("Grouped coarse", (r for r in pool if not r["fine"]))
    take("Nearest fine", (r for r in fine["candidates"] if r["nearest"]))
    take("Grouped fine", (r for r in pool if r["fine"]))
    for label, indices in (("18% grey", (1, 4)), ("1,000 nits", (7, 8))):
        take(label, (r for r in pool if any(grid.NAMES[i] in r["special"] for i in indices)))
    while len(picks) < 6:
        count = len(picks)
        take("Training alternative", pool)
        if len(picks) == count:
            raise ValueError("Insufficient distinct B11 grids")
    return picks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "calibration", "continuous", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, choices=(0, 1))
    parser.add_argument("--studies", type=Path)
    args = parser.parse_args()
    workers = run.pin(args.index or 0, 2 if not args.studies else 1)
    domain, samples, chart = parent(args)
    screen = Screen(domain, samples, workers)
    if not args.studies:
        run.save(args.output_dir, study(domain, screen, bool(args.index), chart))
        return
    studies = [run.read(args.studies / f"{i}.json") for i in range(2)]
    if studies[0]["chart"] != chart or studies[0]["parent"] != domain.design.fields():
        raise ValueError("Stale B11 training search")
    entries = []
    for i, item in enumerate(choose(studies, domain)):
        point = tuple(item["grid"][name] for name in grid.NAMES)
        d = replace(domain.model(point), seed=i)
        if not np.isclose(screen.score(point), item["ratio"], rtol=1.e-10, atol=1.e-12):
            raise ValueError("Inconsistent sampled B11 score")
        entries.append(dict(item, code=d.key, design=d.fields(), penalty=.008,
                            neighbors=domain.neighbors(point, screen.score)))
    run.save(args.output_dir, dict(chart=chart, source=SOURCE, next=entries, anchors=studies[0]["anchors"],
                                   history=[r for s in studies for r in s["history"]]))


if __name__ == "__main__":
    main()
