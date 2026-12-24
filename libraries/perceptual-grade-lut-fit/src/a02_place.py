"""Training-only A02 placements, sharded over starts and then over finalists."""
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import a02_model, alt_order_run as run, f9_layout as layout, f9_model as model, f9_place, f9_search


def rank(trial):
    p = trial["placement"]
    return p["ratio"], p["seed"]


def seeds(jobs, family):
    if (any(j["family"] != family for j in jobs)
            or sorted(i for j in jobs for i in j["indices"]) != list(range(8))):
        raise ValueError("Missing or mismatched A02 placement seeds")
    return sorted((r for j in jobs for r in j["trials"]), key=rank)


def search(rows, code, slot, workers, previous=()):
    base = a02_model.family(code)
    trials, errors, archive = [], [], []

    def solve(d, points, steps, seed, phase, expanded):
        try:
            result, detail = f9_place.joint(points, d, steps, workers=workers, expanded=expanded)
        except FloatingPointError as exc:
            errors.append(dict(seed=seed, phase=phase, reason=str(exc)))
            return None
        units = detail.pop("units")
        detail.pop("scales")
        placement = dict(detail, name=code, seed=seed, phase=phase, expanded=expanded,
                         shapes=list(result.shapes), locations=list(result.locations))
        archive.append(placement)
        return dict(design=result.fields(), placement=placement, units=units)

    indices = []
    if not previous:
        indices = [slot, slot + 4]
        for i in indices:
            d = layout.seed(base, i)
            start = f9_search.start_rows(rows, [model.remap(z, model.BASELINE, d) for _, z, _, _ in rows])
            attempt = solve(d, start, 350, i, "seed", False)
            if attempt:
                trials.append(attempt)
    else:
        ranked = seeds(previous, code)
        if slot < len(ranked):
            trial = ranked[slot]
            i = trial["placement"]["seed"]
            indices.append(i)
            d = model.Design.read(trial["design"])
            chosen = solve(d, f9_search.start_rows(rows, trial["units"]), 2400, i, "refine", False)
            if chosen and chosen["placement"]["boundaries"]:
                d = model.Design.read(chosen["design"])
                hard = set(layout.boundaries(d, expanded=True))
                if set(chosen["placement"]["boundaries"]) - hard:
                    chosen = solve(d, f9_search.start_rows(rows, chosen["units"]), 2400, i, "expand", True)
            if chosen:
                trials.append(chosen)
    return dict(family=code, indices=indices, trials=trials, placements=archive, errors=errors)


def main():
    parser = f9_search.arguments()
    parser.add_argument("--previous", type=Path, action="append", default=[])
    args = parser.parse_args()
    workers = run.pin(args.index, args.lanes)
    family, slot = divmod(args.index, 2 if args.previous else 4)
    rows = f9_search.training(args)
    run.save(args.output_dir, search(rows, a02_model.FAMILIES[family], slot, workers,
                                     [run.read(path) for path in args.previous]))


if __name__ == "__main__":
    main()

