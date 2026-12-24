"""Select an interior refinement and measure both neighbors on each independent axis."""
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import a02_model, a02_place, alt_order_run as run, f9_beam, f9_layout as layout
from . import f9_model as model, f9_place, f9_search


def refined(code, initial, refinements):
    ranked = a02_place.seeds(initial, code)
    expected = [r["placement"]["seed"] for r in ranked[:2]]
    if (any(r["family"] != code for r in refinements)
            or [i for r in refinements for i in r["indices"]] != expected):
        raise ValueError("Unmatched A02 placement refinements")
    valid, rejected = [], []
    for record in refinements:
        for trial in record["trials"]:
            p = trial["placement"]
            design = model.Design.read(trial["design"])
            hits = layout.boundaries(design, expanded=p["expanded"])
            if hits != p["boundaries"] or p["name"] != code:
                raise ValueError("Inconsistent A02 placement")
            if hits:
                rejected.append(dict(name=code, reason=f'Seed {p["seed"]} reached search boundary', boundaries=hits))
            else:
                valid.append(trial)
    return min(valid, key=a02_place.rank, default=None), rejected


def fixed(rows, name, design, workers):
    # The A02 and R01 grids are frozen historical choices. Remeasure grid
    # support under the current ranges, without another placement search.
    warm = f9_search.start_rows(rows, [model.remap(z, model.BASELINE, design) for _, z, _, _ in rows])
    _, info = f9_place.joint(warm, design, 350, fixed=True, workers=workers)
    units = info.pop("units")
    info.pop("scales")
    p = dict(info, name=name, phase="fixed", expanded=False,
             locations=list(design.locations), shapes=list(design.shapes))
    return dict(design=design.fields(), placement=p, units=units)


def main():
    args = f9_search.arguments().parse_args()
    i = args.index
    workers = run.pin(i, args.lanes)
    rows = f9_search.training(args)
    jobs, rejected = [], []
    known = i >= len(a02_model.FAMILIES)
    if known:
        name, design = (("A02", a02_model.A02), ("R01", a02_model.R01))[i - len(a02_model.FAMILIES)]
        parent = fixed(rows, name, design, workers)
    else:
        name = a02_model.FAMILIES[i]
        for phase, count in (("seed", 4), ("refine", 2)):
            jobs.extend(run.read(args.selection / f"{phase}-{i * count + j}.json") for j in range(count))
        parent, rejected = refined(name, jobs[:4], jobs[4:])
    result = f9_beam.beam(rows, parent, workers, nearest_only=known)
    result.update(name=name, rejected=rejected,
                  placements=[p for job in jobs for p in job["placements"]],
                  placement=parent["placement"] if parent else None)
    result["errors"].extend(e for job in jobs for e in job["errors"])
    if known and result["nearest"] is None:
        raise ValueError(f"Failed to remeasure {name} grid support")
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()

