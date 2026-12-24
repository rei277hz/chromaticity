"""Choose interior placements and freeze rounded candidates using only training colors."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, f9_beam, f9_layout as layout, f9_model as model, f9_search


MAX_FAMILIES = 12
REFERENCE = "f9-044"


def read_jobs(folder, count):
    rows = [run.read(folder / f"{i}.json") for i in range(count)]
    if any(row is None for row in rows):
        raise ValueError("Missing F9 search job")
    return rows


def family_order(entries, count):
    """Keep distinct curve families, sharing and range probes before filling by loss."""
    ordered = []
    designs = [(r, model.Design.read(r["design"])) for r in entries]

    def take(predicate):
        for r, d in designs:
            if predicate(d):
                if r not in ordered:
                    ordered.append(r)
                return

    take(lambda d: True)
    take(lambda d: not d.ranges and not d.ties and d.floor == .1 and d.black == "current")
    for black in model.BLACKS:
        take(lambda d: d.black == black and not d.ranges)
    take(lambda d: len(d.ties) >= 2)
    take(lambda d: bool(d.ties))
    take(lambda d: len(d.ranges) >= 2)
    take(lambda d: bool(d.ranges))
    take(lambda d: d.shapes != model.SHAPES)
    take(lambda d: d.floor < .1)
    ordered.extend(r for r in entries if r not in ordered)
    return ordered[:count]


def choose(proposals, placements):
    interior, records, rejected = [], [], []
    for spec, trial in zip(proposals["next"], placements, strict=True):
        if spec != trial["spec"]:
            raise ValueError("Wrong F9 placement")
        best = trial["best"]
        records.extend(trial["placements"])
        if not best:
            rejected.append(dict(name=spec["name"], reason="No finite placement", errors=trial["errors"]))
            continue
        design = model.Design.read(best["design"])
        p = best["placement"]
        hits = layout.boundaries(design, expanded=p["expanded"], continuous_shapes=spec["continuous"])
        if hits != p["boundaries"]:
            raise ValueError("Inconsistent placement boundary record")
        if hits or spec["continuous"] or spec["fixed"]:
            reason = ("Search boundary" if hits else
                      "Continuous shapes probe" if spec["continuous"] else "Fixed control")
            rejected.append(dict(name=spec["name"], reason=reason, boundaries=hits))
            continue
        interior.append(best)
    interior.sort(key=lambda r: r["placement"]["ratio"])
    return dict(next=family_order(interior, MAX_FAMILIES), placements=records, rejected=rejected,
                screen=proposals["screen"], families=len(placements), interior=len(interior))


def candidate(code, role, d, parent=None, measurement=None):
    return dict(code=code, role=role, design=d.fields(), placement=parent,
                grid=layout.grid_values(d), neighbors=measurement["neighbors"] if measurement else [],
                ratio=measurement["ratio"] if measurement else None)


def shortlist(selection, rounds):
    """Evaluate the continuous control, direct snaps and beam winners with fresh starts."""
    entries = [candidate(REFERENCE, "Reference", model.BASELINE)]
    choices = selection["next"]
    if choices:
        winner = choices[0]
        entries.append(candidate("continuous", "Continuous", model.Design.read(winner["design"]),
                                 winner["placement"]))
    rounded = []
    for parent, job in zip(choices, rounds, strict=True):
        if job["source"] != parent["design"]:
            raise ValueError("Wrong rounding parent")
        for label, title in (("best", "Grouped"), ("nearest", "Nearest")):
            item = job[label]
            if item is not None:
                d = model.Design.read(item["design"])
                rounded.append(candidate("", title, d, parent["placement"], item))
    seen = {model.Design.read(r["design"]) for r in entries}
    for r in sorted(rounded, key=lambda row: row["ratio"]):
        d = model.Design.read(r["design"])
        if d not in seen:
            seen.add(d)
            r["code"] = f'R{len(entries)-1:02d}'
            entries.append(r)
    return dict(next=entries, rounds=rounds, **{k: v for k, v in selection.items() if k != "next"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "calibration", "selection", "placements", "rounds", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=name in ("selection", "output-dir"))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--input", nargs=3, action="append")
    args = parser.parse_args()
    workers = run.pin(args.index, args.lanes)
    selection = run.read(args.selection)
    count = len(selection["next"])
    if args.placements:
        result = choose(selection, read_jobs(args.placements, count))
    elif args.rounds:
        result = shortlist(selection, read_jobs(args.rounds, count))
    elif args.index < count:
        best = selection["next"][args.index]
        result = f9_beam.beam(f9_search.training(args), best, workers)
        result["source"] = best["design"]
    else:
        result = None
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()
