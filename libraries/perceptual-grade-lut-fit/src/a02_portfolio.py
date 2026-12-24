"""Shortlist supported grids per family and freeze the complete A02 portfolio."""
import argparse
from pathlib import Path

from . import a02_model as study, alt_order_run as run, f9_collect, f9_model as model
from . import f9_round, f9_selection as selection, warp_report


def fixed_designs():
    """Independent of grid search, so these five fits can run while rounding."""
    return (model.BASELINE, study.R01, study.A02, study.with_limit(study.A02, 2), study.with_limit(study.A02, 3))


def _benchmark():
    return dict(f9_round.candidate(selection.REFERENCE, "Reference", model.BASELINE), kind="benchmark")


def _candidate(job, key, code, role, kind):
    trial = job[key]
    design = model.Design.read(trial["design"])
    entry = dict(f9_round.candidate(code, role, design, job["placement"], trial), kind=kind)
    if selection.supported(entry, design):
        raise ValueError(f"Unsupported rounded grid for {code}")
    return design, entry


def shortlist(jobs):
    if [j["name"] for j in jobs] != [*study.FAMILIES, "A02", "R01"]:
        raise ValueError("Incomplete A02 rounding jobs")
    short, fixed, rejected, placements = [_benchmark()], [], [], []
    for job in jobs:
        name = job["name"]
        rejected.extend(job["rejected"])
        placements.extend(job["placements"])
        if name in ("A02", "R01"):
            kind = "incumbent" if name == "A02" else "benchmark"
            fixed.append(_candidate(job, "nearest", name, "Nearest", kind)[1])
            continue
        seen = set()
        for key, role in (("best", "Grouped"), ("nearest", "Nearest")):
            if not job[key]:
                continue
            code = name if key == "best" else name + "-nearest"
            d, item = _candidate(job, key, code, role, "variant")
            if d not in seen:
                seen.add(d)
                short.append(dict(item, family=name))
        if not seen:
            rejected.append(dict(name=name, reason="No supported rounded placement", boundaries=[]))
    return dict(next=short, fixed=fixed, rejected=rejected, placements=placements, rounds=jobs)


def finalists(search, targets, costs, chart):
    ranking = []
    for item in search["next"]:
        code = item["code"]
        parts = warp_report._scores(targets, code, selection.REFERENCE, "holdout")
        ranking.append(dict(code=code, change=parts["joint_change_pct"], worst=parts["worst_diagonal_grade_pct"],
                            savings=min(v["savings_pct"] for v in selection.work(costs, code).values())))
    ranking.sort(key=lambda r: (r["change"], r["worst"], r["code"]))
    entries = {_design(item): item for item in [search["next"][0], *search["fixed"]]}
    aliases = {}
    by_code = {item["code"]: item for item in search["next"]}
    for row in ranking:
        item = by_code[row["code"]]
        if item["kind"] == "variant" and item["family"] not in aliases:
            name = item["family"]
            choice = entries.setdefault(_design(item), dict(item, code=name))
            aliases[name] = choice["code"]
    # Refit the same grid with every narrower box, retaining a primary role
    # if a separately optimized family already reached that exact design.
    for design, item in list(entries.items()):
        for limit in range(2, study.tangent_limit(design)):
            narrow = study.with_limit(design, limit)
            if narrow not in entries:
                parent = item["code"]
                control = f9_round.candidate(f"{parent}-at-{limit}", "Ablation", narrow, item["placement"])
                entries[narrow] = dict(control, kind="control", grid_parent=parent)
    ordered = [entries.pop(d) for d in fixed_designs()]
    return dict(next=ordered + list(entries.values()), chart=chart, short=ranking, aliases=aliases,
                **{k: search[k] for k in ("placements", "rejected", "rounds")})


def _design(entry):
    return model.Design.read(entry["design"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds:
        result = shortlist(f9_round.read_jobs(args.rounds, len(study.FAMILIES) + 2))
    elif args.selection:
        search = run.read(args.selection)
        targets, costs, chart, _ = f9_collect.collect(search, args.scores, "short")
        result = finalists(search, targets, costs, chart)
    else:
        result = dict(next=[dict(design=d.fields()) for d in fixed_designs()])
    run.save(args.output_dir, result)


if __name__ == "__main__":
    main()

