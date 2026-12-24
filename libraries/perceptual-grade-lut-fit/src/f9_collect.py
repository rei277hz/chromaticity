"""Freeze the full-budget portfolio on 256 holdout and collect per-model scores."""
import argparse
from pathlib import Path

from . import alt_order_run as run, f9_round, f9_selection


def collect(selection, folder, phase):
    choices = selection["next"]
    targets, costs = {}, {}
    rows = f9_round.read_jobs(folder, len(choices))
    hashes = {(r["chart"], r["validation"]) for r in rows}
    if len(hashes) != 1:
        raise ValueError("Expected matched F9 charts")
    chart, validation = hashes.pop()
    if (phase == "final") != (validation is not None) or chart == validation:
        raise ValueError("Incorrect F9 validation split")
    for entry, row in zip(choices, rows, strict=True):
        code = entry["code"]
        if row["entry"] != entry or row["phase"] != phase or code in costs:
            raise ValueError("Mismatched F9 scores")
        costs[code] = row["costs"]
        for name, grade in row["targets"].items():
            meta = {k: v for k, v in grade.items() if k != "orders"}
            result = targets.setdefault(name, dict(meta, orders={}))
            if grade["orders"].keys() != {code} or any(result[k] != v for k, v in meta.items()):
                raise ValueError("F9 grade metadata differs across candidates")
            result["orders"][code] = grade["orders"][code]
    if (sorted(r["mode"] for r in targets.values()) != ["aces"] * 7 + ["xyz"] * 2
            or any(r["orders"].keys() != costs.keys() for r in targets.values())):
        raise ValueError("Incomplete F9 grade scores")
    return targets, costs, chart, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("selection", "scores", "output-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    selection = run.read(args.selection)
    targets, costs, chart, _ = collect(selection, args.scores, "short")
    chosen, ranking = f9_selection.finalists(selection["next"], targets, costs)
    run.save(args.output_dir, dict(next=chosen, ranking=ranking, chart=chart))
    run.save(args.output_dir, dict(targets=targets, costs=costs, chart=chart), "scores.json")


if __name__ == "__main__":
    main()
