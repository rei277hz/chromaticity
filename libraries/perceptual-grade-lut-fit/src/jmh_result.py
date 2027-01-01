"""Merge independent per-layout replays without reopening the holdout decision."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

from . import alt_order_run as run, jmh_frozen, jmh_replay, jmh_report, ok_pair


def merge_replays(records, reference="pg"):
    keys = list(records)
    parts = {k: item["replay"] for k, item in records.items()}
    precisions = ("inverse", "inverse64")
    grades = {}
    for grade, origin in records[reference]["inputs"].items():
        rows = {k: r["grades"][grade] for k, r in parts.items()}
        mode = origin["training"]["mode"]
        if any(row["mode"] != mode for row in rows.values()):
            raise ValueError(f"Unmatched replay mode for {grade}")
        joined = dict(mode=mode)
        for precision in precisions:
            joined[precision] = {k: rows[k][precision][k] for k in keys}
        for split in ok_pair.SPLITS:
            def combine(group):
                weight = group[reference]["weight"]
                if any(v["weight"] != weight for v in group.values()):
                    raise ValueError(f"Mismatched photographic weights for {grade}")
                return dict({k: group[k][k] for k in keys}, weight=weight)

            breakdown = rows[reference][split]
            joined[split] = {field: combine({k: row[split][field] for k, row in rows.items()})
                             for field in breakdown if field != "regions"}
            joined[split]["regions"] = {
                region: combine({k: row[split]["regions"][region] for k, row in rows.items()})
                for region in breakdown["regions"]}
        grades[grade] = joined
    totals = {split: ok_pair.aggregate(list(grades.values()), split, keys) for split in ok_pair.SPLITS}
    return dict(grades=grades, totals=totals, **{
        precision: {k: parts[k][precision][k] for k in keys} for precision in precisions})


def finalize(args):
    state, digest = jmh_replay.frozen(args.decision)
    rows = list(map(run.read, args.replay))
    if len({r["id"] for r in rows}) != len(rows) or any(row["decision"] != digest for row in rows):
        raise ValueError("Mismatched or duplicate JMh replays")
    records = {r["id"]: r for r in rows if not r.get("unused")}
    if list(records) != [m["id"] for m in state["models"]]:
        raise ValueError("Expected replay of every frozen fit in order")
    inputs = records["pg"]["inputs"]
    for frozen in state["models"]:
        key = frozen["id"]
        row = records[key]
        model = row["model"]
        if (row["inputs"] != inputs or model["layout"] != frozen["layout"] or model["id"] != key
                or any(old["controls"] != new["controls"] or old["grade"] != new["grade"]
                       or old["losses"]["holdout"] != new["losses"]["holdout"]
                       for old, new in zip(frozen["fits"], model["fits"], strict=True))):
            raise ValueError(f"Changed frozen inputs or control settings for {key}")
    chosen = state["selected"]
    sensitivity = records[chosen]["sensitivity"] if chosen else []
    report = dict(state, inputs=inputs, decision_sha256=digest, sensitivity=sensitivity,
                  models=[r["model"] for r in records.values()], audit=run.read(args.audit),
                  replay=merge_replays(records))
    spec = jmh_frozen.record(records[chosen]["model"], inputs) if chosen else None
    run.save(args.output_dir, spec, "selected.json")
    run.save(args.output_dir, report, "report.json")
    jmh_report.write(args.output_dir, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output-dir", "decision", "audit"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--replay", type=Path, action="append", required=True)
    finalize(parser.parse_args())


if __name__ == "__main__":
    main()
