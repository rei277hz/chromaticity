"""Choose distinct photograph edits before blinding or collecting votes."""
import argparse
import json
from pathlib import Path
from random import Random

from . import b22_weights, pg013_toning, pg_hk_edits


STUDIES = {study.LABEL: study for study in (pg_hk_edits, pg013_toning)}


def merge(paths):
    rows = {}
    for path in paths:
        data = json.loads(path.read_text())
        if rows.keys() & data.keys():
            raise ValueError("Duplicate photograph")
        rows.update(data)
    return rows


def strength(evidence):
    # Keep a continuous score even if all alternatives fall below the
    # visibility threshold. Include concentrated and whole-frame effects.
    return sum(int(d["evident"]) + d["frame"] + .1*d["local"] + d["rms"] + d["p995"]
               for d in evidence["differences"].values())


def select(rows, design):
    from scipy.optimize import linear_sum_assignment

    edits = list(design.edits())
    if any(len(values) != len(edits) for values in rows.values()):
        raise ValueError("Incomplete preview grid")
    selected = {}
    rng = Random(design.LABEL + "/sampling")
    # Assign the typical half first, with random priorities among visible
    # baseline edits. Nothing in that assignment depends on the alternatives.
    for cohort in design.COHORTS:
        slots = [e["slot"] for e in edits if e["cohort"] == cohort]
        for rank in range(2):
            if rank and cohort == "typical" and design is pg013_toning:
                # Reserve extra photographs only for borderline edits. The two
                # OpenDRT shadow groups draw on a small common pool of scenes.
                slots = [r["slot"] for name, r in selected.items()
                         if rows[name][r["slot"]]["baseline"]["frame"] < .01]
                if not slots:
                    continue
            available = sorted(rows.keys() - selected.keys())

            def score(slot, name):
                item = rows[name][slot]
                if not item["baseline"]["evident"]:
                    return -1000.
                if cohort == "typical":
                    return rng.random()
                return strength(item)

            scores = [[score(slot, name) for name in available] for slot in slots]
            indices, photos = linear_sum_assignment(scores, maximize=True)
            for i, j in zip(indices, photos, strict=True):
                if scores[i][j] < 0:
                    if not rank:
                        raise ValueError(f"No distinct visible photograph for slot {slots[i]}")
                    continue
                selected[available[j]] = dict(slot=slots[i], rank=rank)
    return dict(selected=selected, previews=len(rows)*len(edits),
                available=[sum(r[i]["baseline"]["evident"] for r in rows.values()) for i in range(len(edits))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--shard", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = merge(args.shard)
    pins = b22_weights.corpus()["frames"]
    if rows.keys() != pins.keys() or len({p["sha256"] for p in pins.values()}) != 100:
        raise ValueError("Expected the pinned 100-scene corpus")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = select(rows, STUDIES[args.study])
    (args.output_dir / "result.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
