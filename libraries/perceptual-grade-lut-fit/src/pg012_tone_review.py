"""Publish anonymous Tone brackets and decode the completed preferences privately."""
import argparse
from collections import Counter, defaultdict
from functools import partial
import json
import os
from pathlib import Path
from random import Random

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

from . import b21_selection, jmh_blind as blind, jmh_control_scenes as screen, pg012_tone_scenes as scenes


LABEL = "PG-Tone-001"
HK_LABEL = "PG-Tone-002"
TRIAL = ("source", "id", "key", "amounts", "direction", "instruction", "look", "donor")
rendered = partial(blind.rendered, manifest="result.json", allow_rejected=True)


def check_baseline(previous, row, hashes):
    """Only the compensated rendition may change in the second test."""
    if any(previous[k] != row[k] for k in TRIAL) or (row["left"], row["right"]) != ("jmh", scenes.tone.HK_VARIANT):
        raise ValueError("Changed Tone trial")
    names = blind.assignment(previous["left"])
    if previous[previous["left"]] != "jmh" or any(
        hashes[k] != previous["hashes"][names[k]] for k in ("original", "left1", "left2")
    ):
        raise ValueError("Changed original or native JMh image")


def finalize(selection, audit, folders, *, hk=False):
    label = HK_LABEL if hk else LABEL
    if hk:
        blind.check_key(selection, LABEL)
    candidates = selection["pairs" if hk else "candidates"]
    full = rendered(folders)
    if len(audit["curves"]) != scenes.TARGET or not audit["maximum"] < 1.e-10:
        raise ValueError("Neutral Tone audit failed")
    if len(candidates) != len(full) or {row["id"] for row in candidates} != full.keys():
        raise ValueError("Missing or unexpected Tone replays")
    eligible = []
    for preview in candidates:
        row, paths = full[preview["id"]]
        if not hk and any(row[k] != v for k, v in preview.items() if k not in {"frame", "local", "evident"}):
            raise ValueError("Native edit differs from preview")
        if not paths:
            if hk:
                raise ValueError("Missing paired follow-up")
            continue
        hashes, fractions = blind.inspect(paths)
        if hk:
            check_baseline(preview, row, hashes)
        evident = screen._evidence(*fractions)["evident"]
        if fractions != (row["frame"], row["local"]) or evident != row["evident"] or (not hk and not evident):
            raise ValueError("Full-size evidence differs from the review images")
        stimulus = blind.fingerprint(sorted((hashes["left2"], hashes["right2"])))
        eligible.append(dict(row, comparison=row["instruction"], stimulus=stimulus, hashes=hashes))

    chosen = eligible if hk else scenes.choose(eligible, scenes.TARGET)
    conditions = {(r["instruction"], r["look"], r["donor"]) for r in chosen}
    if len(chosen) != scenes.TARGET or len(conditions) != scenes.TARGET:
        raise ValueError("Need one native pair for every Tone condition")
    # In each four-case edit, show each model first once as A and once as B.
    order = list(b21_selection.schedule(chosen, label))
    counts = Counter((row["instruction"], side) for row, side, _ in order)
    starts = b21_selection._labels(counts, Random(label + "/counterbalance"))
    pairs = []
    for number, (row, side, _) in enumerate(order, 1):
        first = starts[row["instruction"], side].pop()
        names = blind.assignment(side)
        fields = {k: row[k] for k in (*TRIAL, "frame", "local")}
        pairs.append(dict(fields, pair=f"{number:03d}", left=side, first=first, comparison=blind.question(row),
                          A=row["left" if side == "A" else "right"], B=row["right" if side == "A" else "left"],
                          hashes={names[role]: value for role, value in row["hashes"].items()}))
    key = dict(label=label, pairs=pairs, study_id=blind.fingerprint([label, pairs]))
    blind.check_key(key, label)
    summary = dict(replayed=len(full), eligible=len(eligible), selected=len(pairs),
                   scenes=len({p["source"] for p in pairs}), neutral_error=audit["maximum"],
                   by_field={k: Counter(p[k] for p in pairs) for k in ("key", "look", "donor", "instruction")})
    if hk:
        summary.update(previous=selection["study_id"], evident=sum(r["evident"] for r in chosen))
    else:
        summary.update(feasible=selection["feasible"], preview_evident=selection["preview_evident"])
    return key, summary


def analyze(key, scores, label=LABEL):
    rows = blind.resolve(key, scores, label)
    report = blind.report(rows)
    report["overall"] = blind.tally(rows)
    for name in ("instruction", "key", "donor", "first"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[name]].append(row)
        report["by_" + name] = {k: blind.tally(group) for k, group in groups.items()}
    report["first_view"] = Counter("first" if r["first"] == r["choice"] else "second"
                                   for r in rows if r["choice"] in ("A", "B"))
    return report, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("finalize", "package", "analyze"))
    for arg in ("output-dir", "selection", "audit", "key", "scores", "static"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--replay", action="append", type=Path)
    parser.add_argument("--hk", action="store_true")
    args = parser.parse_args()
    label = HK_LABEL if args.hk else LABEL
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.action == "package":
        blind.package(blind.read(args.key), args.static, args.replay, output, label=label, load=rendered)
        return
    if args.action == "finalize":
        data = finalize(blind.read(args.selection), blind.read(args.audit), args.replay, hk=args.hk)
        names = ("key", "summary")
    else:
        data = analyze(blind.read(args.key), blind.read(args.scores), label)
        names = ("analysis", "judgments")
    for name, value in zip(names, data, strict=True):
        (output / (name + ".json")).write_text(json.dumps(value, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
