"""Blind shadow-control review with independent effectiveness and preference votes."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from shutil import copyfile

from . import b20_short, b21_render, b21_selection, jmh_blind as base
from .jmh_joint_evidence import inspect, orientation


LABEL = "JMh-Toe-002"
PER_GROUP = 9
GROUPS = ("toe / deeper", "toe / lighter", "brightness / deeper", "brightness / lighter")
TARGET = PER_GROUP * len(GROUPS)
EFFECTS = ("A", "B", "Both", "Neither")
SIZES = ("small", "large")


def direction(row):
    return "lighter" if orientation(row["control"], row["direction"]) > 0 else "deeper"


def group(row):
    return row["control"] + " / " + direction(row)


def choose(rows):
    """Cover scarce strata first. Limit repeat photographs, looks and matchups within each."""
    rows = sorted(rows, key=lambda r: r["id"])
    Random(LABEL + "/coverage").shuffle(rows)
    counts, looks, shots, repeats, comparisons = (Counter() for _ in range(5))
    chosen, used = [], set()
    while len(chosen) < TARGET:
        groups = defaultdict(list)
        for r in rows:
            g = group(r)
            if counts[g] >= PER_GROUP or r.get("stimulus", r["id"]) in used:
                continue
            groups[g].append(r)
        if not groups:
            break
        g = min(groups, key=lambda name: (counts[name], len(groups[name])))

        def priority(r):
            source, look = r["source"], r["look"]
            quality = max(r["frame"] / b20_short.MIN_FRACTION, r["local"] / b21_render.LOCAL_FRACTION)
            diversity = (looks[g, look], shots[source], repeats[source, look], comparisons[g, base.question(r)])
            return (*diversity, -quality)

        row = min(groups[g], key=priority)
        counts[g] += 1
        shots[row["source"]] += 1
        looks[g, row["look"]] += 1
        repeats[row["source"], row["look"]] += 1
        comparisons[g, base.question(row)] += 1
        chosen.append(row)
        used.add(row.get("stimulus", row["id"]))
    return chosen


def screens(rows):
    """Report all attempted cases, including failures. Reasons can overlap."""
    failures = Counter()
    by_design = defaultdict(Counter)
    for r in rows:
        if not r["evident"]:
            failures["indistinguishable"] += 1
        for s in ("left", "right"):
            tally = by_design[group(r) + " / " + r[s]]
            tally["appearances"] += 1
            small, large = (r["effect"][s + i] for i in "12")
            for name, edit in zip(SIZES, (small, large), strict=True):
                if not edit["visible"]:
                    failures[name + "_ineffective"] += 1
                    tally[name + "_ineffective"] += 1
                if edit["opposite"] > edit["intended"]:
                    failures[name + "_reversed"] += 1
                    tally[name + "_reversed"] += 1
            if large["mean"] <= small["mean"]:
                failures["no_progression"] += 1
                tally["no_progression"] += 1
    return dict(attempted=len(rows), evident=sum(r["evident"] for r in rows), eligible=sum(r["eligible"] for r in rows),
                failures=failures, by_design=dict(by_design))


def finalize(scenes, replays, floating):
    verified = scenes["candidates"]
    if len({r["id"] for r in verified}) != len(verified):
        raise ValueError("Duplicate shadow candidate")
    for row in verified:
        base.validate(row)
        group(row)
    # Failed cases retain all measurements. Only passing cases keep the five JPEGs.
    inputs = base.rendered(replays)
    if inputs.keys() != {r["id"] for r in verified if r["eligible"]} or inputs.keys() != floating.keys():
        raise ValueError("Missing or unexpected full-size brackets")
    eligible, before = [], []
    for row in verified:
        if not row["eligible"]:
            continue
        saved, paths = inputs[row["id"]]
        if any(row[k] != saved[k] for k in ("source", "look", "control", "direction", "left", "right")):
            raise ValueError("Unmatched shadow edits on replay")
        hashes, measures = inspect(paths, row)
        if any(row[k] != v or saved[k] != v for k, v in measures.items()):
            raise ValueError("Full-size JPEG evidence disagrees with renderer")
        unrounded = dict(row, **floating[row["id"]])
        base.validate(unrounded)
        before.append(unrounded)
        if not unrounded["eligible"]:
            continue
        stimulus = base.fingerprint(sorted((hashes["left2"], hashes["right2"])))
        eligible.append(dict(row, comparison=group(row) + " / " + base.question(row),
                             stimulus=stimulus, hashes=hashes))
    chosen = choose(eligible)
    pairs = []
    for number, (row, left, first) in enumerate(b21_selection.schedule(chosen, LABEL), 1):
        roles = base.assignment(left)
        pairs.append(dict(pair=f"{number:03d}", id=row["id"], source=row["source"], look=row["look"],
                          control=row["control"], comparison=base.question(row), direction=direction(row), first=first,
                          A=row["left" if left == "A" else "right"], B=row["right" if left == "A" else "left"],
                          left=left, frame=row["frame"], local=row["local"],
                          effect={roles[k]: v for k, v in row["effect"].items()},
                          hashes={roles[k]: v for k, v in row["hashes"].items()}))
    key = dict(label=LABEL, study_id=base.fingerprint([LABEL, pairs]), pairs=pairs)
    coverage = {g: {name: sum(group(r) == g for r in rows) for name, rows in
                    (("replayed", verified), ("jpeg", before), ("eligible", eligible), ("selected", chosen))}
                for g in GROUPS}
    summary = dict(decision_sha256=scenes["decision_sha256"],
                   delivered=screens(verified), before_rounding=screens(before), review_pairs=len(pairs),
                   review_scenes=len({p["source"] for p in pairs}), shortfall=TARGET - len(pairs),
                   by_control_direction=coverage, by_look=Counter(p["look"] for p in pairs))
    return key, summary


def check_key(key):
    pairs = key["pairs"]
    if (not pairs or key["label"] != LABEL or key["study_id"] != base.fingerprint([LABEL, pairs]) or
            any(p["pair"] != f"{i:03d}" for i, p in enumerate(pairs, 1))):
        raise ValueError("Missing or inconsistent review key")


def package(key, template, replays, output):
    check_key(key)
    inputs = base.rendered(replays)
    (output / "pairs").mkdir()
    tasks, csv = [], ["pair,small,large,choice,notes,study_id"]
    for row in key["pairs"]:
        pair = row["pair"]
        paths = inputs[row["id"]][1]
        for role, name in base.assignment(row["left"]).items():
            if base.digest(paths[role]) != row["hashes"][name]:
                raise ValueError("Published JPEG differs from screened edit")
            copyfile(paths[role], output / "pairs" / f"{pair}-{name}.jpg")
        tasks.append({k: row[k] for k in ("pair", "control", "direction", "first")})
        csv.append(f"{pair},,,,,{key['study_id']}")
    html = template.read_text().replace("__TASKS__", json.dumps(tasks)).replace("__STUDY__", key["study_id"])
    (output / "index.html").write_text(html.replace("__LABEL__", LABEL))
    (output / "scores.csv").write_text("\n".join(csv) + "\n")


def resolve(key, scores):
    check_key(key)
    votes = {r["pair"]: r for r in scores["scores"]}
    if (scores["study_id"] != key["study_id"] or len(votes) != len(scores["scores"]) or
            votes.keys() != {p["pair"] for p in key["pairs"]}):
        raise ValueError("Expected one score per case in this review")
    rows = []
    for pair in key["pairs"]:
        vote = votes[pair["pair"]]
        choice = vote.get("choice")
        if (choice not in ("A", "B", *base.NEUTRAL) or not isinstance(vote.get("notes"), str)
                or any(vote.get(s) not in EFFECTS for s in SIZES)):
            raise ValueError(f"Missing or invalid score for pair {pair['pair']}")
        result = pair[choice] if choice in ("A", "B") else choice
        effective = {s: [pair[k] for k in "AB" if vote[s] in (k, "Both")] for s in SIZES}
        rows.append(dict(pair, result=result, effective=effective, notes=vote["notes"], choice=choice,
                         small=vote["small"], large=vote["large"]))
    return rows


def tally(rows):
    totals = base.tally(rows)
    scenes = Counter(r["source"] for r in rows)
    totals["effectiveness"] = {}
    for s in SIZES:
        by_design = {}
        for name in sorted({r[k] for r in rows for k in "AB"}):
            appearances = [r for r in rows if name in (r["A"], r["B"])]
            effective = [r for r in appearances if name in r["effective"][s]]
            by_design[name] = dict(effective=len(effective), appearances=len(appearances),
                                   scene_weighted=sum(1 / scenes[r["source"]] for r in effective))
        totals["effectiveness"][s] = by_design
    return totals


def report(rows):
    def grouped(*fields):
        groups = defaultdict(list)
        for row in rows:
            groups[" / ".join(row[k] for k in fields)].append(row)
        return {name: tally(part) for name, part in groups.items()}

    return dict(by_comparison=grouped("control", "comparison"),
                by_comparison_direction=grouped("control", "comparison", "direction"),
                by_comparison_look=grouped("control", "comparison", "look"),
                choices=Counter(r["choice"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("finalize", "package", "report"))
    parser.add_argument("--output-dir", type=Path, required=True)
    for name in ("scenes", "check", "key", "static", "scores"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--replay", type=Path, action="append", default=[])
    parser.add_argument("--float-check", type=Path, action="append", default=[])
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "finalize":
        scenes = base.read(args.scenes)
        if scenes["decision_sha256"] != base.read(args.check)["sha256"]:
            raise ValueError("Unconfirmed study decision")
        floating = {}
        for path in args.float_check:
            part = base.read(path)
            if part["decision_sha256"] != scenes["decision_sha256"] or floating.keys() & part["evidence"].keys():
                raise ValueError("Mismatched or duplicate floating-point confirmation")
            floating.update(part["evidence"])
        key, summary = finalize(scenes, args.replay, floating)
        files = dict(key=key, summary=summary, floating=floating)
    elif args.mode == "package":
        package(base.read(args.key), args.static, args.replay, output)
        return
    else:
        rows = resolve(base.read(args.key), base.read(args.scores))
        files = dict(analysis=report(rows), judgments=rows)
    for name, value in files.items():
        (output / (name + ".json")).write_text(json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
