"""Choose matched Toe edits, screen delivered photographs and resolve blind preferences."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
from random import Random
from shutil import copyfile

from . import b20_short, b21_render, b21_selection


LABEL = "JMh-Toe-001"
TARGET = 36
# Check up to sixteen per matchup and direction. Small previews overpredict visible detail.
RESERVE = 60
ROLES = ("original", "left1", "left2", "right1", "right2")
VIEWS = ("O", "A1", "A2", "B1", "B2")
NEUTRAL = ("Same", "Tie", "Neither")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def question(row):
    return " vs ".join(sorted((row["left"], row["right"])))


def direction(row):
    return "deeper" if row["direction"] > 0 else "lighter"


def group(row):
    return question(row) + " / " + direction(row)


def validate(row):
    if (row["direction"] not in (-1, 1) or row["left"] == row["right"] or
            not (0 <= row["frame"] <= 1 and 0 <= row["local"] <= 1)):
        raise ValueError("Invalid Toe comparison")
    passes = row["frame"] >= b20_short.MIN_FRACTION or row["local"] >= b21_render.LOCAL_FRACTION
    if row["evident"] != passes:
        raise ValueError("Inconsistent visibility screen")


def choose(candidates, limit, *, preview=False):
    """Balance each comparison and direction, spreading the cases over scenes and looks."""
    rows = sorted(candidates, key=lambda row: row["id"])
    Random(LABEL + "/coverage").shuffle(rows)
    strata, shots, looks, repeats = Counter(), Counter(), Counter(), Counter()
    used, chosen = set(), []
    while len(chosen) < limit:
        groups = defaultdict(list)
        for row in rows:
            if row.get("stimulus", row["id"]) not in used:
                groups[group(row)].append(row)
        if not groups:
            break
        # Scarcer strata take their turn first. Prefer new scenes and avoid
        # repeating a composition with the same grade when alternatives exist.
        g = min(groups, key=lambda name: (strata[name], len(groups[name])))
        def priority(r):
            evidence = max(r["frame"] / b20_short.MIN_FRACTION, r["local"] / b21_render.LOCAL_FRACTION)
            diversity = (shots[r["source"]], repeats[r["source"], r["look"]], looks[r["look"]])
            # Reserve half the render slots for strong evidence. Tiny preview
            # differences often disappear at native resolution. The final
            # review always favors coverage among verified full-size pairs.
            if preview and strata[g] % 2 == 0:
                return (-evidence, *diversity)
            return (*diversity, -evidence)
        row = min(groups[g], key=priority)
        strata[g] += 1
        shots[row["source"]] += 1
        looks[row["look"]] += 1
        repeats[row["source"], row["look"]] += 1
        used.add(row.get("stimulus", row["id"]))
        chosen.append(row)
    return chosen


def select(scenes):
    """Shortlist from the cheap previews. A reserve protects against full-frame screen failures."""
    candidates = scenes["candidates"]
    if len({r["id"] for r in candidates}) != len(candidates):
        raise ValueError("Duplicate Toe candidate")
    for row in candidates:
        validate(row)
    evident = [r for r in candidates if r["evident"]]
    chosen = choose(evident, TARGET + RESERVE, preview=True)
    # When previews are scarce, allow the final JPEG screen to check near misses.
    if len(chosen) < TARGET + RESERVE:
        misses = [r for r in candidates if not r["evident"]]
        chosen += choose(misses, TARGET + RESERVE - len(chosen))
    return dict(candidates=chosen, feasible=len(candidates), preview_evident=len(evident),
                groups=sorted({group(r) for r in candidates}))


def rendered(replays, *, manifest="replay.json", allow_rejected=False):
    result = {}
    for folder in replays:
        for row in read(folder / manifest)["candidates"]:
            name = row["id"]
            rejected = allow_rejected and not row["images"]
            if name in result or (not rejected and set(row["images"]) != set(ROLES)):
                raise ValueError("Duplicate replay or missing bracket")
            paths = {}
            for role, filename in row["images"].items():
                path = Path(filename)
                if path.is_absolute() or ".." in path.parts or path.suffix != ".jpg":
                    raise ValueError("Invalid review image path")
                paths[role] = folder / path
            result[name] = row, paths
    return result


def inspect(paths):
    """Recheck visibility on the actual JPEGs, independent of the thumbnail measurements."""
    from PIL import Image

    labs, hashes = {}, {}
    properties = set()
    for role, path in paths.items():
        hashes[role] = digest(path)
        with Image.open(path) as image:
            profile = image.info.get("icc_profile")
            if (image.format != "JPEG" or image.mode != "RGB" or not profile or
                    any(k in image.info for k in ("comment", "exif", "xmp"))):
                raise ValueError("Expected anonymous, color-managed sRGB JPEGs")
            properties.add((image.size, profile))
            if role in ("left2", "right2"):
                labs[role] = b20_short.oklab(image.reduce(b20_short.BLOCK))
    if len(properties) != 1:
        raise ValueError("The original and all edits must have matching dimensions and profiles")
    return hashes, b21_render.visibility(labs["left2"], labs["right2"])


def assignment(left):
    right = "B" if left == "A" else "A"
    return dict(zip(ROLES, ("O", left + "1", left + "2", right + "1", right + "2"), strict=True))


def finalize(selection, replays):
    inputs = rendered(replays)
    candidates = selection["candidates"]
    if len(inputs) != len(candidates) or inputs.keys() != {r["id"] for r in candidates}:
        raise ValueError("Full-size renders do not match preview selection")
    eligible = []
    for preview in candidates:
        row, paths = inputs[preview["id"]]
        validate(row)
        if any(preview[k] != row[k] for k in ("source", "look", "direction", "left", "right")):
            raise ValueError("Unmatched Toe edits on replay")
        hashes, fractions = inspect(paths)
        if fractions != (row["frame"], row["local"]):
            raise ValueError("Full-size JPEG evidence disagrees with renderer")
        if row["evident"]:
            stimulus = fingerprint(sorted((hashes["left2"], hashes["right2"])))
            eligible.append(dict(row, comparison=group(row), stimulus=stimulus, hashes=hashes))
    chosen = choose(eligible, TARGET)
    pairs = []
    for number, (row, left, first) in enumerate(b21_selection.schedule(chosen, LABEL), 1):
        roles = assignment(left)
        pairs.append(dict(pair=f"{number:03d}", id=row["id"], source=row["source"], look=row["look"],
                          comparison=question(row), direction=direction(row), first=first,
                          A=row["left" if left == "A" else "right"], B=row["right" if left == "A" else "left"],
                          left=left, frame=row["frame"], local=row["local"],
                          hashes={roles[k]: v for k, v in row["hashes"].items()}))
    key = dict(label=LABEL, study_id=fingerprint([LABEL, pairs]), pairs=pairs)
    coverage = {g: {name: sum(group(r) == g for r in rows) for name, rows in
                    (("replayed", candidates), ("evident", eligible), ("selected", chosen))}
                for g in selection["groups"]}
    summary = dict(feasible=selection["feasible"], preview_evident=selection["preview_evident"],
                   replayed=len(candidates), evident=len(eligible), review_pairs=len(pairs),
                   review_scenes=len({p["source"] for p in pairs}), shortfall=TARGET - len(pairs),
                   by_comparison_direction=coverage, by_look=Counter(p["look"] for p in pairs))
    return key, summary


def check_key(key, label=LABEL):
    pairs = key["pairs"]
    if (not pairs or key["label"] != label or key["study_id"] != fingerprint([label, pairs]) or
            any(p["pair"] != f"{i:03d}" for i, p in enumerate(pairs, 1))):
        raise ValueError("Missing or inconsistent review key")


def package(key, template, replays, output, *, label=LABEL, load=rendered):
    """Only anonymous image files and directions are exposed in the public directory."""
    check_key(key, label)
    inputs = load(replays)
    (output / "pairs").mkdir()
    tasks, csv = [], ["pair,choice,notes,study_id"]
    for row in key["pairs"]:
        pair = row["pair"]
        paths = inputs[row["id"]][1]
        for role, name in assignment(row["left"]).items():
            if digest(paths[role]) != row["hashes"][name]:
                raise ValueError("Published JPEG differs from screened edit")
            copyfile(paths[role], output / "pairs" / f"{pair}-{name}.jpg")
        if "instruction" in row:
            tasks.append(dict(pair=pair, instruction=row["instruction"], first=row["first"]))
        else:
            tasks.append(dict(pair=pair, direction=row["direction"], first=row["first"]))
        csv.append(f"{pair},,,{key['study_id']}")
    html = template.read_text().replace("__TASKS__", json.dumps(tasks)).replace("__STUDY__", key["study_id"])
    (output / "index.html").write_text(html.replace("__LABEL__", label))
    (output / "scores.csv").write_text("\n".join(csv) + "\n")


def resolve(key, scores, label=LABEL):
    check_key(key, label)
    votes = {r["pair"]: r for r in scores["scores"]}
    if (scores["study_id"] != key["study_id"] or len(votes) != len(scores["scores"]) or
            votes.keys() != {p["pair"] for p in key["pairs"]}):
        raise ValueError("Expected one score per case in this review")
    rows = []
    for pair in key["pairs"]:
        vote = votes[pair["pair"]]
        choice = vote.get("choice")
        if choice not in ("A", "B", *NEUTRAL) or not isinstance(vote.get("notes"), str):
            raise ValueError(f"Missing or invalid score for pair {pair['pair']}")
        result = pair[choice] if choice in ("A", "B") else choice
        rows.append(dict(pair, result=result, notes=vote["notes"], choice=choice))
    return rows


def tally(rows):
    scenes = Counter(r["source"] for r in rows)
    outcomes = sorted({r[side] for r in rows for side in "AB"}) + list(NEUTRAL)
    raw = Counter(r["result"] for r in rows)
    weighted = Counter()
    for row in rows:
        weighted[row["result"]] += 1 / scenes[row["source"]]
    return dict(pairs=len(rows), scenes=len(scenes), votes={k: raw[k] for k in outcomes},
                scene_weighted={k: weighted[k] for k in outcomes})


def report(rows):
    """Keep distinct questions separate and give each source a total weight of one per table."""
    def grouped(*fields):
        groups = defaultdict(list)
        for row in rows:
            groups[" / ".join(row[k] for k in fields)].append(row)
        return {name: tally(part) for name, part in groups.items()}

    return dict(by_comparison=grouped("comparison"), by_comparison_direction=grouped("comparison", "direction"),
                by_comparison_look=grouped("comparison", "look"), choices=Counter(r["choice"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("select", "finalize", "package", "report"))
    parser.add_argument("--output-dir", type=Path, required=True)
    for name in ("scenes", "selection", "key", "static", "scores"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--replay", type=Path, action="append", default=[])
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "select":
        files = dict(selection=select(read(args.scenes)))
    elif args.mode == "finalize":
        key, summary = finalize(read(args.selection), args.replay)
        files = dict(key=key, summary=summary)
    elif args.mode == "package":
        package(read(args.key), args.static, args.replay, output)
        return
    else:
        rows = resolve(read(args.key), read(args.scores))
        files = dict(analysis=report(rows), judgments=rows)
    for name, value in files.items():
        (output / (name + ".json")).write_text(json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
