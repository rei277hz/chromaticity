"""Select and score matched shadows, with a separate unedited image for each design."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from random import Random
from shutil import copyfile

from PIL import Image

from . import b20_short, b21_render, b21_selection, jmh_blind as base, jmh_joint_blind as joint


LABEL = "JMh-Shadows-003"
CONTROLS = ("black", "brightness", "contrast")
GROUPS = tuple((control, direction) for control in CONTROLS for direction in (-1, 1))
QUOTA = 6
SIDES = ("left", "right")
ROLES = tuple(side + size for side in SIDES for size in "012")
ANSWERS = ("A1", "A2", "B1", "B2")


def schedule(decision):
    """Use only the first two passing designs, matching the actual edit, not slider travel."""
    passing = decision["passing"]
    if len(passing) < 2:
        return
    left, right = passing[:2]
    if left == right or any(k == "baseline" or decision["models"][k]["failures"] for k in (left, right)):
        raise ValueError("Repeated or disqualified design in a blind comparison")
    a, b = (decision["models"][k]["looks"] for k in (left, right))
    if set(a) != set(b):
        raise ValueError("Unmatched starting looks")
    for look in sorted(a):
        states = [a[look], b[look]]
        edits = [{(e["control"], e["direction"], e["size"]): e for e in state["edits"]} for state in states]
        if any(len(index) != len(state["edits"]) for index, state in zip(edits, states, strict=True)):
            raise ValueError("Duplicate edit in shadow study")
        for control, direction in GROUPS:
            slots = [(control, direction, size) for size in (1, 2)]
            if not all(slot in index for index in edits for slot in slots):
                continue
            amounts = [[index[slot]["amount"] for slot in slots] for index in edits]
            if any(not 0. < small < large or not math.isfinite(large) for small, large in amounts):
                continue
            if any(abs(x - y) > .05 * max(x, y) for x, y in zip(*amounts, strict=True)):
                continue
            yield dict(look=look, control=control, direction=direction, left=left, right=right,
                       amounts=amounts), [[index[s] for s in slots] for index in edits]


def group(row):
    return row["control"], row["direction"]


def title(group):
    control, sign = group
    return control + " / " + ("increase" if sign == 1 else "decrease")


def choose(candidates, *, label=LABEL):
    """Balance controls and directions, then prioritize distinct scenes and looks."""
    pool = sorted(candidates, key=lambda r: r["id"])
    Random(label + "/coverage").shuffle(pool)
    counts, scenes, repeated, looks = (Counter() for _ in range(4))
    selected, used = [], set()
    while True:
        options = defaultdict(list)
        for row in pool:
            g = group(row)
            if counts[g] < QUOTA and row["stimulus"] not in used:
                options[g].append(row)
        if not options:
            return selected
        g = min(options, key=lambda k: (counts[k], len(options[k])))

        def priority(row):
            src = row["source"]
            signal = min(max(e["frame"] / b20_short.MIN_FRACTION, e["local"] / b21_render.LOCAL_FRACTION)
                         for e in (row["floating"], row["jpeg"]))
            return repeated[g, src], scenes[src], looks[g, row["look"]], -signal

        selected_row = min(options[g], key=priority)
        counts[g] += 1
        repeated[g, selected_row["source"]] += 1
        scenes[selected_row["source"]] += 1
        looks[g, selected_row["look"]] += 1
        used.add(selected_row["stimulus"])
        selected.append(selected_row)


def filename(left, role):
    right = "B" if left == "A" else "A"
    return (left if role.startswith("left") else right) + role[-1]


def inputs(replays, decision_sha256):
    """Keep rejected measurements in the inventory. Only accepted rows have image paths."""
    sources, rows, paths = set(), [], {}
    for folder in replays:
        replay = base.read(folder / "replay.json")
        source = replay["source"]
        if replay["decision_sha256"] != decision_sha256 or source in sources:
            raise ValueError("Changed decision or duplicate reserve frame")
        sources.add(source)
        for row in replay["cases"]:
            if row["source"] != source or group(row) not in GROUPS:
                raise ValueError("Changed reserve frame or instruction")
            files = row.pop("images", None)
            rows.append(row)
            if not row["eligible"]:
                continue
            if set(files or {}) != set(ROLES) or set(row["hashes"]) != set(ROLES):
                raise ValueError("Incomplete matched bracket")
            if any(Path(name).name != name or not name.endswith(".jpg") for name in files.values()):
                raise ValueError("Invalid source image path")
            paths[row["id"]] = {k: folder / v for k, v in files.items()}
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate rendered bracket")
    return sources, rows, paths


def finalize(decision, digest, replays, *, label=LABEL, groups=GROUPS):
    sources, rows, _ = inputs(replays, digest)
    expected = {(r["look"], group(r)): r for r, _ in schedule(decision)}
    if len(sources) != 18 or len(rows) != len(sources) * len(expected):
        raise ValueError("Incomplete reserve screen")
    for row in rows:
        plan = expected[row["look"], group(row)]
        if (any(row[k] != v for k, v in plan.items()) or
                row["eligible"] != (row["floating"]["eligible"] and row["jpeg"]["eligible"])):
            raise ValueError("Unmatched controls or inconsistent screening")
    if len({(r["source"], r["look"], group(r)) for r in rows}) != len(rows):
        raise ValueError("Repeated comparison")
    candidates = []
    for row in rows:
        if row["eligible"]:
            # Different originals can give a distinct adjustment even for identical Large outputs.
            stimulus = sorted([row["hashes"][s + i] for i in "012"] for s in SIDES)
            candidates.append(dict(row, comparison=title(group(row)), stimulus=base.fingerprint(stimulus)))
    chosen = choose(candidates, label=label)
    pairs = []
    for i, (row, left, first) in enumerate(b21_selection.schedule(chosen, label), 1):
        a, b = (row["left"], row["right"]) if left == "A" else (row["right"], row["left"])
        pairs.append(dict(pair=f"{i:03d}", id=row["id"], look=row["look"], source=row["source"],
                          control=row["control"], direction=row["direction"], originals=row["originals"],
                          first=first, left=left, A=a, B=b, comparison=base.question(row),
                          hashes={filename(left, k): v for k, v in row["hashes"].items()}))
    key = dict(label=label, decision_sha256=digest, pairs=pairs, study_id=base.fingerprint([label, digest, pairs]))
    coverage = {title(g): {name: sum(group(r) == g for r in items)
                           for name, items in (("rendered", rows), ("eligible", candidates), ("selected", chosen))}
                for g in groups}
    reason = None
    if len(decision["passing"]) < 2:
        reason = "Fewer than two designs qualified."
    elif not pairs:
        reason = "No matched pairs passed both image checks."
    summary = dict(decision_sha256=digest, review_pairs=len(pairs), shortfall=QUOTA * len(groups) - len(pairs),
                   review_scenes=len({r["source"] for r in pairs}), by_control_direction=coverage,
                   by_originals=Counter(r["originals"] for r in pairs), unavailable=reason)
    return dict(key=key, summary=summary, cases=rows)


def check_key(key, *, label=LABEL):
    pairs = key["pairs"]
    if (key["label"] != label or key["study_id"] != base.fingerprint([label, key["decision_sha256"], pairs])
            or any(p["pair"] != f"{i:03d}" or p["first"] not in ("A", "B") or p["A"] == p["B"]
                   for i, p in enumerate(pairs, 1))):
        raise ValueError("Inconsistent review key")


def package(key, template, replays, output, *, label=LABEL):
    check_key(key, label=label)
    if not key["pairs"]:
        # Deliberately omit index.html so an empty packet can never look like a review.
        (output / "unavailable.txt").write_text("No qualifying comparisons. See the private inventory.\n")
        return
    _, _, paths = inputs(replays, key["decision_sha256"])
    (output / "pairs").mkdir()
    tasks, csv = [], ["pair,A1,A2,B1,B2,choice,notes,study_id"]
    for row in key["pairs"]:
        pair = row["pair"]
        settings = set()
        for role, path in paths[row["id"]].items():
            name = filename(row["left"], role)
            if base.digest(path) != row["hashes"][name]:
                raise ValueError("Published JPEG differs from screened edit")
            with Image.open(path) as image:
                icc = image.info.get("icc_profile")
                if (image.mode != "RGB" or image.format != "JPEG" or not icc or
                        any(k in image.info for k in ("comment", "exif", "xmp"))):
                    raise ValueError("Expected anonymous color-managed sRGB JPEGs")
                settings.add((image.size, icc))
            copyfile(path, output / "pairs" / f"{pair}-{name}.jpg")
        if len(settings) != 1:
            raise ValueError("Mismatched JPEG sizes or color profiles")
        tasks.append({k: row[k] for k in ("pair", "control", "direction", "first")})
        csv.append(f"{pair},,,,,,,{key['study_id']}")
    html = template.read_text().replace("__TASKS__", json.dumps(tasks)).replace("__STUDY__", key["study_id"])
    (output / "index.html").write_text(html.replace("__LABEL__", label).replace("__ROUND__", label.split("-")[-1]))
    (output / "scores.csv").write_text("\n".join(csv) + "\n")


def resolve(key, scores, *, label=LABEL):
    check_key(key, label=label)
    if not key["pairs"]:
        raise ValueError("No qualifying pairs")
    votes = {r["pair"]: r for r in scores["scores"]}
    if (scores["study_id"] != key["study_id"] or len(votes) != len(scores["scores"])
            or votes.keys() != {pair["pair"] for pair in key["pairs"]}):
        raise ValueError("Expected one score per case in this review")
    rows = []
    for pair in key["pairs"]:
        vote = votes[pair["pair"]]
        choice = vote.get("choice")
        if (choice not in ("A", "B", *base.NEUTRAL) or not isinstance(vote.get("notes"), str)
                or any(vote.get(k) not in ("Yes", "No") for k in ANSWERS)):
            raise ValueError("Expected four independent judgments and an overall preference")
        result = pair[choice] if choice in ("A", "B") else choice
        row = dict(pair, choice=choice, result=result, notes=vote["notes"])
        row["answers"] = {k: vote[k] for k in ANSWERS}
        row["direction"] = "increase" if row["direction"] == 1 else "decrease"
        row["effective"] = {size: [row[s] for s in "AB" if vote[s + str(i)] == "Yes"]
                            for i, size in enumerate(joint.SIZES, 1)}
        rows.append(row)
    return rows


def report(rows):
    totals = joint.report(rows)
    by_originals = defaultdict(list)
    for row in rows:
        by_originals[row["originals"]].append(row)
    totals["by_originals"] = {k: joint.report(part) for k, part in by_originals.items()}
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("finalize", "package", "report"))
    p.add_argument("--output-dir", required=True, type=Path)
    for name in ("decision", "template", "scores", "key"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--replay", action="append", type=Path)
    args = p.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "finalize":
        files = finalize(base.read(args.decision), base.digest(args.decision), args.replay)
    elif args.mode == "package":
        package(base.read(args.key), args.template, args.replay, out)
        return
    else:
        rows = resolve(base.read(args.key), base.read(args.scores))
        files = dict(analysis=report(rows), judgments=rows)
    for name, data in files.items():
        (out / (name + ".json")).write_text(json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
