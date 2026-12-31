"""Package two blind alternatives and the visible PG 0.1 target at each strength."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from shutil import copyfile

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

from . import b21_selection, jmh_blind as blind, jmh_control_scenes, jmh_density_scenes as scenes


LABEL = "JMh-Density-001"
TARGET = 36
ROLES = (*blind.ROLES, "reference1", "reference2")


def assignment(side):
    return blind.assignment(side) | {"reference1": "R1", "reference2": "R2"}


def replays(folders):
    result = {}
    for folder in folders:
        for row in blind.read(folder / "result.json")["candidates"]:
            if row["id"] in result:
                raise ValueError("Duplicate full-size replay")
            paths = {}
            for role, name in row.get("images", {}).items():
                if Path(name).name != name or Path(name).suffix != ".jpg":
                    raise ValueError("Expected a local JPEG")
                paths[role] = folder / name
            if set(paths) != (set(ROLES) if row["evident"] and row["target_visible"] else set()):
                raise ValueError("Missing or extraneous full-size edits")
            result[row["id"]] = row, paths
    return result


def instruction(row):
    values = row["amounts"]
    midpoint = "midpoint" in row["key"]
    name = row["key"].split("density_")[1].replace("_", "–").title()
    units = " stops" if midpoint else "%"
    control = " midpoint" if midpoint else ""
    return f"{name}{control} · {values[0]:+g} / {values[1]:+g}{units}"


def finalize(selection, folders):
    full = replays(folders)
    if set(full) != {r["id"] for r in selection["candidates"]}:
        raise ValueError("Unexpected native replays")
    eligible = {}
    for preview in selection["candidates"]:
        row, paths = full[preview["id"]]
        if any(preview[k] != row[k] for k in ("source", "left", "right", "look", "key", "direction", "amounts")):
            raise ValueError("Native replay does not match preview")
        if not paths:
            continue
        hashes, fractions = blind.inspect(paths)
        if fractions != (row["frame"], row["local"]) or not jmh_control_scenes._evidence(*fractions)["evident"]:
            raise ValueError("Invalid native JPEG screen")
        stimulus = blind.fingerprint(sorted((hashes["left2"], hashes["right2"])))
        eligible.setdefault(stimulus, dict(row, hashes=hashes, stimulus=stimulus,
                                           comparison=blind.question(row)))
    chosen = scenes.choose(list(eligible.values()), TARGET)
    pairs = []
    for number, (row, side, _) in enumerate(b21_selection.schedule(chosen, LABEL), 1):
        roles = assignment(side)
        details = {k: row[k] for k in ("id", "source", "key", "amounts", "direction", "look",
                                       "comparison", "frame", "local")}
        pairs.append(dict(details, pair=f"{number:03d}", left=side, first="R", instruction=instruction(row),
                          A=row["left" if side == "A" else "right"], B=row["right" if side == "A" else "left"],
                          hashes={roles[k]: h for k, h in row["hashes"].items()}))
    key = dict(label=LABEL, pairs=pairs, study_id=blind.fingerprint([LABEL, pairs]))
    summary = dict(feasible=selection["feasible"], preview_evident=selection["preview_evident"],
                   replayed=len(full), eligible=len(eligible), pairs=len(pairs),
                   scenes=len({p["source"] for p in pairs}),
                   positive_red=sum(p["key"] == scenes.RED and p["direction"] == "increase" for p in pairs),
                   by_field={k: Counter(p[k] for p in pairs) for k in ("comparison", "look", "direction", "key")})
    return key, summary


def package(key, template, folders, output):
    blind.check_key(key, LABEL)
    inputs = replays(folders)
    (output / "pairs").mkdir()
    csv = ["pair,choice,notes,study_id"]
    tasks = []
    for row in key["pairs"]:
        pair = row["pair"]
        paths = inputs[row["id"]][1]
        for role, name in assignment(row["left"]).items():
            if blind.digest(paths[role]) != row["hashes"][name]:
                raise ValueError("Published JPEG differs from the screened edit")
            copyfile(paths[role], output / "pairs" / f"{pair}-{name}.jpg")
        tasks.append({k: row[k] for k in ("pair", "instruction", "first")})
        csv.append(f"{pair},,,{key['study_id']}")
    html = template.read_text().replace("__TASKS__", json.dumps(tasks, ensure_ascii=False))
    (output / "index.html").write_text(html.replace("__STUDY__", key["study_id"]).replace("__LABEL__", LABEL))
    (output / "scores.csv").write_text("\n".join(csv) + "\n")


def analyze(key, scores):
    rows = blind.resolve(key, scores, LABEL)
    report = blind.report(rows)
    report["by_control"] = {}
    for row in rows:
        group = " / ".join(row[k] for k in ("comparison", "key", "direction"))
        report["by_control"].setdefault(group, []).append(row)
    report["by_control"] = {k: blind.tally(v) for k, v in report["by_control"].items()}
    return report, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("finalize", "package", "analyze"))
    for arg in ("output-dir", "key", "scores", "static", "selection"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--replay", action="append", type=Path)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.action == "package":
        package(blind.read(args.key), args.static, args.replay, output)
        return
    if args.action == "finalize":
        data = finalize(blind.read(args.selection), args.replay)
        names = ("key", "summary")
    else:
        data = analyze(blind.read(args.key), blind.read(args.scores))
        names = ("analysis", "judgments")
    for name, value in zip(names, data, strict=True):
        (output / (name + ".json")).write_text(json.dumps(value, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
