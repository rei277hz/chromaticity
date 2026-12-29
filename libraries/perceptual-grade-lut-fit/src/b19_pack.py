"""Assemble a deterministic, offline blind review from six independently rendered crops."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from shutil import copyfile

SEED = 190318


def assignments(sources, views):
    """Shuffle scenes in blocks. Separate repeats of each shaped image by 19+ pairs."""
    order = Random(SEED)
    side = Random(SEED + 1)
    schedule = {}
    for source in sorted(sources):
        choices = list(sorted(views))
        order.shuffle(choices)
        first = [(v, order.choice(("fixed", "matched"))) for v in choices]
        schedule[source] = first + [(v, "fixed" if c == "matched" else "matched") for v, c in first]
    previous = None
    for block in range(8):
        scenes = sorted(sources)
        order.shuffle(scenes)
        if scenes[0] == previous:
            scenes.append(scenes.pop(0))
        for source in scenes:
            view, comparison = schedule[source][block]
            roles = ["shape", comparison]
            side.shuffle(roles)
            yield source, view, comparison, roles
        previous = scenes[-1]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def package(output, static, renders, grade, opendrt):
    (output / "pairs").mkdir(parents=True)
    (output / "reveal").mkdir()
    recipes, folders = {}, {}
    pipeline = None
    for folder in renders:
        recipe = json.loads((folder / "recipe.json").read_text())
        current = recipe.pop("pipeline")
        if pipeline is not None and current != pipeline:
            raise ValueError("Mixed render configurations")
        pipeline = current
        recipes[recipe["source"]] = recipe
        folders[recipe["source"]] = folder
    if len(recipes) != 6 or len(pipeline["views"]) != 4:
        raise ValueError("Expected six distinct sources and four viewing paths")
    pipeline.update(grade_sha256=digest(grade), opendrt_sha256=digest(opendrt))
    pairs, hashes = [], {}
    for i, (source, name, comparison, roles) in enumerate(assignments(recipes, pipeline["views"]), 1):
        number = f"{i:03d}"
        gamut, _, _, view = pipeline["views"][name]
        record = dict(pair=number, source=source, view=view, gamut=gamut, comparison=comparison)
        for label, role in zip("AB", roles, strict=True):
            src = folders[source] / f"{name}-{role}.jpg"
            filename = f"{number}-{label}.jpg"
            copyfile(src, output / "pairs" / filename)
            hashes[filename] = digest(src)
            record[label] = recipes[source]["settings"][role]
        pairs.append(record)
    manifest = dict(seed=SEED, side_seed=SEED+1, pipeline=pipeline, sources=recipes, jpeg_sha256=hashes)
    study_id = sha256(json.dumps([manifest, pairs], sort_keys=True).encode()).hexdigest()
    write_json(output / "reveal/manifest.json", dict(study_id=study_id, **manifest))
    write_json(output / "reveal/key.json", dict(study_id=study_id, pairs=pairs))
    html = (static / "index.html").read_text(encoding="utf-8")
    if html.count("__B19_STUDY_ID__") != 1:
        raise ValueError("Viewer needs one study identifier")
    (output / "index.html").write_text(html.replace("__B19_STUDY_ID__", study_id), encoding="utf-8")
    copyfile(static / "README.md", output / "README.md")
    (output / "scores.csv").write_text("pair,choice,notes\n" + "".join(p["pair"] + ",,\n" for p in pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, required=True, action="append")
    for name in ("static", "output-dir", "grade", "opendrt"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    package(args.output_dir, args.static, args.render, args.grade, args.opendrt)


if __name__ == "__main__":
    main()
