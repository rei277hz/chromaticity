"""Assemble the full-frame B20 review and keep the answer key separate."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import re
from shutil import copyfile


SEED, SIDE_SEED, FIRST_SEED = 200718, 200719, 200720
VARIANTS = tuple(f"{family}-{sign}" for family, sign in product(("power", "pivot", "tail"), ("minus", "plus")))


def assignments(sources, views):
    """Return source, view, comparison, A/B render keys and initial display."""
    scenes = sorted(sources)
    names = sorted(views)
    if len(set(scenes)) != 8 or len(set(names)) != 4:
        raise ValueError("B20 requires eight scenes and four views")
    order, side, first = Random(SEED), Random(SIDE_SEED), Random(FIRST_SEED)

    # Each scene sees all four views once per block. Keep each scene/view
    # in its own round of eight so even repeated B16s are 25+ cases apart.
    rounds = {s: order.sample(names, 4) for s in scenes}
    slots = [(s, view) for s in scenes for view in names]
    order.shuffle(slots)
    # Rotate through six settings in groups of six slots with different
    # permutations. Even with 32 slots each setting occurs 5 or 6 times.
    cycles = {}
    for i in range(0, len(slots), len(VARIANTS)):
        variants = order.sample(VARIANTS, len(VARIANTS))
        for offset, slot in enumerate(slots[i:i + len(VARIANTS)]):
            cycles[slot] = variants[offset:] + variants[:offset]

    # Half the slots use fixed B16 in a given block. Swap halves in
    # adjacent blocks so a scene/view never has a long run of fixed B16.
    cohorts = [set(order.sample(slots, 16)) for _ in range(3)]
    previous = None
    for block in range(12):
        # Repeat each shaped rendition six blocks later (185+ positions
        # apart), this time against the opposite B16 reference.
        fixed = cohorts[(block % 6) // 2]
        if (block % 2 == 1) != (block >= 6):
            fixed = set(slots) - fixed
        # Separate random streams for the side and initial display. Neither
        # side is more likely to be shown first for the shaped rendition.
        sides = list("AB" * 16)
        side.shuffle(sides)
        starts = {label: list("AB" * 8) for label in "AB"}
        for choices in starts.values():
            first.shuffle(choices)
        for index in range(4):
            order.shuffle(scenes)
            if scenes[0] == previous:
                scenes.append(scenes.pop(0))
            for source in scenes:
                view = rounds[source][index]
                variant = cycles[source, view][block % len(VARIANTS)]
                reference = "fixed" if (source, view) in fixed else variant + "-matched"
                label = sides.pop()
                roles = (variant, reference) if label == "A" else (reference, variant)
                comparison = "fixed" if reference == "fixed" else "matched"
                yield source, view, comparison, roles, starts[label].pop()
            previous = scenes[-1]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def package(output, static, renders, grade, opendrt):
    recipes, folders = {}, {}
    pipeline = None
    for folder in renders:
        recipe = json.loads((folder / "recipe.json").read_text())
        current = recipe.pop("pipeline")
        if pipeline is not None and current != pipeline:
            raise ValueError("Mixed B20 render configurations")
        pipeline = current
        source = recipe["source"]
        if source in recipes:
            raise ValueError(f"Duplicate B20 scene {source}")
        recipes[source] = recipe
        folders[source] = folder
    if len(recipes) != 8 or set(pipeline["views"]) != {"Khronos", "AgX", "ACES", "OpenDRT"}:
        raise ValueError("Expected eight distinct sources and all four B20 viewing paths")
    pipeline.update(grade_sha256=digest(grade), opendrt_sha256=digest(opendrt))
    (output / "pairs").mkdir(parents=True)
    pairs, hashes = [], {}
    schedule = assignments(recipes, pipeline["views"])
    for i, (source, name, comparison, roles, first) in enumerate(schedule, 1):
        number = f"{i:03d}"
        gamut, _, _, view = pipeline["views"][name]
        record = dict(pair=number, source=source, view=view, gamut=gamut, comparison=comparison, first=first)
        for label, role in zip("AB", roles, strict=True):
            src = folders[source] / f"{name}-{role}.jpg"
            filename = f"{number}-{label}.jpg"
            copyfile(src, output / "pairs" / filename)
            hashes[filename] = digest(src)
            record[label] = recipes[source]["settings"][role]
        pairs.append(record)

    manifest = dict(seed=SEED, side_seed=SIDE_SEED, first_seed=FIRST_SEED,
                    pipeline=pipeline, sources=recipes, jpeg_sha256=hashes)
    write_review(output, static, manifest, pairs)


def write_review(output, static, manifest, pairs, *, short=False, label="B20"):
    numbered = re.fullmatch(r"(B21|B23|B27)-round-[0-9]{3}", label)
    if label != "B20" and (not numbered or short):
        raise ValueError("Unknown review format")
    if short:
        label = "B20-short"
    if not pairs:
        raise ValueError(f"{label} review needs at least one pair")
    if numbered:
        if manifest.get("study") != numbered[1] or any(p["pair"] != f"{i:03d}" for i, p in enumerate(pairs, 1)):
            raise ValueError(f"{label} requires its own manifest and sequential pair numbers starting at 001")
        manifest = dict(manifest, label=label)
    (output / "reveal").mkdir()
    study_id = sha256(json.dumps([manifest, pairs], sort_keys=True).encode()).hexdigest()
    write_json(output / "reveal/manifest.json", dict(study_id=study_id, **manifest))
    write_json(output / "reveal/key.json", dict(study_id=study_id, pairs=pairs))
    block = 32 if label == "B20" else 16
    csv_header = "pair,choice,notes"
    csv_suffix = ""
    import_note = ""
    if short:
        import_note = (
            "Pair numbers and sides match the original B20 review. To resume, import its 384-row CSV. "
            "The viewer keeps only the selected choices and notes. Keep your original CSV as a backup."
        )
    elif numbered:
        csv_header += ",study_id"
        csv_suffix = "," + study_id
        import_note = (
            "Use only the CSV from this round. Keep the `study_id` column unchanged on every row. "
            "The viewer checks this identifier before restoring your choices and notes."
        )
    # Keep the older rounds' meaning of Same and their original score files.
    separate_tie = numbered and numbered[1] in ("B23", "B27")
    separate_key = numbered and numbered[1] == "B27"
    combined = label == "B27-round-002"
    if combined:
        import_note = (
            "Import a CSV from this round to resume, or import your B27-round-001 CSV to restore "
            "only the first 45 pairs. Keep the `study_id` column unchanged on every row."
        )
        if (not re.fullmatch("[0-9a-f]{64}", manifest["original_study_id"]) or
                manifest["sdr_pairs"] != 45 or not 45 < len(pairs) <= 96):
            raise ValueError("Expected the original B27 SDR round followed by up to 51 HDR pairs")
    values = {
        "STUDY_ID": study_id,
        "STARTS": "".join(p["first"] for p in pairs),
        "PAIRS": ",".join(p["pair"] for p in pairs),
        "COUNT": str(len(pairs)),
        "LABEL": label,
        "BLOCK": str(block),
        "BLOCKS": str((len(pairs) + block - 1) // block),
        "FULL_COUNT": str(384 if short else len(pairs)),
        "CSV_HEADER": csv_header,
        "SDR_COUNT": str(manifest["sdr_pairs"]) if combined else str(len(pairs)),
        "SDR_ID": manifest["original_study_id"] if combined else "",
        "SCREEN": ("Use an HDR-capable display and a browser that supports PQ PNGs. "
                   "Enable HDR and turn off adaptive brightness and night mode. "
                   "If the browser cannot show HDR, save your progress before pair 046."
                   if combined else "Use a color-managed SDR screen with adaptive brightness and night mode off."),
        "VIEWING": ("Pairs 001–045 are color-managed SDR JPEGs. The remaining pairs are 16-bit "
                    "Rec.2100-PQ PNGs mastered for 1,000 nits. Use an HDR display and a browser "
                    "with HDR PNG support. Turn off night mode and adaptive brightness. "
                    "The browser's HDR status is advisory. If HDR is unavailable, export your "
                    "CSV before pair 046 and resume on an HDR display." if combined else
                    "Use a color-managed SDR display, disable night mode and adaptive brightness, "
                    "and keep your lighting consistent. The JPEGs carry an sRGB profile and need no extra gamma adjustment."),
        "FILES": ("`-A` and `-B` files with the corresponding `.jpg` or `.png` extension" if combined else
                  "`-A.jpg` and `-B.jpg` files"),
        "IMPORT_NOTE": import_note,
        "COLUMNS": "5" if separate_tie else "4",
        "CHOICE_HINT": ("Same = looks identical · Tie = visible difference, no preference"
                        if separate_tie else "Choosing advances"),
        "SAME_GUIDE": ("if the images look identical, <b>T</b> if you see a difference but have no preference"
                       if separate_tie else "for no meaningful preference"),
        "TIE_LABEL": "Tie, " if separate_tie else "",
        "KEY_NOTICE": ("The answer key is distributed separately." if separate_key else
                       "Keep the `reveal/` folder closed until you finish all rounds of the study."),
        "KEY_GUIDE": ("The answer key is supplied separately after scoring." if separate_key else
                      "Wait until all rounds are complete before using Reveal results to load <b>reveal/key.json</b>."),
        "FINISH": ("Return the JSON file for analysis. If you receive the separate answer key, "
                   "click **Reveal results** and select `key.json`." if separate_key else
                   "If more rounds are planned, return the JSON and leave the key unopened.\n\n"
                   "After the final round, click **Reveal results** and select `reveal/key.json` from this directory "
                   "to match each choice with its settings. The manifest records the rendering details."),
    }
    for name in ("index.html", "README.md"):
        text = (static / name).read_text(encoding="utf-8")
        for key, value in values.items():
            text = text.replace(f"__B20_{key}__", value)
        # Select the controls and reveal code as a unit, preserving the archived viewers.
        text = re.sub(r"__B23_BEGIN__\n(.*?)__B23_ELSE__\n(.*?)__B23_END__\n",
                      r"\1" if separate_tie else r"\2", text, flags=re.S)
        text = re.sub(r"__B27_BEGIN__\n(.*?)__B27_ELSE__\n(.*?)__B27_END__\n",
                      r"\1" if separate_key else r"\2", text, flags=re.S)
        text = re.sub(r"__HDR_BEGIN__\n(.*?)__HDR_END__\n", r"\1" if combined else "", text, flags=re.S)
        if "__B20_" in text or "__B23_" in text or "__B27_" in text or "__HDR_" in text:
            raise ValueError(f"Unresolved template variable in {name}")
        (output / name).write_text(text, encoding="utf-8")
    rows = "".join(p["pair"] + ",," + csv_suffix + "\n" for p in pairs)
    (output / "scores.csv").write_text(csv_header + "\n" + rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, required=True, action="append")
    for name in ("static", "output-dir", "grade", "opendrt"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    package(args.output_dir, args.static, args.render, args.grade, args.opendrt)


if __name__ == "__main__":
    main()
