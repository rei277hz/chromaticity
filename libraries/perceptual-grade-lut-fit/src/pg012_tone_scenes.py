"""Screen matched Tone edits on reserve EXRs and render full-frame blind pairs."""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
from shutil import copyfile

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "preview", "select", "replay"))
    for arg in ("output-dir", "model", "color", "opendrt", "selection", "previous"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--hk", action="store_true")
    parser.add_argument("--frame", nargs=4)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--shard", action="append", type=Path)
    args = parser.parse_args()
    lanes = cpu.partitions(18, 18, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[args.lane % len(lanes)])

import numpy as np

from . import alt_order_run as run, b20_short, b21_render, jmh_control_scenes as screen
from . import jmh_density_scenes as photos, jmh_scenes, pg012_tone as tone, review_render as display


TARGET = len(tone.EDITS) * 2 * len(tone.CHARTS) * len(photos.VIEWS)


def cases(frame):
    source = Path(frame[1]).name
    for donor in tone.CHARTS:
        for i, edit in enumerate(tone.edits()):
            for view in photos.VIEWS:
                yield dict(edit, id=f"{frame[0]}-{i}-{donor}-{view}", source=source, donor=donor,
                           look=view, left="jmh", right="cam")


def preview(args, scene, models, processors):
    h, w, _ = scene.shape
    size = (round(320 * w / max(w, h)), round(320 * h / max(w, h)))
    small = jmh_scenes._thumbnail(scene, size)
    rows = []
    for row in cases(args.frame):
        donor = row["donor"]
        curve = tone.prepare(models[donor], {row["key"]: row["amounts"][1]})
        images = []
        for receiver in tone.CHARTS:
            pixels = np.asarray(tone.render(small, curve, donor, receiver))
            image = photos.project(pixels, row["look"], processors, args.opendrt)
            images.append(b20_short.oklab(np.rint(255. * image).reshape(size[1], size[0], 3)))
        rows.append(row | screen._evidence(*screen._visibility(*images, w)))
    return rows


def choose(rows, count):
    """Cover control, direction, curve origin and view. Prefer visibly different whole frames."""
    groups, used, picked = defaultdict(list), set(), []
    shots, repeats = Counter(), Counter()
    for r in rows:
        groups[r["key"], r["direction"], r["donor"], r["look"]].append(r)
    # Take one from every available combination before repeating any.
    while groups and len(picked) < count:
        for group in sorted(list(groups), key=lambda k: (len(groups[k]), k)):
            available = [r for r in groups[group] if r.get("stimulus", r["id"]) not in used]
            if not available:
                del groups[group]
                continue

            def priority(r):
                return (not r["evident"], r["frame"] < b20_short.MIN_FRACTION,
                        repeats[r["source"], r["key"], r["direction"]],
                        shots[r["source"]], -r["frame"], -r["local"], r["id"])

            row = min(available, key=priority)
            picked.append(row)
            used.add(row.get("stimulus", row["id"]))
            shots[row["source"]] += 1
            repeats[row["source"], row["key"], row["direction"]] += 1
            groups[group].remove(row)
            if len(picked) == count:
                break
    return picked


def shortlist(rows):
    # Include the strongest whole-frame preview for each condition when
    # diversity alone only supplied borderline cases. Downsampling can
    # overestimate the area that passes on the delivered JPEGs.
    selected = choose(rows, 2 * TARGET)
    best = {}
    for r in sorted(rows, key=lambda r: (-r["frame"], -r["local"], r["id"])):
        best.setdefault((r["instruction"], r["look"], r["donor"]), r)
    for row in best.values():
        group = [r for r in selected if all(row[k] == r[k] for k in ("instruction", "look", "donor"))]
        if row not in group and max(r["frame"] for r in group) < .05:
            selected.append(row)
    return selected


def replay(args, scene, models, processors):
    icc = (args.color / "icc/srgb_rec709_display.icc").read_bytes()
    tasks = {r["id"]: r for r in cases(args.frame)}
    kept, originals = [], {}
    selection = run.read(args.selection)
    if args.hk:
        # Freeze the first round's full choice of trials and reuse its three
        # unchanged images. The key, independent of votes, selects the trials.
        previous = {r["id"]: r for r in run.read(args.previous / "result.json")["candidates"]}
        candidates = selection["pairs"]
    else:
        candidates = selection["candidates"]
    for candidate in candidates:
        if candidate["source"] != Path(args.frame[1]).name:
            continue
        row = tasks[candidate["id"]]
        original = previous[row["id"]] if args.hk else candidate
        if any(original[k] != v for k, v in row.items()):
            raise ValueError("Unexpected native edit")
        donor, view = row["donor"], row["look"]
        images = {}
        if args.hk:
            row["right"] = tone.HK_VARIANT
            for role in ("original", "left1", "left2"):
                name = original["images"][role]
                copyfile(args.previous / name, args.output_dir / name)
                images[role] = name

        def edit_pair(step):
            curve = tone.prepare(models[donor], {row["key"]: row["amounts"][step - 1]})
            for side in (("right",) if args.hk else ("left", "right")):
                role = side + str(step)
                path = args.output_dir / f"{row['id']}-{role}.jpg"
                photos.render_jpeg(path, scene, lambda p: tone.render(p, curve, donor, row[side]),
                                   view, processors, args, icc)
                images[role] = path.name

        edit_pair(2)
        labs = [screen._reduced(args.output_dir / images[role]) for role in ("left2", "right2")]
        evidence = screen._evidence(*b21_render.visibility(*labs))
        if args.hk:
            # Visibility is descriptive in the paired follow-up, never a filter.
            edit_pair(1)
            kept.append(dict(row, images=images, **evidence))
            continue
        if evidence["evident"]:
            if view not in originals:
                path = args.output_dir / (view + ".jpg")
                photos.render_jpeg(path, scene, lambda p: p, view, processors, args, icc)
                originals[view] = path.name
            images["original"] = originals[view]
            original = screen._reduced(args.output_dir / images["original"])
            if all(screen._evidence(*b21_render.visibility(original, lab))["evident"] for lab in labs):
                edit_pair(1)
                kept.append(dict(row, images=images, **evidence))
                continue
        for role in ("left2", "right2"):
            (args.output_dir / images[role]).unlink()
        kept.append(dict(row, images={}, **evidence))
    return kept


def main(args):
    args.output_dir.mkdir(exist_ok=True, parents=True)
    if args.action == "select":
        rows = [r for path in args.shard for r in run.read(path)["candidates"]]
        if (set(r["source"] for r in rows) != jmh_scenes.reserved() or len(rows) != 18 * TARGET
                or len({r["id"] for r in rows}) != len(rows)):
            raise ValueError("Incomplete or duplicate scene previews")
        return dict(feasible=len(rows), preview_evident=sum(r["evident"] for r in rows),
                    candidates=shortlist(rows))
    models = tone.designs(run.read(args.model))
    if args.action == "audit":
        return tone.audit(models, hk=args.hk)
    action = preview if args.action == "preview" else replay
    return dict(candidates=action(args, photos.read_frame(args.frame), models, display.processors(args.color)))


if __name__ == "__main__":
    run.save(args.output_dir, main(args))
