"""Screen whole reserve photographs and replay qualifying edits at native resolution."""
import argparse
from collections import Counter
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preview", "select", "replay"))
    for arg in ("output-dir", "calibration", "color", "opendrt", "selection"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--frame", nargs=4)
    parser.add_argument("--lane", type=int)
    parser.add_argument("--shard", action="append", type=Path)
    args = parser.parse_args()
    if args.frame:
        from . import cpu
        lanes = cpu.partitions(18, 18, cpus_per_worker=1)
        os.sched_setaffinity(0, lanes[args.lane % len(lanes)])

import numpy as np
from PIL import Image

from . import alt_order_run as run, b20_render, b20_short, b21_render, jmh_control_scenes as scenes
from . import jmh_density as wd, jmh_scenes, linear, review_render as display


VIEWS = ("OpenDRT", "ACES")
RED = "warp_radial_density_red"


def read_frame(description):
    index, name, digest, cohort = description
    path = Path(name)
    if path.name not in jmh_scenes.reserved() or jmh_scenes.digest(path) != digest:
        raise ValueError(f"Wrong reserve frame {index}")
    matrix = b20_render.E_GAMUT_TO_XYZ if cohort == "SRIC" else b21_render.AP0_TO_XYZ
    return b20_render.read_xyz(path, matrix) @ linear.XYZ_D65_TO_AP1.T


def project(pixels, view, processors, executable):
    if not np.isfinite(pixels).all():
        raise ValueError("Nonfinite open AP1")
    codes = display.display_codes(view, pixels, processors, executable)
    return display.srgb(codes, display.VIEWS[view][2])


def apply(pixels, calibration, variant, key, amount):
    if variant == "original":
        return pixels
    values = {key: amount}
    if variant == "reference":
        return wd.reference(pixels, wd.original.parameters(values))
    return wd.edit(pixels, wd.ref.parameters(values), np.asarray(calibration["coefficients"][variant]))


def preview(args, scene, calibration, processors):
    h, w, _ = scene.shape
    size = (round(288 * w / max(w, h)), round(288 * h / max(w, h)))
    small = jmh_scenes._thumbnail(scene, size)
    lead, *others = calibration["shortlist"]
    result = []
    for i, (key, amounts) in enumerate(wd.edits()):
        images = {}
        for name in calibration["shortlist"]:
            pixels = np.asarray(apply(small, calibration, name, key, amounts[1]))
            for view in VIEWS:
                image = project(pixels, view, processors, args.opendrt)
                images[name, view] = b20_short.oklab(np.rint(255. * image).reshape(size[1], size[0], 3))
        for j, view in enumerate(VIEWS):
            for k, other in enumerate(others):
                frame, local = scenes._visibility(images[lead, view], images[other, view], w)
                result.append(dict(id=f"f{args.frame[0]}-e{i}-v{j}-c{k}", source=Path(args.frame[1]).name,
                                   look=view, left=lead, right=other, key=key, amounts=amounts,
                                   direction="increase" if amounts[1] > 0. else "decrease",
                                   **scenes._evidence(frame, local)))
    return result


def choose(rows, count):
    """Prefer distinct frames and movements. Reserve a third of the budget for increasing Red."""
    shots, groups, controls, views = Counter(), Counter(), Counter(), Counter()
    chosen, used = [], set()
    while len(chosen) < count:
        def priority(row):
            key, sign = row["key"], row["direction"]
            red = key == RED and sign == "increase"
            need_red = 3 * controls[RED, "increase"] <= len(chosen)
            evidence = max(row["frame"] / b20_short.MIN_FRACTION, row["local"] / b21_render.LOCAL_FRACTION)
            return (not row["evident"], red != need_red, groups[row["right"]], views[row["look"]],
                    controls[key, sign], shots[row["source"]], -evidence, row["id"])
        available = [r for r in rows if (r["source"], r["key"], r["direction"], r["look"]) not in used]
        if not available:
            break
        row = min(available, key=priority)
        used.add((row["source"], row["key"], row["direction"], row["look"]))
        shots[row["source"]] += 1
        groups[row["right"]] += 1
        views[row["look"]] += 1
        controls[row["key"], row["direction"]] += 1
        chosen.append(row)
    return chosen


def jpeg(path, scene, calibration, variant, key, amount, view, processors, args, icc):
    render_jpeg(path, scene, lambda block: apply(block, calibration, variant, key, amount),
                view, processors, args, icc)


def render_jpeg(path, scene, edit, view, processors, args, icc):
    """Render a scene-linear edit in bounded tiles and encode the common SDR view."""
    flat = scene.reshape(-1, 3)
    pixels = np.empty(flat.shape, np.float32)
    n = 131072
    for start in range(0, len(flat), n):
        block = flat[start:start + n]
        padded = np.pad(block, ((0, n - len(block)), (0, 0)), mode="edge")
        pixels[start:start + n] = np.asarray(edit(padded))[:len(block)]
    # Keep transfer conversion separate from the scene-linear Grade and bound peak storage.
    out = np.empty(flat.shape, np.uint8)
    for start in range(0, len(flat), 4 * n):
        rgb = project(pixels[start:start + 4*n], view, processors, args.opendrt)
        out[start:start + 4*n] = np.rint(255. * rgb)
    Image.fromarray(out.reshape(scene.shape)).save(path, format="JPEG", quality=100, subsampling=0, icc_profile=icc)


def replay(args, scene, calibration, processors):
    icc = (args.color / "icc/srgb_rec709_display.icc").read_bytes()
    rows = []
    files = {}
    for row in run.read(args.selection)["candidates"]:
        if row["source"] != Path(args.frame[1]).name:
            continue
        def render(variant, step):
            key, amount = (row["key"], row["amounts"][step - 1]) if step else (None, None)
            token = (row["look"], variant, key, amount)
            if token not in files:
                name = f"{len(files)}.jpg"
                jpeg(args.output_dir / name, scene, calibration, variant, key, amount, row["look"],
                     processors, args, icc)
                files[token] = name
            return files[token]

        images = {side + "2": render(row[side], 2) for side in ("left", "right")}
        a, b = (scenes._reduced(args.output_dir / name) for name in images.values())
        evidence = scenes._evidence(*b21_render.visibility(a, b))
        checked = row | evidence
        if evidence["evident"]:
            images.update(original=render("original", 0), reference1=render("reference", 1),
                          reference2=render("reference", 2), left1=render(row["left"], 1),
                          right1=render(row["right"], 1))
            before, after = (scenes._reduced(args.output_dir / images[k]) for k in ("original", "reference2"))
            checked["target_visible"] = scenes._evidence(*b21_render.visibility(before, after))["evident"]
            if checked["target_visible"]:
                checked["images"] = images
        rows.append(checked)
    keep = {name for row in rows for name in row.get("images", {}).values()}
    for name in set(files.values()) - keep:
        (args.output_dir / name).unlink()
    return rows


def main(args):
    args.output_dir.mkdir(exist_ok=True, parents=True)
    if args.action == "select":
        rows = [row for shard in args.shard for row in run.read(shard)["candidates"]]
        if {r["source"] for r in rows} != jmh_scenes.reserved() or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Incomplete or duplicate preview set")
        run.save(args.output_dir, dict(feasible=len(rows), preview_evident=sum(r["evident"] for r in rows),
                                       candidates=choose(rows, 72)))
    else:
        calibration = run.read(args.calibration)
        action = preview if args.action == "preview" else replay
        result = action(args, read_frame(args.frame), calibration, display.processors(args.color))
        run.save(args.output_dir, dict(candidates=result))


if __name__ == "__main__":
    main(args)
