"""Round 002. Render every bracket at native resolution before selection."""
import argparse
from collections import defaultdict
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--lane", type=int, default=0)
    lanes = cpu.partitions(18, 18, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[(9 + early.parse_known_args()[0].lane) % len(lanes)])

import numpy as np

from . import alt_order_run as run, b20_render, b21_render, linear
from . import jmh_control_scenes as renderer, jmh_joint as joint, jmh_joint_evidence as blind
from . import jmh_scenes as scenes, jmh_shadow as sh


def looks():
    result = {"reset": (False, {}), "mixed": (True, sh.mixed(sh.design("current")))}
    for r in sh.frozen()["model"]["fits"]:
        result[r["grade"]] = (r["mode"] == "aces", r["controls"])
    return result


def schedule(decision, index):
    if decision["format"] != "jmh-joint-002" or list(looks()) != list(decision["settings"]):
        raise ValueError("Changed shadow study settings")
    for control, pair in decision["finalists"].items():
        if len(set(pair)) != len(pair) or any(decision["models"][k]["failures"] for k in pair):
            raise ValueError("Duplicate or disqualified joint design")
        if len(pair) < 2:
            continue
        left, right = pair
        for i, look in enumerate(decision["settings"]):
            for direction in (-1, 1):
                yield dict(id=f"f{index}-l{i}-{control}-{direction:+d}", look=look, control=control,
                           left=left, right=right, direction=direction)


def parameters(row, values):
    """All four adjustments start at exactly the same frozen Grade."""
    d = sh.design("current")
    yield "original", sh.parameters(d, values)
    for side in ("left", "right"):
        for i, size in enumerate(renderer.STRENGTHS, 1):
            moved = joint.matched(row[side], values, row["control"], row["direction"] * size)
            yield side + str(i), sh.parameters(d, moved)


def frame(info, decision, output, icc):
    index, path, checksum, cohort, _ = info
    path = Path(path)
    rows = list(schedule(decision, index))
    if path.name not in scenes.reserved() or scenes.digest(path) != checksum:
        raise ValueError("Changed reserve EXR")
    if not rows:
        return []
    matrix = b20_render.E_GAMUT_TO_XYZ if cohort == "SRIC" else b21_render.AP0_TO_XYZ
    xyz = b20_render.read_xyz(path, matrix)
    scene = xyz @ linear.XYZ_D65_TO_AP1.T
    del xyz
    starts, cache = looks(), {}

    def render(display, point):
        token = (display, point.tobytes())
        if token not in cache:
            name = f"f{index}-{len(cache)}.jpg"
            renderer._jpeg(output / name, scene, point, display, icc)
            cache[token] = name
        return cache[token]

    results = []
    for row in rows:
        display, values = starts[row["look"]]
        images = {k: render(display, v) for k, v in parameters(row, values)}
        _, evidence = blind.inspect({k: output / v for k, v in images.items()}, row)
        if evidence["eligible"]:
            evidence["images"] = images
        results.append(dict(row, source=path.name, **evidence))
    # Keep only reviewable brackets, but retain every measurement.
    used = {name for r in results for name in r.get("images", {}).values()}
    for name in set(cache.values()) - used:
        (output / name).unlink()
    return results


def summary(rows):
    totals = defaultdict(dict)
    for row in rows:
        for side in ("left", "right"):
            counts = totals[row[side]].setdefault(row["control"], dict(total=0, visible=0, weak=0, reversed=0))
            for i in "12":
                e = row["effect"][side + i]
                counts["total"] += 1
                counts["visible"] += int(e["visible"])
                counts["reversed"] += int(e["opposite"] > e["intended"])
                counts["weak"] += int(not e["visible"] and e["opposite"] <= e["intended"])
    return dict(totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("decision", "output-dir", "color"):
        p.add_argument("--" + name, type=Path, required=name in ("decision", "output-dir"))
    p.add_argument("--lane", type=int)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--frame", nargs=5, action="append")
    action.add_argument("--shard", type=Path, action="append")
    args = p.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    decision = run.read(args.decision)
    digest = scenes.digest(args.decision)
    if args.frame:
        icc = (args.color / "icc/srgb_rec709_display.icc").read_bytes()
        rows = [r for info in args.frame for r in frame(info, decision, output, icc)]
        run.save(output, dict(candidates=[r for r in rows if r["eligible"]]), "replay.json")
        rows = [{k: v for k, v in r.items() if k != "images"} for r in rows]
        sources = [Path(f[1]).name for f in args.frame]
    else:
        parts = [run.read(path) for path in args.shard]
        rows = [r for part in parts for r in part["candidates"]]
        sources = [s for part in parts for s in part["sources"]]
        if (any(part["decision_sha256"] != digest for part in parts) or len(sources) != 18
                or set(sources) != scenes.reserved() or len(rows) != 18 * len(list(schedule(decision, 0)))
                or len({r["id"] for r in rows}) != len(rows)):
            raise ValueError("Incomplete or mismatched reserve screen")
    data = dict(decision_sha256=digest, candidates=rows, sources=sources, summary=summary(rows))
    run.save(output, data, "scenes.json")


if __name__ == "__main__":
    main()
