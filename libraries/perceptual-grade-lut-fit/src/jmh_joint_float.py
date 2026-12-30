"""Confirm the 8-bit candidates on the same full frames before quantization."""
import argparse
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
from . import alt_order_run as run, b20_render, b20_short, b21_render, jmh_joint_scenes as photos
from . import jmh_scenes as scenes, jmh_shadow as sh, linear


def blocks(image):
    """Average the sRGB code values in floating point, including partial edge blocks."""
    h, w = image.shape[:2]
    i, j = np.arange(0, h, 4), np.arange(0, w, 4)
    sums = np.add.reduceat(np.add.reduceat(image, i, axis=0), j, axis=1)
    return sums / (np.minimum(h - i, 4)[:, None] * np.minimum(w - j, 4)[None, :])[..., None]


def render(scene, display, theta):
    n = 65536
    flat = scene.reshape(-1, 3)
    out = np.empty_like(flat, dtype=np.float64)
    for i in range(0, len(flat), n):
        part = flat[i:i + n]
        rgb, _ = scenes._project(sh.design("current"), theta, np.pad(part, ((0, n - len(part)), (0, 0)),
                                                                   mode="edge"), display)
        out[i:i + len(part)] = np.asarray(rgb)[:len(part)]
    return 255. * scenes._srgb(out.reshape(scene.shape))


def screen(rows, path, digest, cohort):
    wanted = [r for r in rows if r["eligible"]]
    if not wanted:
        return {}
    if scenes.digest(path) != digest or any(r["source"] != path.name for r in wanted):
        raise ValueError("Floating-point replay frame differs from JPEG frame")
    matrix = b20_render.E_GAMUT_TO_XYZ if cohort == "SRIC" else b21_render.AP0_TO_XYZ
    scene = b20_render.read_xyz(path, matrix) @ linear.XYZ_D65_TO_AP1.T
    starts, output, originals = photos.looks(), {}, {}
    for row in wanted:
        display, values = starts[row["look"]]
        labs = {}
        for role, theta in photos.parameters(row, values):
            if role == "original" and row["look"] in originals:
                labs[role] = originals[row["look"]]
                continue
            labs[role] = b20_short.oklab(blocks(render(scene, display, theta)))
            if role == "original":
                originals[row["look"]] = labs[role]
        output[row["id"]] = photos.blind.evidence(labs, row["control"], row["direction"], scene.shape[1])
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lane", type=int, default=0)
    p.add_argument("--frame", nargs=3, required=True)
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    data = run.read(args.scenes)
    source, checksum, group = args.frame
    evidence = screen(data["candidates"], Path(source), checksum, group)
    run.save(args.output_dir, dict(decision_sha256=data["decision_sha256"], evidence=evidence))
