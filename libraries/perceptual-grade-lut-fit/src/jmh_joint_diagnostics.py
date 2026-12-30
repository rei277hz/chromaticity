"""Explain residual reversals on real scene samples and bound local slider separation."""
import argparse
from collections import defaultdict
from functools import partial
from io import BytesIO
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from . import alt_order_run as run, b20_render, b20_short, b21_render, b26_opendrt, jmh_control_study as study
from . import jmh_controls as mc, jmh_joint_float as floating, jmh_joint_scenes as photos, jmh_joint_study as trial, jmh_shadow as sh
from . import linear, ok_jmh, ok_space


def separation(values, derivatives, mass):
    """Outer bound on the angle between monotone edits preserving the physical mid tangent.

    Orient both edits toward increasing x. The necessary derivative conditions at the low
    and Midtones ends confine both vectors to the sector between two physical derivatives.
    Ignore travel limits and the other neighbors, making the bound optimistic.
    """
    curve = mc.curve(values)
    x, m = curve[0][1:3]
    y, r = curve[1][1], curve[2][1]
    D, e = curve[3][1:3]
    S, rho, sigma = x * D / y, D / r, e / r
    # q is dD/dr. On the low interval dS/dln x >= -2(1+sqrt(S)).
    lower = -rho * (m - x) / x * (1. + 2. * (1. + np.sqrt(S)) / S)
    upper = 1. + 2. / sigma
    # At q=0, dD = 0. Varying q adds only a Shadow Contrast derivative.
    tangent = trial.jacobian("bounded-0-0-pin", values)[1]
    tangent /= tangent[0]
    dx = x * .42 * mc._GAMMA * (1. - mc._WHITE * (x / 100.)**(1. / mc._GAMMA))
    def ray(q):
        v = tangent.copy()
        v[1] += q * dx / (rho * (m - x))
        rgb = (v @ derivatives.reshape(len(v), -1)).reshape(-1, 3)
        vector = (np.sqrt(mass)[:, None] * rgb).ravel()
        return vector / np.linalg.norm(vector)
    cosine = float(np.clip(ray(lower) @ ray(upper), -1., 1.))
    return dict(minimum_q=float(lower), maximum_q=float(upper), angle=float(np.degrees(np.arccos(cosine))),
                unique_ceiling=1. - max(0., cosine)**2)


@partial(jax.jit, static_argnames=("display",))
def trace(theta, scene, display):
    d = sh.design("current")
    steps = {}
    rgb = sh.grade(theta, scene, design=d, trace=steps, display=display)
    view = b26_opendrt.display_linear(rgb)
    lab = ok_space.coordinates(view @ linear.REC709_TO_XYZ_D65.T, "oklch")
    return jnp.stack([*(steps[k][:, 0] for k in ("input", "tone", "black", "toning")),
                      ok_jmh.enter(rgb)[:, 0], rgb @ linear.AP1_TO_XYZ_D65[1], lab[:, 0]], axis=1)


def encoding(scene, display, stage, row, role):
    """Locate the first wrong-direction changes on identical full-resolution display blocks."""
    def render(theta):
        codes = floating.render(scene, display, theta)
        quantized = np.rint(codes).astype(np.uint8)
        source = Image.fromarray(quantized)
        jpeg = BytesIO()
        source.save(jpeg, format="JPEG", quality=100, subsampling=0, progressive=False)
        with Image.open(jpeg) as decoded:
            return dict(floating=floating.blocks(codes), rounded=floating.blocks(quantized), reduced=np.asarray(source.reduce(4)),
                        jpeg=floating.blocks(np.asarray(decoded)), delivered=np.asarray(decoded.reduce(4)))

    before, after = (render(stage[k]) for k in ("original", role))
    sign = photos.blind.orientation(row["control"], row["direction"])
    output = {}
    for name, values in before.items():
        motion = sign * (b20_short.oklab(after[name]) - b20_short.oklab(values))[..., 0]
        output[name] = dict(opposite=float(np.mean(motion <= -.01)), intended=float(np.mean(motion >= .01)))
    if output["delivered"]["opposite"] != row["effect"][role]["opposite"]:
        raise ValueError("JPEG diagnostic differs from the screened edit")
    return output


def scene_diagnostics(rows, frames):
    """Track sign on original sampled pixels. JPEG block changes are recorded separately."""
    starts = photos.looks()
    cases = defaultdict(list)
    for row in rows:
        for name, effect in row["effect"].items():
            if effect["opposite"] > effect["intended"]:
                cases[row["source"]].append((row, name))
    results = []
    for path, digest, cohort in frames:
        path = Path(path)
        if path.name not in cases:
            continue
        if photos.scenes.digest(path) != digest:
            raise ValueError("Unexpected scene content")
        matrix = b20_render.E_GAMUT_TO_XYZ if cohort == "SRIC" else b21_render.AP0_TO_XYZ
        xyz = b20_render.read_xyz(path, matrix)
        sample = photos.scenes.sample(xyz).reshape(-1, 3)
        scene = sample @ linear.XYZ_D65_TO_AP1.T
        for row, role in cases.pop(path.name, []):
            display, values = starts[row["look"]]
            stage = dict(photos.parameters(row, values))
            before, after = [np.asarray(trace(stage[k], scene, display)) for k in ("original", role)]
            if not np.isfinite([before, after]).all():
                raise ValueError("Nonfinite signed scene response")
            delta = (after - before) * photos.blind.orientation(row["control"], row["direction"])
            opposite = delta[:, -1] <= -.01
            labels = ("tone_J", "black_J", "toning_J", "grade_J", "grade_Y")
            wrong = {k: int(np.sum(opposite & (delta[:, i] < -1.e-10))) for i, k in enumerate(labels, 1)}
            results.append(dict(id=row["id"], look=row["look"], source=path.name, role=role,
                                direction=row["direction"], control=row["control"], samples=len(sample),
                                opposite=int(opposite.sum()), intended=int((delta[:, -1] >= .01).sum()),
                                negative_input_J=int(np.sum(opposite & (before[:, 0] < 0.))),
                                absolute_tone_reversed=int(np.sum(opposite & (np.sign(before[:, 0])
                                                                              * delta[:, 1] < -1.e-10))),
                                opposite_by_stage=wrong, jpeg=row["effect"][role],
                                encoding=encoding(xyz @ linear.XYZ_D65_TO_AP1.T, display, stage, row, role)))
    if cases:
        raise ValueError("Missing reserve scene")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("scenes", "chart", "profile", "primary-grades", "validation", "validation-grades", "output-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--frame", nargs=3, action="append", required=True)
    args = p.parse_args()
    _, grades = trial.jmh_frozen.load(sh.frozen())
    d = sh.design("current")
    bounds = {}
    for grade, values in grades.items():
        scene, weights, _ = study.samples(args, grade, "validation")
        bounds[grade] = separation(values, study.derivatives(d, values, scene), weights)
    cases = scene_diagnostics(run.read(args.scenes)["candidates"], args.frame)
    run.save(args.output_dir, dict(bounds=bounds, reversals=cases,
                                   mean_ceiling=float(np.mean([r["unique_ceiling"] for r in bounds.values()]))))


if __name__ == "__main__":
    main()
