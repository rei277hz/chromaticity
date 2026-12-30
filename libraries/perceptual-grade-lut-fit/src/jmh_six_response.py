"""Study 006. Follow the same signed colors through every stage of a frozen Grade."""
import argparse
from functools import partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_run as run, jmh_duo_probe as probe, jmh_probes as probes, jmh_shadow as sh
from . import jmh_six_model as model, jmh_six_precision as precision, jmh_trio_census as census, ok_jmh


ORDER = "XTFBNSE"


def experiments(controls):
    """E applies six hue-dependent exposures. Linear Exposure has a separate control."""
    exposure = {k: 0. for k in controls if k.startswith("warp_exposure_stops_")}
    if len(exposure) != 6:
        raise ValueError("Expected all six Warp exposure controls")
    changes = {
        "neutral_stops": {"saturation_stops": 0.},
        "neutral_contrast": {"saturation_contrast": 1.},
        "neutral_global": {"saturation_stops": 0., "saturation_contrast": 1.},
        "neutral_regional": {"shadow_saturation": 0., "highlight_saturation": 0.},
        "neutral_exposure": exposure,
        "neutral_linear_exposure": {"exposure": 0.},
    }
    yield model.BASE, model.BASE, {}
    for label, reset in changes.items():
        yield label, model.BASE, reset
    for key in ("stable", model.CONTINUOUS, *model.TAILS):
        yield key, key, {}


@partial(jax.jit, static_argnames=("design",))
def _trace(design, settings, scene):
    def evaluate(theta):
        trace = {}
        opened = sh.grade(theta, scene, design=design, trace=trace)
        return opened, jnp.stack([trace[token] for token in ORDER])

    opened, states = jax.vmap(evaluate)(settings)
    # Toe occupies the second pair of settings. Convert intermediate
    # stages for inspection only. No AP1 round trip enters the Grade.
    toe = states[2:4]
    return opened, toe, ok_jmh.leave(toe)


def energy(values, mass, indices, tracked):
    """Report both the original 005 point and whichever color leads this experiment."""
    if values.shape != (2, len(mass), 3) or not np.isfinite(values).all():
        raise ValueError("Expected a finite response pair for every sample")
    change = values[1] - values[0]
    power = mass * np.einsum("ij,ij->i", change, change)
    total = float(power.sum())
    peak = int(power.argmax())
    pair = values[:, tracked]
    return dict(total=total, fraction=float(power[tracked] / total) if total else None,
                peak_index=int(indices[peak]) if total else None,
                peak_fraction=float(power[peak] / total) if total else None,
                values=pair.tolist(), max_abs=float(np.abs(pair).max()),
                max_change=float(np.abs(change[tracked]).max()),
                chart_max_abs=float(np.abs(values).max()), chart_max_change=float(np.abs(change).max()))


def measure(d, controls, scene, mass, indices, tracked):
    if "".join(d.order) != ORDER or probe.PHYSICAL[1] != sh.LOW:
        raise ValueError("Unexpected Toe experiment stage order")
    settings, steps = probes._perturb(d, controls, probe.PHYSICAL)
    gram = np.zeros((4, 4))
    chart = np.empty((2, len(ORDER), len(scene), 3))
    rgb = np.empty_like(chart)
    for i in range(0, len(scene), probes._BLOCK):
        part = scene[i:i + probes._BLOCK]
        padded = np.pad(part, ((0, probes._BLOCK - len(part)), (0, 0)), mode="edge")
        opened, states, converted = map(np.asarray, _trace(d, settings, padded))
        sl = slice(i, i + len(part))
        chart[:, :, sl] = states[:, :, :len(part)]
        rgb[:, :, sl] = converted[:, :, :len(part)]
        np.testing.assert_allclose(rgb[:, -1, sl], opened[2:4, :len(part)], atol=1.e-10, rtol=1.e-10)
        diff = (opened[1::2, :len(part)] - opened[::2, :len(part)]) / steps[:, None, None]
        rows = (diff * np.sqrt(mass[sl])[None, :, None]).reshape(4, -1)
        gram += rows @ rows.T
    summary = probe.response(gram)
    stages = {}
    for j, token in enumerate(ORDER):
        ap1 = rgb[:, j]
        cones = ap1 @ ok_jmh._TO_CONES.T
        relative = precision.cones(ap1[:, tracked])[1]
        stages[token] = dict(jmh=energy(chart[:, j], mass, indices, tracked),
                             ap1=energy(ap1, mass, indices, tracked),
                             cones=dict(energy(cones, mass, indices, tracked),
                                        min_relative=float(relative.min()),
                                        min_abs=float(np.abs(cones[:, tracked]).min())))
    return dict(independent=summary["unique"], overlap=summary["overlap"][0], stages=stages,
                step=float(steps[1]))


def audit(args):
    data = run.read(args.decision)
    refits = run.read(args.fits)["models"]
    looks = data["models"][model.BASE]["probe"]["looks"]
    results = {}
    for grade, (split, index) in precision.PEAKS.items():
        look = looks[grade]
        scene, mass, indices, holdout = census._read(args, grade, split == "validation")
        if split == "holdout":
            scene, mass, indices = scene[holdout], mass[holdout], indices[holdout]
        mass = mass / mass.sum()
        [tracked] = np.flatnonzero(indices == index)
        controls = look["controls"]
        cases = {}
        for label, key, reset in experiments(controls):
            row = measure(model.design(key), controls | reset, scene, mass, indices, tracked)
            cases[label] = dict(row, design=key, reset=reset)
        for key in model.TAILS:
            [fit] = [r for r in refits[key]["fits"] if r["grade"] == grade]
            row = measure(model.design(key), fit["controls"], scene, mass, indices, tracked)
            cases[key + " refitted"] = dict(row, design=key, reset=None)
        baseline = cases[model.BASE]
        if baseline["stages"]["E"]["ap1"]["peak_index"] != index:
            raise ValueError("Study 005 peak was not reproduced")
        expected = look["measurements"][split]["all"]
        np.testing.assert_allclose(baseline["independent"], expected["unique"], atol=1.e-9)
        results[split] = dict(grade=grade, index=index, source=scene[tracked].tolist(),
                              weight=float(mass[tracked]), samples=len(scene), rows=cases)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output-dir", "chart", "validation", "primary-grades", "validation-grades", "profile", "decision", "fits"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    run.save(args.output_dir, audit(args))
