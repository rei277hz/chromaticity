"""Diagnose local independence near the 5% limit without changing study selection."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])

import numpy as np

from . import alt_order_run as run, jmh_black_toe_model as model, jmh_duo_probe as probe
from . import jmh_probes as probes, jmh_shadow as sh, jmh_trio_census as census


def measure(d, controls, scene, mass, indices, fraction, *, track_stages=True):
    points = []
    for name in probe.PHYSICAL:
        lo, hi = d.limits[name]
        for sign in (-1., 1.):
            value = controls[name] + sign * fraction * (hi - lo)
            if not lo <= value <= hi:
                raise ValueError("Perturbation would exceed control limits")
            points.append(sh.parameters(d, controls | {name: value}))
    response = np.empty((4, len(scene), 3))
    tracks = {} if not track_stages or fraction != 1.e-5 else {
        name: np.empty((2, len(scene), 3)) for name in ("tone", "black", "toning", "open_ap1")}
    for i in range(0, len(scene), probes._BLOCK):
        part = scene[i:i + probes._BLOCK]
        padded = np.pad(part, ((0, probes._BLOCK - len(part)), (0, 0)), mode="edge")
        stages = probes._render_changes(d, np.asarray(points), padded)
        for track, state in zip(tracks.values(), stages):
            track[:, i:i + len(part)] = np.asarray(state)[2:4, :len(part)]
        values = np.asarray(stages[-1])[:, :len(part)]
        response[:, i:i + len(part)] = values[1::2] - values[::2]
    # Cosine and energy fractions are invariant under per-control normalization.
    weighted = response * np.sqrt(mass)[None, :, None]
    flat = weighted.reshape(4, -1)
    result = probe.response(flat @ flat.T)
    power = (weighted[1]**2).sum(axis=1)
    k = int(power.argmax())
    retained = np.delete(weighted, k, axis=1).reshape(4, -1)
    trace = {}
    for name, track in tracks.items():
        energy = mass * np.sum((track[1] - track[0])**2, axis=1)
        trace[name] = dict(fraction=float(energy[k] / energy.sum()), values=track[:, k].tolist())
    return dict(fraction=fraction, overlap=result["overlap"][0], independent=result["unique"],
                trace=trace,
                toe_peak=float(power[k] / power.sum()), peak_index=int(indices[k]),
                peak_ap1=scene[k].tolist(), peak_weight=float(mass[k]),
                without_toe_peak=probe.response(retained @ retained.T)["unique"])


def audit(args):
    data = run.read(args.decision)
    key = "toe-lift-36"
    if key not in data["models"]:
        return {}
    d = model.design(key)
    looks = data["models"][key]["probe"]["looks"]
    result = {}
    for split in ("holdout", "validation"):
        name = min(data["replay"]["grades"], key=lambda k: looks[k]["measurements"][split]["all"]["unique"][1])
        look = looks[name]
        scene, mass, indices, mask = census._read(args, name, split == "validation")
        if split == "holdout":
            scene, mass, indices = scene[mask], mass[mask], indices[mask]
        mass = mass / mass.sum()
        rows = [measure(d, look["controls"], scene, mass, indices, fraction)
                for fraction in (1.e-7, 1.e-6, 1.e-5, 1.e-4, 1.e-3, 1.e-2)]
        expected = look["measurements"][split]["all"]
        np.testing.assert_allclose(rows[2]["independent"], expected["unique"], atol=1.e-9)
        # Single-stage counterfactuals at the same settings, without refitting.
        changes = {
            "neutral_global": {"saturation_stops": 0., "saturation_contrast": 1.},
            "neutral_regional": {"shadow_saturation": 0., "highlight_saturation": 0.},
        }
        checks = {label: measure(d, look["controls"] | reset, scene, mass, indices,
                                 1.e-5, track_stages=False) for label, reset in changes.items()}
        result[split] = dict(grade=name, rows=rows, saturation=checks)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output-dir", "chart", "validation", "primary-grades", "validation-grades", "profile", "decision"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run.save(args.output_dir, audit(args))
