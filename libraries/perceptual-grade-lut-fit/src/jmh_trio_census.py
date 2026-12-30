"""Independent response census over all chart colors with positive photographic weight."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])

import numpy as np
from . import alt_order_run as run, b22_fit, jmh_probes as probes, jmh_shadow as sh, jmh_trio as trio
from . import jmh_trio_model as models, jmh_trio_study as study, linear


def _read(args, name, validation):
    ref = sh.frozen()["inputs"][name]["validation" if validation else "training"]
    path, grades, size = ((args.validation, args.validation_grades, 512) if validation else
                          (args.chart, args.primary_grades, 256))
    chart, _, mass, origin = b22_fit.inputs(path, grades / (name + ".exr"), args.profile, ref["mode"], "photo", size)
    if origin != ref or not np.isfinite(mass).all() or np.any(mass < 0.):
        raise ValueError("Changed JMh study inputs")
    indices = np.flatnonzero(mass > 0.)
    scene = chart.pixels[indices] @ linear.XYZ_D65_TO_AP1.T
    if not len(scene) or not np.isfinite(scene).all():
        raise ValueError("Missing or invalid photographic chart support")
    return scene, mass[indices], indices, chart.holdout[indices]


def _physical(d, controls, scene):
    settings, step = probes._perturb(d, controls, study.physical(d.key))
    delta = np.empty((5, len(scene), 3))
    for start in range(0, len(scene), probes._BLOCK):
        rgb = scene[start:start + probes._BLOCK]
        padded = np.pad(rgb, ((0, probes._BLOCK - len(rgb)), (0, 0)), mode="edge")
        pixels = np.asarray(probes._render_changes(d, settings, padded)[-1])[:, :len(rgb)]
        delta[:, start:start + len(rgb)] = (pixels[1::2] - pixels[::2]) / step[:, None, None]
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite census responses")
    return delta


def _group(scene, mass, indices, weighted):
    """Do not renormalize signed groups. Their Gram matrices add up to the all-color matrix."""
    flat = weighted.reshape(5, -1)
    gram = flat @ flat.T
    influence = []
    removed = set()
    for row in weighted[:3]:
        energy = np.sum(row**2, axis=1)
        total = energy.sum()
        if total == 0.:
            influence.append(None)
            continue
        i = int(energy.argmax())
        removed.add(i)
        k = min(10, len(energy))
        influence.append(dict(index=int(indices[i]), source=scene[i].tolist(), weight=float(mass[i]),
                              peak_fraction=float(energy[i] / total),
                              top10_fraction=float(np.partition(energy, -k)[-k:].sum() / total)))
    keep = np.ones(len(indices), bool)
    keep[list(removed)] = False
    trimmed = weighted[:, keep].reshape(5, -1)
    return dict(**study.response(gram), weight=float(mass.sum()), samples=len(indices), gram=gram.tolist(),
                leverage=influence, removed=len(removed),
                without_peaks=study.response(trimmed @ trimmed.T) if keep.any() else None)


def census(scene, mass, indices, delta, jacobian):
    """Split the same open AP1 responses by source sign, retaining original chart indices."""
    scene, mass = probes._supported((scene, mass))
    if len(indices) != len(scene) or delta.shape != (5, len(scene), 3):
        raise ValueError("Mismatched chart mask or response matrix")
    transformed = (jacobian @ delta.reshape(5, -1)).reshape(delta.shape)
    weighted = transformed * np.sqrt(mass)[None, :, None]
    if not np.isfinite(weighted).all():
        raise ValueError("Nonfinite Jacobian")
    groups = dict(all=_group(scene, mass, indices, weighted))
    negative = (scene < 0.).any(axis=1)
    for key, mask in (("signed", negative), ("nonnegative", ~negative)):
        if mask.any():
            groups[key] = _group(scene[mask], mass[mask], indices[mask], weighted[:, mask])
    return groups


def _summary(rows):
    result = study.aggregate(rows)
    peaks = [item["peak_fraction"] for row in rows for item in row["leverage"] if item]
    trimmed = [row["without_peaks"] for row in rows if row["without_peaks"] is not None]
    return dict(result, failures=study.gates(result), looks=len(rows), samples=sum(r["samples"] for r in rows),
                max_pixel_fraction=max(peaks, default=None),
                without_peaks=study.aggregate(trimmed) if trimmed else None)


def measure(args):
    raw = args.decision.read_bytes()
    decision = json.loads(raw)
    keys = list(dict.fromkeys(["baseline", *decision["preview"]]))
    if decision["format"] != study.FORMAT or len(keys) > 5:
        raise ValueError("Expected frozen JMh shadow-control study")
    result = {key: dict(looks={}, checks={}, groups={}) for key in keys}
    grades = list(sh.frozen()["inputs"])
    looks = ["reset", "mixed", *grades]
    for key in keys:
        model = decision["models"][key]
        if model["looks"].keys() != set(looks) or model["design"] != model["info"]["design"]:
            raise ValueError("Incomplete or mismatched JMh controls")

    for look in looks:
        for key in keys:
            result[key]["looks"][look] = {}
        for validation in (False, True):
            scene, mass, indices, holdout = _read(args, look if look in grades else grades[0], validation)
            masks = {"validation": np.ones(len(scene), bool)} if validation else {"train": ~holdout, "holdout": holdout}
            cache = {}
            for key in keys:
                model = decision["models"][key]
                d = models.design(model["design"])
                v = model["looks"][look]["controls"]
                token = d.key, tuple(sorted(v.items()))
                if token not in cache:
                    cache[token] = _physical(d, v, scene)
                info = model["info"]
                base = {k: x for k, x in info.items() if k not in ("s", "h", "g")}
                jac = study.compensation(info, v) @ study.jacobian(base, v)
                for split, keep in masks.items():
                    result[key]["looks"][look][split] = census(
                        scene[keep], mass[keep], indices[keep], cache[token][:, keep], jac)
    for model in result.values():
        for split in study.SPLITS:
            rows = [item[split] for item in model["looks"].values()]
            model["checks"][split] = _summary([row["all"] for row in rows])
            model["groups"][split] = {name: _summary([row[name] for row in rows if name in row])
                                      for name in ("signed", "nonnegative") if any(name in row for row in rows)}
    return dict(format="jmh-shadow-census-v1", decision_sha256=sha256(raw).hexdigest(),
                controls=list(trio.AXES), models=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("chart", "validation", "profile", "primary-grades", "validation-grades", "output-dir", "decision"):
        parser.add_argument("--" + field, type=Path, required=True)
    opts = parser.parse_args()
    run.save(opts.output_dir, measure(opts))
