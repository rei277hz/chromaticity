"""Separate B09 range and fade changes from optimizer effects on frozen S3 fits."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from . import alt_order_run as run, b08_model, b09_model as model, b09_screen, b09_starts
from . import f9_replay, linear, optimizer, xyz


_SPLITS = ("train", "holdout", "full")


def variants(prior):
    """Keep the original S3 landmark values except for the explicit B09-004 comparison."""
    rows = b09_screen.singles(prior)
    designs = {"S3": prior}
    for row in rows[1:4]:
        d = model.Design.read(row["design"])
        designs[f"{d.source_floor:g}".removeprefix("0")] = d
    designs["B09-004"] = model.Design.read(rows[4]["design"])
    designs["expanded"] = replace(designs[".00125"], seed=999, expanded_ranges=b09_screen.RANGES)
    if (designs["B09-004"].key != "B09-004" or rows[4]["group"] != "minimal"
            or any(d.locations != prior.locations or d.geometry_values != prior.geometry_values
                   or (name != "B09-004" and d.saturation != prior.saturation) for name, d in designs.items())):
        raise ValueError("Unexpected change to the B09 transport geometry")
    return designs


def _evaluate(design, z, mode, scene, target, keep, weights, train):
    if not (np.all((0. <= z) & (z <= 1.)) and design.certified(design.warp_values(z))):
        raise ValueError(f"Uncertified transport to {design.key}")
    mask = design.mask(mode)
    theta = model.decode(z, mask, design)
    settings = model.physical(theta, design)[mask]
    pixels, coords = map(np.asarray, model.render(theta, scene, mode=mode, design=design))
    error = coords[keep] - target
    # The profile normalizes each half separately. Both halves contribute
    # equal mass to the pooled score regardless of their retained row counts.
    loss = dict(train=optimizer.replay_loss(error[train], weights[train]),
                holdout=optimizer.replay_loss(error[~train], weights[~train]),
                full=optimizer.replay_loss(error, weights))
    if not (np.isfinite(settings).all() and np.isfinite(pixels).all() and all(0. < v < np.inf for v in loss.values())):
        raise ValueError(f"Invalid B09 transport result for {design.key}")
    return settings, pixels, loss


def _compare(name, grade, weight, controls, original, result):
    settings, pixels, loss = result
    values, image, base = original
    delta = abs(settings - values)
    i = int(delta.argmax())
    difference = abs(pixels - image)
    j, c = np.unravel_index(difference.argmax(), difference.shape)
    change = {k: 100. * (loss[k] / base[k] - 1.) for k in _SPLITS}
    if not np.allclose(settings, values, atol=1.e-10, rtol=1.e-12):
        raise ValueError(f"{name} moved {controls[i]} by {delta[i]} for {grade} / {weight}")
    if name != "B09-004" and (not np.allclose(pixels, image, atol=1.e-9, rtol=1.e-8)
                              or max(map(abs, change.values())) > 1.e-5):
        raise ValueError(f"{name} changed S3 pixels by up to {difference[j, c]} for {grade} / {weight}: {change}")
    return dict(grade=grade, weight=weight, loss=loss, change_pct=change,
                max_control=dict(name=controls[i], abs=float(delta[i])),
                max_pixel=dict(index=int(j), channel="XYZ"[c], abs=float(difference[j, c])))


def _summary(design, pairs):
    def largest(key):
        p = max(pairs, key=lambda row: row[key]["abs"])
        return dict(grade=p["grade"], weight=p["weight"], **p[key])

    p = max(pairs, key=lambda row: row["change_pct"]["holdout"])
    worst = dict(grade=p["grade"], weight=p["weight"], change_pct=p["change_pct"]["holdout"])
    return dict(design=design.fields(), pairs=pairs, worst=worst,
                mean_pct={k: fmean(row["change_pct"][k] for row in pairs) for k in _SPLITS},
                max_control=largest("max_control"), max_pixel=largest("max_pixel"))


def compare(args, reference):
    prior = b08_model.Design.read(reference["design"])
    source = xyz.load_chart(args.chart)
    grades = f9_replay._grades(args, source)
    if (prior.key != b09_starts.S3 or reference["code"] != prior.key
            or tuple(reference["budget"]) not in (model.budget(2), model.budget(4))
            or reference["chart"] != source.digest or reference["targets"].keys() != grades.keys()):
        raise ValueError("Mismatched S3 transport reference")
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    designs = variants(prior)
    pairs = {k: [] for k in designs}
    for grade, (mode, target, keep, weights) in grades.items():
        row = reference["targets"][grade]
        if row["mode"] != mode or set(row["values"]) != set(run.OBJECTIVES):
            raise ValueError(f"Mismatched S3 transport grade {grade}")
        controls = [prior.names()[i] for i in np.flatnonzero(prior.mask(mode))]
        for weight, fit in row["values"].items():
            unit = np.asarray(fit["unit"])
            data = mode, scene, target, keep, weights[weight][keep], ~source.holdout[keep]
            original = _evaluate(prior, unit, *data)
            saved = np.array([fit["settings"][key] for key in controls])
            if (not np.allclose(original[0], saved, atol=1.e-10, rtol=1.e-12)
                    or not np.isclose(original[2]["train"], fit["loss"], atol=1.e-9, rtol=1.e-6)
                    or not np.isclose(original[2]["holdout"], fit["holdout"][weight]["loss"], atol=1.e-9, rtol=1.e-6)):
                raise ValueError(f"Cannot reproduce frozen S3 fit for {grade} / {weight}")
            for name, design in designs.items():
                result = original if name == "S3" else _evaluate(design, design.from_s3(unit, mode, prior), *data)
                pairs[name].append(_compare(name, grade, weight, controls, original, result))
    return dict(reference=prior.key, chart=source.digest, budget=reference["budget"],
                variants={k: _summary(d, pairs[k]) for k, d in designs.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "references", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    args = parser.parse_args()
    reference = run.read(args.references / "0.json")
    run.pin(int(reference["budget"][0] == 4), 2)
    run.save(args.output_dir, compare(args, reference))


if __name__ == "__main__":
    main()
