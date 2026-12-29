"""Replay frozen B13 fits on both chart halves and independent validation colors."""
import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import numpy as np

from . import alt_order_run as run, b06_audit, b09_audit, b12_model, b13_fit, b13_model as model
from . import chart_fit, chart_weights, control_landmarks, control_model, control_toning
from . import f9_model, f9_replay, linear, optimizer, xyz


PARTS = ("fit", "holdout", "validation")
EPS = 1.e-6


def name(design, i):
    key = design.names()[i]
    if key.endswith("_nits"):
        return key[:-5] + "_ev"
    if key.endswith("_color"):
        return key[:-6] + "_saturation"
    return key


def physical(design, theta, mode):
    values = f9_model.physical(theta, design)
    values[7:9] = (.5 * (values[7] + values[8]), values[7] - values[8])
    values[9:12] = np.log2(values[9:12] / design.reset[9:12])
    grade = {name(design, i): float(values[i]) for i in np.flatnonzero(design.mask("xyz"))}
    output = None
    if mode == "aces":
        output = {name(design, i): float(values[i]) for i in model.OUTPUT}
        b12_model.CapacityOutputSettings(**output)
    return grade, output


def travel(design, mode, z, theta):
    """Independent remaining position, respecting each coupled physical range."""
    def edit(d, unit, i, value):
        if i == 1:
            return b09_audit._edit(d, unit, i, value)
        p = unit.copy()
        p[i] = value
        return p

    room = b06_audit._travel(design, z, edit=edit, mode=mode)
    if hasattr(design, "travel"):
        room[9:12] = design.travel(theta)
    elif design.mask(mode)[9]:
        # Only splines with a Shadows source have a conditional Midtones floor.
        low, high = design.ev_limits
        ev = np.log2(theta[9:12] / design.reset[9:12])
        shared = np.asarray(design.shared_nits)
        mids = control_landmarks.neutral(shared[:, 1] * np.exp2(ev[1]))
        ceiling = np.log2(control_toning.nits(mids - .1) / shared[:, 0]).min()
        floor = float(model.mid_floor(shared, ev[0]))
        room[9, 1] = (min(ceiling, high[0]) - ev[0]) / (high[0] - low[0])
        room[10] = np.array([ev[1] - max(floor, low[1]), high[1] - ev[1]]) / (high[1] - low[1])
    strength, knee, limit, transition, density = model.OUTPUT
    gap = max(0., theta[limit] - theta[knee] - model._GAP)
    room[knee] = theta[knee] / 2., gap / 2.
    room[limit] = gap / 2., (2. - theta[limit]) / 2.
    result = {}
    for i in np.flatnonzero(design.mask(mode)):
        distance = np.maximum(0., room[i])
        status = "interior"
        if i in model.OUTPUT[1:] and theta[strength] == 0.:
            status = "inactive"
        elif i == f9_model._PROTECTION and np.all(theta[f9_model._ANCHORS[:, 0]] == 0.):
            status = "inactive"
        elif distance.min() <= EPS:
            status = ("default" if abs(z[i] - design.origin[i]) <= EPS and i != transition
                      else "endpoint")
        elif distance.min() <= .05:
            status = "near"
        result[name(design, i)] = dict(room=distance.tolist(), status=status)
    return result


@partial(jax.jit, static_argnames=("design", "mode", "backend"))
def _render(theta, scene, design, mode, backend):
    rgb = backend.grade(theta, scene, design=design, display=mode == "aces")
    return rgb, control_model.score_rgb(rgb, mode)[1]


@partial(jax.jit, static_argnames=("design", "backend"))
def _roundtrip(theta, scene, design, backend):
    opened = backend.grade(theta, scene, design=design)
    return backend.grade(theta, opened, design=design, inverse=True)


def _predict(design, mode, theta, scene, backend):
    rgb, coords = _render(theta, scene, design, mode, backend)
    if not (np.isfinite(rgb).all() and np.isfinite(coords).all()):
        raise ValueError("Nonfinite frozen Grade")
    return np.asarray(rgb), np.asarray(coords)


def _replay(d, fit, training, valid, scene, external, source, backend, *, physical_controls=physical):
    grade, weight, mode = fit["grade"], fit["weight"], fit["mode"]
    z = np.asarray(fit["unit"])
    if not (np.all((0. <= z) & (z <= 1.)) and d.certified(d.warp_values(z))):
        raise ValueError(f"Uncertified settings in {d.key} replay")
    theta = np.asarray(backend.decode(z, d.mask(mode), d))
    controls, output = physical_controls(d, theta, mode)
    limits = travel(d, mode, z, theta)
    reference_mode, target, keep, weights = training
    if reference_mode != mode:
        raise ValueError("Training mode changed")
    rgb, coords = _predict(d, mode, theta, scene, backend)
    error = coords[keep] - target
    scores = {k: optimizer.replay_loss(error[half[keep]], weights[weight][keep & half])
              for k, half in zip(PARTS[:2], source.halves(), strict=True)}
    if not np.isclose(scores["fit"], fit["loss"], rtol=1.e-6, atol=1.e-9):
        raise ValueError(f"Training replay mismatch for {d.key} / {grade} / {weight}")
    target, retained, photo = valid
    _, independent = _predict(d, mode, theta, external, backend)
    scores["validation"] = optimizer.replay_loss(independent[retained] - target,
                                                photo if weight == "photo" else None)
    recovered = np.asarray(_roundtrip(theta, scene, d, backend))
    error = np.abs(recovered - scene).max(axis=1)
    ratio = error / np.maximum(3.e-5, 1.e-4 * np.abs(scene).max(axis=1))
    if not np.isfinite(ratio).all():
        raise ValueError(f"Nonfinite {d.key} roundtrip")
    starts = []
    for s in fit["starts"]:
        start = {key: s[key] for key in ("start", "iterations", "loss", "objective", "penalty_cost", "stop")}
        initial = np.asarray(backend.decode(np.asarray(s["initial_unit"]), d.mask(mode), d))
        start["initial_ev"] = np.log2(initial[10:12] / d.reset[10:12]).tolist()
        if d.mask(mode)[9]:
            start["initial_low_ev"] = float(np.log2(initial[9] / d.reset[9]))
        starts.append(start)
    return dict(grade=grade, mode=mode, weight=weight, **scores, grade_controls=controls,
                output=output, travel=limits, start=fit["start"], starts=starts,
                roundtrip_max_ratio=float(ratio.max()), roundtrip_failures=int((ratio > 1.).sum()),
                retained=int(keep.sum()), negative=int((rgb[keep] < 0.).any(axis=1).sum()),
                minimum=float(rgb[keep].min()))


def _summary(rows):
    def counts(status):
        return dict(Counter(key for row in rows for key, value in row["travel"].items()
                            if value["status"] == status))

    return dict(count=len(rows), **{part: fmean(r[part] for r in rows) for part in PARTS},
                negative=sum(r["negative"] for r in rows), retained=sum(r["retained"] for r in rows),
                minimum=min(r["minimum"] for r in rows), roundtrip_failures=sum(r["roundtrip_failures"] for r in rows),
                roundtrip_max_ratio=max(r["roundtrip_max_ratio"] for r in rows),
                endpoints=counts("endpoint"), defaults=counts("default"), near=counts("near"),
                inactive=counts("inactive"))


def replay(args, *, backend=model, fits=b13_fit, common_start=None):
    run.pin(list(backend.FAMILIES).index(args.variant), 4)
    source = xyz.load_chart(args.chart)
    external = xyz.load_chart(args.validation)
    if source.digest == external.digest or external.size != 512:
        raise ValueError("Expected separate 256 and 512 charts")
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    independent = external.pixels @ linear.XYZ_D65_TO_AP1.T
    training = f9_replay._grades(args, source)
    photo, _ = chart_weights.load_profile(args.validation_profile, external)
    validation, digests = {}, {}
    for grade, (mode, *_) in training.items():
        path = args.validation_grades / (grade + ".exr")
        digests[grade] = sha256(path.read_bytes()).hexdigest()
        pixels = xyz.read_image(path, external.size)
        keep = run.alt_dataset.rec709_mask(pixels) if mode == "aces" else np.ones(len(pixels), bool)
        weights = chart_weights._normalize(photo * keep, external)
        validation[grade] = chart_fit.target_coordinates(pixels[keep], mode), keep, weights[keep]
    arms = {}
    for arm, path in (("free", args.free), ("fixed", args.fixed)):
        fixed = arm == "fixed"
        fit = run.read(path)
        d, row = fits.design_for(args.placements, args.variant, fixed)
        expected = {(g, w) for g, (m, *_) in training.items() if not fixed or m == "aces"
                    for w in run.OBJECTIVES}
        if (fit["fixed"] != fixed or fit["chart"] != source.digest or fit["design"] != row["design"]
                or fit["variant"] != row["variant"] or fit["weight"] != fits.WEIGHT
                or fit.get("shadow_j") != row.get("shadow_j")
                or not np.array_equal(fit["shared_nits"], d.shared_nits)
                or tuple(fit["budget"]) != fits.BUDGET or len(fit["pairs"]) != len(expected)
                or {(p["grade"], p["weight"]) for p in fit["pairs"]} != expected):
            raise ValueError(f"Mismatched {d.key} fit and replay")
        pairs = [_replay(d, p, training[p["grade"]], validation[p["grade"]], scene, independent, source, backend)
                 for p in fit["pairs"]]
        arms[arm] = dict(pairs=pairs, summary=_summary(pairs))
        if common_start is not None:
            # Score a preselected run of the same optimizer, without re-selecting
            # winners after looking at either held-out chart.
            common = []
            for p, selected in zip(fit["pairs"], pairs, strict=True):
                start, = [s for s in p["starts"] if s["start"] == common_start]
                result = selected
                if p["start"] != common_start:
                    candidate = dict(p, unit=start["best_unit"], start=common_start, loss=start["loss"])
                    result = _replay(d, candidate, training[p["grade"]], validation[p["grade"]],
                                     scene, independent, source, backend)
                common.append({k: result[k] for k in ("grade", "mode", "weight", *PARTS)})
            arms[arm]["common"] = common
    return dict(**row, **arms, shared_nits=d.shared_nits, validation_chart=external.digest,
                validation_grades=digests, budget=fits.BUDGET)


def _compare(rows, ref):
    changes = []
    reference = {(r["grade"], r["weight"]): r for r in ref}
    for r in rows:
        g, w = r["grade"], r["weight"]
        other = reference[g, w]
        changes.append(dict(grade=g, weight=w, mode=r["mode"],
                            **{p: 100. * (r[p] / other[p] - 1.) for p in PARTS}))

    def summary(group):
        return dict(count=len(group), **{p: fmean(r[p] for r in group) for p in PARTS},
                    wins=sum(r["holdout"] < 0. for r in group),
                    validation_wins=sum(r["validation"] < 0. for r in group),
                    worst=max(group, key=lambda r: r["holdout"]))

    return dict(**summary(changes), pairs=changes,
                **{key: summary([r for r in changes if key in (r["weight"], r["mode"])])
                   for key in (*run.OBJECTIVES, "aces", "xyz")
                   if any(key in (r["weight"], r["mode"]) for r in changes)})


def collect(paths):
    records = [run.read(p) for p in paths]
    first = records[0]
    if (sorted(r["variant"] for r in records) != sorted(model.FAMILIES)
            or any(r[k] != first[k] for r in records[1:] for k in
                   ("chart", "validation_chart", "validation_grades", "shared_nits", "budget"))):
        raise ValueError("Mismatched B13 results")
    models = {row["code"]: row for row in records}
    for item in models.values():
        for arm in ("free", "fixed"):
            item[arm]["vs_t12"] = _compare(item[arm]["pairs"], models["B13-T12"][arm]["pairs"])
        item["fixed"]["vs_free"] = _compare(item["fixed"]["pairs"], item["free"]["pairs"])
    return dict(models=models, chart=first["chart"], validation_chart=first["validation_chart"],
                ev_limits=np.column_stack(model.limits(first["shared_nits"])).tolist(),
                shared_nits=first["shared_nits"], budget=first["budget"], penalty=b13_fit.WEIGHT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "placements", "output-dir", "validation", "validation-grades",
                "validation-profile", "free", "fixed"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--input", nargs=3, action="append")
    parser.add_argument("--variant", choices=model.FAMILIES)
    parser.add_argument("--row", type=Path, action="append")
    args = parser.parse_args()
    run.save(args.output_dir, collect(args.row) if args.row else replay(args))


if __name__ == "__main__":
    main()
