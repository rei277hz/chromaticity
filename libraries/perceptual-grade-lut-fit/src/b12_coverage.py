"""Inverse-first AP1 coverage and fixed-setting Output ablations for B12."""
import argparse
from functools import partial
import math
import os
from pathlib import Path
from statistics import fmean

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from . import alt_order_knots, alt_order_run as run, b02_model, b10_model, b12_model, chart
from . import control_model, f9_replay, linear, optimizer, warp_checks, xyz
from .a02_highlights import ROUNDTRIP_TOLERANCE


BASE = "B10-008"
VARIANTS = ("original", "no_rgb", "relocated", "bypass")
ABSOLUTE, RELATIVE = 3.e-5, 1.e-4


def _cube(axis):
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)


def probes(scene):
    # Match Blender's lut.axis and CPU bake vertex order exactly, blue varying fastest.
    axis = .01 * np.expm1(np.linspace(0., math.log1p(1024. / .01), 65))
    axis[0], axis[-1] = 0., 1024.
    # The CPU baker stores coordinates in float32 before its FP64 evaluation.
    axis = axis.astype(np.float32).astype(np.float64)
    hdr = np.array([.0001, .125, 1., 16., 1024.])
    draws = qmc.Sobol(6, scramble=True, seed=12).random_base2(12)
    synthetic = np.where(draws[:, :3] < .5, -1., 1.) * np.exp2(30. * draws[:, 3:] - 20.)
    return dict(chart=scene, signed=_cube(np.r_[-hdr[::-1], 0., hdr]), synthetic=synthetic, cube=_cube(axis))


def _programs(design):
    """Use the actual open graph in each direction, omitting all node Output controls."""
    model = b12_model if isinstance(design, b12_model.Design) else b10_model
    if model is b10_model and (not design.order.endswith("CE") or design.compression_id != "base"):
        raise ValueError("Expected the B10 soft shoulder immediately before Exposure")

    @jax.jit
    def inverse(theta, targets):
        unreachable = jnp.zeros(len(targets), dtype=bool)
        if model is b10_model:
            # The soft shoulder explicitly emits NaN on or beyond its asymptote.
            # Inspect that stage at the inverse input, after undoing Exposure.
            knots = alt_order_knots.knots(design.locations)
            effective = model.settings(theta, knots, design)
            exposed = b02_model.advance("E", effective, chart.enter(targets), knots, design, inverse=True)
            expanded = b02_model.advance("C", effective, exposed, knots, design, inverse=True)
            unreachable = jnp.isfinite(exposed).all(axis=1) & ~jnp.isfinite(expanded).all(axis=1)
        return model.grade(theta, targets, design=design, inverse=True), unreachable

    @jax.jit
    def forward(theta, scene):
        return (model.grade(theta, scene, design=design),)

    return inverse, forward


def errors(targets, reconstructed):
    delta = np.abs(reconstructed - targets)
    bound = np.maximum(ABSOLUTE, RELATIVE * np.max(np.abs(targets), axis=1))
    return delta.max(axis=1) / bound, np.max(delta / (1. + np.abs(targets)), axis=1)


def roundtrip(programs, theta, targets, partner=None):
    """Invert arbitrary targets first, optionally through the mixed stack [B⁻¹, A]."""
    inverse, forward = programs
    unreachable = np.zeros(len(targets), bool)
    invalid = np.zeros(len(targets), bool)

    def step(fn, settings, rows):
        values, *flags = warp_checks._blocks(partial(fn, settings), rows)
        if flags:
            unreachable[:] |= flags[0] & ~invalid
        invalid[:] |= ~np.isfinite(values).all(axis=1) | unreachable
        # Quarantine failed lanes before subsequent stages. Every failed target
        # stays in the denominator, even if its substitute later maps to black.
        return np.where(invalid[:, None], 0., values)

    result = step(inverse, theta, targets)
    if partner is not None:
        middle = step(forward, partner, result)
        result = step(inverse, partner, middle)
    ratio, strict = errors(targets, step(forward, theta, result))
    return unreachable, invalid, ratio, strict


def _verdict(total, unreachable, nonfinite, residual_failures, strict_failures, max_error, strict_max_error):
    failures = unreachable + nonfinite + residual_failures
    return dict(total=total, unreachable=unreachable, nonfinite=nonfinite, residual_failures=residual_failures,
                failures=failures, strict_failures=strict_failures, passed=failures == 0,
                strict_passed=strict_failures == 0, max_error=max_error, strict_max_error=strict_max_error)


def stats(targets, unreachable, invalid, ratio, strict):
    invalid = invalid | unreachable | ~np.isfinite(ratio) | ~np.isfinite(strict)
    failed = ~invalid & (ratio > 1.)
    finite = ~invalid
    row = _verdict(len(targets), int(unreachable.sum()), int((invalid & ~unreachable).sum()), int(failed.sum()),
                   int((invalid | (strict > ROUNDTRIP_TOLERANCE)).sum()),
                   float(ratio[finite].max()) if finite.any() else None,
                   float(strict[finite].max()) if finite.any() else None)
    for name, mask in (("unreachable", unreachable), ("nonfinite", invalid & ~unreachable), ("residual", failed)):
        if mask.any():
            i = int(np.argmax(np.where(mask, ratio, -1.))) if name == "residual" else int(np.argmax(mask))
            row[name + "_example"] = dict(index=i, target=targets[i].tolist())
    return row


def _combine(rows):
    counts = ("total", "unreachable", "nonfinite", "residual_failures", "strict_failures")
    maxima = ("max_error", "strict_max_error")
    return _verdict(*(sum(row[key] for row in rows) for key in counts),
                    *(max((row[key] for row in rows if row[key] is not None), default=None) for key in maxima))


def coverage(design, settings, groups):
    """Every grade sees the same targets and a different partner for its weighting."""
    programs = _programs(design)
    names = sorted({grade for grade, _ in settings})
    targets = np.vstack(list(groups.values()))
    mixed = np.vstack((groups["signed"], groups["synthetic"]))
    pairs = []
    for grade, partner in zip(names, names[1:] + names[:1], strict=True):
        for weight in run.OBJECTIVES:
            mode, theta = settings[grade, weight]
            checks = roundtrip(programs, theta, targets)
            parts, i = {}, 0
            for key, samples in groups.items():
                parts[key] = stats(samples, *(a[i:i + len(samples)] for a in checks))
                i += len(samples)
            parts["mixed"] = stats(mixed, *roundtrip(programs, theta, mixed, settings[partner, weight][1]))
            pairs.append(dict(grade=grade, weight=weight, mode=mode, partner=partner, groups=parts))
    totals = {key: _combine([p["groups"][key] for p in pairs]) for key in (*groups, "mixed")}
    return dict(groups=totals, pairs=pairs, tolerance=1., absolute=ABSOLUTE, relative=RELATIVE,
                strict_tolerance=ROUNDTRIP_TOLERANCE, passed=all(s["passed"] for s in totals.values()),
                strict_passed=all(s["strict_passed"] for s in totals.values()))


def _ablation_program(design):
    moved = b12_model.Design.read(design.fields())

    @partial(jax.jit, static_argnames=("mode",))
    def evaluate(theta, scene, mode):
        # Decode only once with B10's original active mask. No clipping or
        # score-domain transform may contaminate the signed AP1 measurements.
        no_rgb = b10_model.grade(theta, scene, design=design)
        bypass = b12_model.grade(theta, scene, design=moved)
        original = b10_model.grade(theta, scene, design=design, display=True) if mode == "aces" else no_rgb
        relocated = b12_model.grade(theta, scene, design=moved, display=True) if mode == "aces" else bypass
        return tuple((rgb, control_model.score_rgb(rgb, mode)[1]) for rgb in (original, no_rgb, relocated, bypass))

    return evaluate


def _summary(pairs):
    return dict(fit=fmean(p["fit"] for p in pairs), holdout=fmean(p["holdout"] for p in pairs),
                photo=fmean(p["holdout"] for p in pairs if p["weight"] == "photo"),
                worst=max(p["holdout"] for p in pairs), negative=sum(p["negative"] for p in pairs),
                total=sum(p["total"] for p in pairs), minimum=min(p["minimum"] for p in pairs))


def ablation(design, settings, source, grades, row):
    if row["code"] != BASE or tuple(row["budget"]) != (4, 200):
        raise ValueError("Ablation requires the archived B10-008 settings")
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    evaluate = _ablation_program(design)
    results = {name: [] for name in VARIANTS}
    for (grade, weight), (mode, theta) in settings.items():
        kind, target, keep, weights = grades[grade]
        if kind != mode:
            raise ValueError("Mismatched ablation grade")
        reference = row["targets"][grade]["values"][weight]
        for name, (rgb, coords) in zip(VARIANTS, evaluate(theta, scene, mode), strict=True):
            values = np.asarray(rgb)[keep]
            delta = np.asarray(coords)[keep] - target
            if not np.isfinite(values).all() or not np.isfinite(delta).all():
                raise FloatingPointError(f"Nonfinite ablation {grade}/{weight}/{name}")
            pair = dict(grade=grade, weight=weight, mode=mode, total=len(values), minimum=float(values.min()),
                        negative=int(np.any(values < 0., axis=1).sum()))
            for part, half in zip(("fit", "holdout"), source.halves(), strict=True):
                loss = optimizer.replay_loss(delta[half[keep]], weights[weight][keep & half])
                prior = reference[part][weight]["loss"]
                if name == "original" and not math.isclose(loss, prior, rel_tol=1.e-6, abs_tol=1.e-9):
                    raise ValueError(f"Ablation could not reproduce {grade}/{weight}/{part}")
                pair[part + "_loss"] = loss
                pair[part] = 100. * (loss / prior - 1.)
            results[name].append(pair)
    variants = {}
    for name, pairs in results.items():
        domains = {mode: _summary([p for p in pairs if p["mode"] == mode]) for mode in ("aces", "xyz")}
        variants[name] = dict(**_summary(pairs), domains=domains, pairs=pairs)
    return dict(variants=variants)


def _settings(row, source):
    model = b10_model if row["code"] == BASE else b12_model
    design = model.Design.read(row["design"])
    if (source.size != 256 or row["chart"] != source.digest or row["code"] != design.key
            or sorted(t["mode"] for t in row["targets"].values()) != ["aces"] * 7 + ["xyz"] * 2):
        raise ValueError("Expected matching B10/B12 replay and 256 chart")
    settings = {}
    for name, target in row["targets"].items():
        mode = target["mode"]
        if set(target["values"]) != set(run.OBJECTIVES):
            raise ValueError("Missing B12 replay objectives")
        for weight in run.OBJECTIVES:
            unit = np.asarray(target["values"][weight]["unit"])
            if (unit.shape != design.origin.shape or not np.all((0. <= unit) & (unit <= 1.))
                    or not design.certified(design.warp_values(unit))):
                raise ValueError("Invalid frozen B12 settings")
            settings[name, weight] = mode, model.decode(unit, design.mask(mode), design)
    return design, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("row", "chart", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("index", "lanes"):
        parser.add_argument("--" + key, type=int, required=True)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--input", nargs=3, action="append")
    args = parser.parse_args()
    run.pin(args.index, args.lanes)
    source, row = xyz.load_chart(args.chart), run.read(args.row)
    design, settings = _settings(row, source)
    if args.ablation:
        result = ablation(design, settings, source, f9_replay._grades(args, source), row)
    else:
        result = coverage(design, settings, probes(source.pixels @ linear.XYZ_D65_TO_AP1.T))
    run.save(args.output_dir, dict(code=row["code"], budget=row["budget"], chart=source.digest, **result))


if __name__ == "__main__":
    main()
