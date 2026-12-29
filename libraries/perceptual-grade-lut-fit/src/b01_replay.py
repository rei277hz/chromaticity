"""Replay the frozen B01 fits and the original A02_1000 winners on identical inputs."""
from dataclasses import replace
from functools import partial
from math import isclose

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_diagnostics, alt_order_knots, alt_order_report, alt_order_run as run
from . import alt_tone, alt_tone_checks, b01_model, b01_tone, balance_checks, control_appearance
from . import f9_checks, f9_fit, f9_model, f9_replay, f9_search, linear, optimizer, warp_checks, warp_replay, xyz
from .a02_highlights import A02_1000, CODE as REFERENCE, ROUNDTRIP_TOLERANCE


FIXED = b01_model.FIXED_CODE
CONTINUOUS = b01_model.CONTINUOUS_CODE
CODES = (REFERENCE, FIXED, CONTINUOUS)
BUDGET = f9_fit.BUDGET["final"]
_prepare = jax.jit(b01_tone.prepare)


def designs(selection):
    entry, = selection["next"]
    candidate = f9_model.Design.read(entry["design"])
    if (entry["code"] != CONTINUOUS or candidate != replace(b01_model.FIXED, locations=candidate.locations)
            or list(candidate.locations) != selection["winner"]["locations"]):
        raise ValueError("The B01 fit must retain the ten selected continuous constants")
    return {REFERENCE: A02_1000, FIXED: b01_model.FIXED, CONTINUOUS: candidate}


@jax.jit
def _tone_probes(theta, target, prepared):
    source = alt_tone.landmarks_j((), theta)[1]
    edges = b01_tone.edges(prepared)
    # Probe actual signed rays including black, the peak and the linear tail.
    tail = b01_tone.remap(edges[-1], prepared, inverse=True)
    x = jnp.array([0., source[-1], tail, 2. * tail])
    desired = jnp.array([0., target[-1], edges[-1], 2. * edges[-1]])
    j = jnp.r_[x, -x]
    points = jnp.zeros((len(j), 3)).at[:, 0].set(j)
    mapped = b01_tone.apply(theta, points, prepared)[:, 0]
    expected = jnp.r_[desired, -desired]
    endpoints = jnp.max(jnp.abs(mapped - expected) / (1. + jnp.abs(expected)))
    y = jnp.linspace(edges[:-1], edges[1:], 513, endpoint=False, axis=1).ravel()
    h = b01_tone.remap(y, prepared, inverse=True)
    restored, slope = jax.jvp(lambda v: b01_tone.remap(v, prepared), (h,), (jnp.ones_like(h),))
    inverse = jnp.max(jnp.abs(restored - y) / (1. + y))
    elasticity = slope[1:] * h[1:] / restored[1:]
    signed = (elasticity**2 - 1.) / (elasticity**2 + 1.)
    follow = jnp.max(jnp.abs(signed - b01_tone.amount(y[1:], prepared)))
    return endpoints, inverse, slope.min(), follow


def _verify_tone(theta, target, prepared, record):
    endpoints, inverse, slope, follow = map(float, _tone_probes(theta, target, prepared))
    edges = np.asarray(b01_tone.edges(prepared))
    a, b, c, d = np.asarray(b01_tone.coefficients(prepared)).T
    h = np.diff(edges)
    right = a + b + c + d
    hull = np.stack((a, a + b / 3., a + (2. * b + c) / 3., right))
    continuous = (np.allclose(right, np.r_[a[1:], 0.], atol=1.e-10, rtol=0.)
                  and np.allclose((b+2.*c+3.*d) / h, np.r_[b[1:] / h[1:], 0.], atol=1.e-10, rtol=0.))
    profile = bool(continuous and np.all(d[:-1] == 0.) and a[0] == 0. and np.all(np.abs(hull) < 1.)
                   and np.array_equal(edges[:-1], target) and 0. < h[-1] <= .25 * edges[-2] + 1.e-10)
    record.update(single_bend_profile=profile, max_endpoint_error=endpoints, max_inverse_error=inverse,
                  min_slope=slope, max_follow_error=follow)
    record["passed"] &= bool(profile and np.isfinite([endpoints, inverse, slope, follow]).all()
                             and endpoints <= 1.e-8 and inverse <= ROUNDTRIP_TOLERANCE
                             and slope > 0. and follow <= 1.e-6)


def screen(design, theta, scene, mode, weights):
    """Match A02 stage probes, allowing the three soft targets and a paired numerical inverse."""
    theta = jnp.asarray(theta)
    knots = alt_order_knots.knots(design.locations)
    prepared = _prepare(theta, knots[0])
    forward, backward, stage = warp_checks._programs(design, b01_model)

    def roundtrip(rows):
        rgb = forward(theta, rows, prepared)
        return rgb, warp_checks._error(backward(theta, rgb, prepared), rows)

    count = len(scene)
    rgb, error = warp_checks._blocks(roundtrip, scene)
    summarize = partial(warp_checks._summary, tolerance=ROUNDTRIP_TOLERANCE)
    screens = {"open_roundtrip": dict(summarize(scene, count, error), inverse="paired Hermite lookup")}
    points, = warp_checks._blocks(lambda rows: (warp_checks._ENTER(theta, rows),), scene)
    effective = f9_model.settings(theta, knots, design)
    for token in design.order:
        rows = np.vstack((points, balance_checks._stress(token, design, effective)))
        moved, errors, drift = warp_checks._blocks(lambda block: stage(token, effective, block, prepared), rows)
        failed = ~np.isfinite(drift) | (drift > 1.e-10)
        if token != "B":
            failed |= np.sign(rows[:, 0]) != np.sign(moved[:, 0])
        record = summarize(rows, count, errors, extra=failed)
        if token in "XE":
            record["max_ray_error" if token == "E" else "max_brightness_error"] = float(drift.max())
        if token == "B":
            f9_checks._verify_black(design, effective, record)
        if token == "T":
            _verify_tone(theta, knots[0], prepared, record)
        screens[warp_checks._NAMES[token]] = record
        points = moved[:count]
    f9_checks._verify_warp(design, theta, screens)
    if mode == "aces":
        screens["output"] = warp_checks._display(design, theta, rgb, options=design.output)
    balance_checks.hue_diagnostics(design, theta, screens)
    return {name: alt_diagnostics._safe(result, {})[0] for name, result in screens.items()}


def _levels(edges):
    t = .5 - .5 * jnp.cos(jnp.linspace(0., jnp.pi, 96, endpoint=False))
    return jnp.r_[(edges[:-1, None] + jnp.diff(edges)[:, None] * t).ravel(), edges[-1]]


@partial(jax.jit, static_argnames=("baseline",))
def _series(theta, target, baseline):
    if baseline:
        params = f9_model._spline(theta, target, 1.)
        source, _, rates, slopes = params
        y = _levels(jnp.r_[target, 1.25 * target[-1]])
        x = alt_tone_checks._undo_rational(y, source, target, slopes)
        x = jnp.where(y > target[-1], source[-1] + (y - target[-1]) / rates[-1], x)
        _, tangent = jax.jvp(lambda h: f9_model._evaluate(h, *params), (x,), (x,))
        e = jnp.where(y == 0., 1., tangent / jnp.where(y == 0., 1., y))
        amount = (e**2 - 1.) / (e**2 + 1.)
        actual = target
    else:
        source = alt_tone.landmarks_j((), theta)[1]
        prepared = b01_tone.prepare(theta, target)
        y = _levels(b01_tone.edges(prepared))
        x = b01_tone.remap(y, prepared, inverse=True)
        amount = b01_tone.amount(y, prepared)
        actual = b01_tone.remap(source, prepared)
    return dict(input=x, output=y, response=amount, stops=theta[control_appearance.FOLLOW] * amount,
                source=source, actual=actual, target=target)


def curves(design, theta):
    target = alt_order_knots.knots(design.locations)[0]
    return {k: v.tolist() for k, v in _series(theta, target, design == A02_1000).items()}


def _check_archive(archive, result):
    if (archive["entry"] != dict(code=REFERENCE, design=A02_1000.fields()) or archive["phase"] != "final"
            or result["chart"] != archive["chart"] or result["validation_chart"] != archive["validation"]
            or result["targets"].keys() != archive["targets"].keys()):
        raise ValueError("Expected the frozen A02_1000 experiment on the same charts")
    for grade, row in result["targets"].items():
        old = archive["targets"][grade]
        if any(old[k] != row[k] for k in ("mode", "validation_sha256", "validation_retained")):
            raise ValueError(f"Changed validation return for {grade}")
        for objective, fit in row["values"].items():
            original = old["orders"][REFERENCE][objective]
            for part in ("fit", "holdout", "validation"):
                for scoring in run.OBJECTIVES:
                    if not isclose(fit[part][scoring]["loss"], original[part][scoring]["loss"],
                                   rel_tol=1.e-8, abs_tol=1.e-10):
                        raise ValueError(f"Changed baseline loss for {grade} / {objective} / {part} / {scoring}")


def replay(args, models):
    """Read only completed full-budget fits. Refuse mismatched charts, budgets or frozen layouts."""
    archive = run.read(args.archive)
    source = xyz.load_chart(args.chart)
    grades = f9_replay._grades(args, source)
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    targets = {}
    for code, design in models.items():
        baseline = code == REFERENCE
        model = f9_model if baseline else b01_model
        backend = model.backend(design)
        entries, units, reset = {}, [], {}
        for name, (mode, target, keep, weights) in grades.items():
            if baseline:
                winners = archive["targets"][name]["orders"][code]
                trial = dict(mode=mode, winners=winners)
            else:
                folder = args.fixed if code == FIXED else args.continuous
                trial = f9_search.read_trial(folder, name, mode, design.fields(), BUDGET, source.digest)
                if trial["code"] != code:
                    raise ValueError(f"Wrong B01 trial for {name}")
            if mode not in reset:
                reset[mode] = np.asarray(backend.render(design.reset, scene, mode=mode, design=design)[1])
            error = (reset[mode][keep] - target)[~source.holdout[keep]]
            for w in run.OBJECTIVES:
                fit = trial["winners"][w]
                if (np.shape(fit["unit"]) != design.origin.shape
                        or sorted(s["start"] for s in fit["starts"]) != list(range(BUDGET[0]))
                        or any(not 0 <= s["iterations"] <= BUDGET[1] for s in fit["starts"])):
                    raise ValueError(f"Wrong fit width or budget for {code} / {name} / {w}")
                fit["hits"] = f9_model.hits(design, fit["unit"], mode)
                reset_loss = optimizer.replay_loss(error, weights[w][~source.holdout & keep])
                fit["prefix_loss"] = f9_replay._prefix(fit, reset_loss)
                units.append(fit["unit"])
            entries[name] = trial, target, keep, weights

        result = alt_order_report.replay(
            args, source, design, {}, units, entries, backend=backend, physical=model.physical, curves=curves,
            region_stats=warp_replay.region_stats, screens=f9_checks.screen if baseline else screen)
        if baseline:
            _check_archive(archive, result)
        for name, row in result["targets"].items():
            pair = row.pop("values")
            target = targets.setdefault(name, dict(row, orders={}))
            if any(target[k] != row[k] for k in row):
                raise ValueError(f"Unmatched grade inputs for {name}")
            target["orders"][code] = pair
    return dict(targets=targets, chart=source.digest, validation_chart=archive["validation"])
