"""Shadow reach on the neutral ramp and finite, displayed control separation."""
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import b02_tone, b26_opendrt, f9_model, jmh_control_study as control, jmh_duo_probe as probe
from . import jmh_trio_study as metrics, linear, ok_model, ok_space
from . import pg012_chart as model, pg012_fixtures as fixtures, pg012_spec as spec


def looks(fits):
    return {"reset": ({}, False), "mixed": (fixtures.mixed() | fixtures.OUTPUT, True),
            **{k: (r["controls"], r["mode"] == "aces") for k, r in fits.items()}}


@partial(jax.jit, static_argnames=("d",))
def _spline(d, theta):
    return model.curve(d, theta, jnp.asarray([0., *d.layout[:2], 100., d.layout[2]]))


@partial(jax.jit, static_argnames=("d",))
def _ramp(d, theta):
    spline = _spline(d, theta)
    low = ok_model.neutral(203. * jnp.exp2(jnp.asarray(probe.EXPOSURES)), d.space)
    x = b02_tone.remap(low, spline, model.PG.family, inverse=True)
    middle = spline[0][2]
    return x, jnp.r_[jnp.linspace(0., middle, 1025), jnp.geomspace(middle * 1.e-7, middle, 1025),
                     spline[0][1], jnp.linspace(middle, 100., 257)]


def _black(d, j, level):
    # Nonnegative neutral branch of f9_model.black_j.
    end = model.endpoint(d.black_start, d.layout[7], level)
    t = np.minimum(1., j / end)
    return j + level * (1. - t)**2 / (1. - level * t / end)


def _toe_bounds(d, theta):
    low, high = d.sliders[model.TOE]
    mid = ok_model.neutral(theta[10], d.space)
    nits = float(ok_model.nits(mid - spec.MIN_TONE_GAP, d.space))
    return max(low, math.log2(d.reset[9] / nits)), high


def edits(d, settings):
    """Calibrate the existing 0.1/0.2-stop broad shadow requests offline."""
    theta = model.parameters(d, settings)
    level = settings.get(model.BLACK, 0.)
    toe = settings.get(model.TOE, 0.)
    band, full = map(np.asarray, _ramp(d, theta))

    def evaluate(delta, black, x):
        candidate = theta.copy()
        candidate[9] *= 2.**-delta
        return _black(d, control.tone(x, _spline(d, candidate)), black)

    before = evaluate(0., level, full)
    base = evaluate(0., level, band)
    upper = np.asarray(ok_model.nits(before[-257:], d.space))
    movements, failures, worst_spill, reached = {}, [], 0., {}
    for sign in (-1, 1):
        def amount(delta):
            moved = evaluate(sign * delta, level, band)
            return sign * float(np.mean(np.log2((moved - level) / (base - level))))

        lo, hi = _toe_bounds(d, theta)
        requests, cause, achieved = probe._calibrate(amount, hi - toe if sign > 0 else toe - lo)
        reached[str(sign)] = dict(change=achieved, count=len(requests), cause=cause if len(requests) < 2 else None)
        if len(requests) != 2:
            failures.append(f"Toe reach {sign:+d}")
        room = (d.sliders[model.BLACK][1] - level) if sign > 0 else level
        small = min(1., room * .5)
        previous = 0.
        for size, (delta, actual) in requests.items():
            if actual <= previous:
                failures.append("Toe progression")
            previous = actual
            changes = [(model.TOE, sign * delta, 0., actual)]
            if room > 1.e-9:
                changes.append((model.BLACK, 0., sign * size * small, size * small))
            for key, move, lift, weight in changes:
                moved = evaluate(move, level + lift, full)
                change = sign * (moved - before)
                if change.min() < -1.e-6 or abs(change[0] - abs(lift)) > 1.e-9:
                    failures.append(key + " direction or floor")
                if change.max() < .01:
                    failures.append(key + " weak")
                if move and np.max(abs(change[-257:])) > 1.e-9:
                    failures.append("Toe moved upper curve")
                spill = np.log2(np.asarray(ok_model.nits(moved[-257:], d.space)) / upper)
                worst_spill = max(worst_spill, float(np.sqrt(np.mean(spill**2))))
                settings2 = settings | {key: toe + move if move else level + lift}
                movements[key, sign, size] = (model.parameters(d, settings2), sign * weight)
    if worst_spill > .025:
        failures.append("Midtones spill")
    return movements, dict(reach=reached, spill_ev=worst_spill, failures=sorted(set(failures)))


@partial(jax.jit, static_argnames=("d", "display"))
def _display(d, theta, scene, display):
    rgb = model.grade(theta, scene, design=d, display=display)
    return ok_space.coordinates(b26_opendrt.display_linear(rgb) @ linear.REC709_TO_XYZ_D65.T, "oklch")


def responses(d, settings, display, scene, movements):
    """Match step sizes before pooling, with local Midtones controls projected out."""
    center = model.parameters(d, settings)

    def render(t):
        return np.asarray(_display(d, t, scene, display))

    base = render(center)
    mid = []
    for name in ("input_midtones_ev", "midtone_contrast"):
        lo, hi = d.sliders[name]
        x = settings.get(name, 0.)
        eps = (hi - lo) * 1.e-5
        sides, views = [], []
        for value in (max(lo, x - eps), min(hi, x + eps)):
            try:
                changed = model.parameters(d, settings | {name: value})
            except ValueError:
                if name != "input_midtones_ev":
                    raise
                value, changed = x, center
            sides.append(value)
            views.append(render(changed))
        if sides[1] <= sides[0]:
            raise ValueError("No legal local Midtones edit")
        mid.append((views[1] - views[0]) / (sides[1] - sides[0]))
    for sign in (-1, 1):
        for size in (1, 2):
            pair = []
            for name in (model.BLACK, model.TOE):
                if (name, sign, size) in movements:
                    t, scale = movements[name, sign, size]
                    pair.append((render(t) - base) / scale)
            if len(pair) == 2:
                yield np.stack(pair + mid)


def measure(d, settings, display, scene, masses):
    movements, result = edits(d, settings)
    grams = {key: [] for key in masses}
    for delta in responses(d, settings, display, scene, movements):
        if not np.all(np.isfinite(delta)):
            raise ValueError("Nonfinite displayed edit")
        for key, mass in masses.items():
            a = (delta * np.sqrt(mass)[None, :, None]).reshape(4, -1)
            grams[key].append(a @ a.T)
    result["matched"] = len(next(iter(grams.values())))
    if not result["matched"]:
        result["failures"].append("No matched shadow edits")
    result["response"] = {key: probe.response(np.mean(g, axis=0)) if g else probe.response(np.zeros((4, 4)))
                          for key, g in grams.items()}
    return result


def summarize(rows):
    failures = [name + " " + msg for name, row in rows.items() for msg in row["failures"]]
    summaries = {}
    for split in next(iter(rows.values()))["response"]:
        summaries[split] = metrics.aggregate([r["response"][split] for r in rows.values()])
        failures.extend(split + " " + gate for gate in metrics.gates(summaries[split]))
    return dict(looks=rows, failures=failures, splits=summaries,
                matched=sum(r["matched"] for r in rows.values()),
                maximum_spill_ev=max(r["spill_ev"] for r in rows.values()))
