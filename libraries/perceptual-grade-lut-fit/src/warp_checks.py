"""Unweighted numerical screens at each actual stage input and across the open AP1 pipeline."""
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_diagnostics, alt_order_knots as laws, alt_output, alt_output_checks, alt_warp_checks
from . import control_appearance as appearance, control_landmarks, control_model, control_slope_replay as slope
from . import control_toning
from . import full, tone, warp, warp_kernels as kernels, warp_model as model


_BLOCK = 8192
_NAMES = dict(T="tone", B="black", N="toning", L="lower_toning", U="upper_toning", C="compression",
              S="saturation", H="hue", D="density", X="hue_density", E="exposure")
_SIGNED = alt_warp_checks._probes()
_ENTER = jax.jit(control_model.enter)


def _blocks(fn, rows):
    # All chart sizes, synthetic sweeps and partial tails share one executable.
    parts = []
    for start in range(0, len(rows), _BLOCK):
        block = rows[start:start + _BLOCK]
        padded = np.pad(block, ((0, _BLOCK - len(block)), (0, 0)), mode="edge")
        parts.append([np.asarray(x)[:len(block)] for x in fn(padded)])
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True))


def _error(back, rows):
    return jnp.max(jnp.abs(back - rows) / (1. + jnp.abs(rows)), axis=1)


def _direction(rows):
    norm = jnp.max(jnp.abs(rows), axis=1, keepdims=True)
    return rows / jnp.where(norm > 0., norm, 1.)


@lru_cache(maxsize=1)
def _programs(design, backend=model):
    """Keep a single model's executables across all grades and training objectives."""
    @jax.jit
    def forward(theta, rows, *prepared):
        return backend.grade(theta, rows, *prepared, design=design)

    @jax.jit
    def backward(theta, result, *prepared):
        return backend.grade(theta, result, *prepared, design=design, inverse=True)

    @partial(jax.jit, static_argnums=0)
    def stage(token, theta, rows, *prepared):
        knots = laws.knots(design.locations)
        moved = backend.advance(token, theta, rows, knots, design, design.choice, *prepared)
        back = backend.advance(token, theta, moved, knots, design, design.choice, *prepared, inverse=True)
        if token == "E":
            drift = jnp.max(jnp.abs(_direction(rows) - _direction(moved)), axis=1)
        elif token in "HDX":
            h = control_toning.brightness(rows)
            drift = jnp.abs(control_toning.brightness(moved) - h) / (1. + h)
        else:
            drift = jnp.zeros(len(rows))
        return moved, _error(back, rows), drift

    return forward, backward, stage


def _summary(rows, count, error, *, tolerance=slope.TOLERANCE, extra=False):
    # Index chart samples within the supplied eligible rows and synthetic
    # samples separately. A single outlier should remain easy to reproduce.
    finite = np.isfinite(error)
    failed = ~finite | (error > tolerance) | extra
    chart = np.flatnonzero(failed[:count])
    synthetic = np.flatnonzero(failed[count:])
    result = {
        "passed": not failed.any(), "tested": len(rows), "chart": count, "synthetic": len(rows) - count,
        "tolerance": tolerance, "failures": int(failed.sum()), "nonfinite": int((~finite).sum()),
        "chart_failures": len(chart), "probe_failures": len(synthetic),
        "max_error": float(error.max()) if finite.all() else None,
        "p99_9_error": float(np.percentile(error[:count], 99.9)) if finite[:count].all() else None,
    }
    if failed.any():
        i = int(np.argmax(np.where(failed, np.where(finite, error, np.inf), -1.)))
        result.update(failing_rows=chart[:16].tolist(), failing_probes=synthetic[:16].tolist(),
                      worst_input=rows[i].tolist(), worst_index=i if i < count else i - count,
                      worst_source="chart" if i < count else "probe")
    return result


def _stress(token, design, theta, *, negative_join=None):
    if token in "HDXE":
        return _SIGNED
    if token in "SC":
        position = theta[appearance.KNEE if token == "C" else appearance.PIVOT]
        if token == "S" and design.f9:
            position = design.locations[10]
        return slope.stress(design.locations[5], float(position))
    a, b, x, y, z, _, endpoint, peak, high, q, r = design.locations
    if token == "B":
        if negative_join is not None:
            r = negative_join
        joins = endpoint * np.array([-1., -r, 0., q, 1.])
        levels = np.linspace(-1.1 * endpoint, 1.1 * endpoint, 1025)
    elif token == "T":
        inputs = np.asarray(tone.input_nits(theta[9:12]))
        targets = [a, b, 100., peak]
        joins = np.r_[targets, control_landmarks.neutral(inputs)]
        levels = np.linspace(0., 400., 201)
    else:
        joins = np.array([x, y, z, 100., high])
        levels = np.array([0., 400.])
    j = np.r_[levels, (joins[:, None] + np.array([-1.e-7, 0., 1.e-7])).ravel()]
    if token != "B":
        j = np.r_[j, -j]
    chroma = np.tile([0., .05, 120.], len(j))
    return np.column_stack((np.repeat(j, 3), .6 * chroma, -.8 * chroma))


def _ramp(design, theta):
    h, dest, *_ = alt_warp_checks._ramp((), theta)
    anchors = theta[full.WARP][:-1].reshape(6, 5)
    e, scale, d = design.choice
    i, t = warp.sector_fraction(h)
    gain = kernels.density(kernels.DENSITY[d], anchors, i, t)
    stops = kernels.exposure(kernels.EXPOSURE[e], scale * anchors[:, 0], i, t)
    return tuple(map(np.asarray, (h, dest, gain, stops)))


def _interpolation(design, theta, screens, *, ramp=_ramp):
    h, dest, gain, ev = ramp(design, theta)
    rates = np.diff(dest) / np.diff(h)
    hue = screens["hue" if "hue" in screens else "hue_density"]
    density = screens.get("density", hue)
    exposure = screens["exposure"]
    cert = model.PARENT.certified(np.asarray(theta[full.WARP]))
    hue.update(turn=float(dest[-1] - dest[0]), min_rate=float(rates.min()), max_rate=float(rates.max()),
               certified=bool(cert))
    hue["passed"] &= bool(cert and rates.min() > 0. and abs(hue["turn"] - 360.) < 1.e-8)
    density.update(min_gain=float(gain.min()), max_gain=float(gain.max()))
    density["passed"] &= bool(gain.min() > 0.)
    exposure.update(min_ev=float(ev.min()), max_ev=float(ev.max()))
    exposure["passed"] &= bool(np.abs(ev).max() <= .5 * design.choice[1] + 1.e-12)


@partial(jax.jit, static_argnums=0)
def _output(options, theta, rgb):
    def sample_loss(settings, rows):
        moved = alt_output.compress(options, settings, rows)
        return moved.sum(), moved
    (_, moved), gradients = jax.value_and_grad(sample_loss, (0, 1), has_aux=True)(theta, rgb)
    finite = jnp.all(jnp.isfinite(gradients[0])) & jnp.all(jnp.isfinite(gradients[1]), axis=1)
    return moved, finite


def _display(design, theta, rgb, *, options=None):
    rows = np.vstack((rgb, alt_output_checks._probes()))
    if options is None:
        options = model._OUTPUT if design.f9 else ()
    moved, finite = _blocks(partial(_output, options, theta), rows)
    hard = np.maximum(rows, 0.)
    peak = hard.max(axis=1)
    error = np.maximum.reduce([
        np.max(hard - moved, axis=1), np.abs(moved.max(axis=1) - peak),
        np.where(np.ptp(rows, axis=1) == 0., np.max(np.abs(hard - moved), axis=1), 0.),
    ]) / (1. + peak)
    result = _summary(rows, len(rgb), error, tolerance=1.e-10, extra=(moved.min(axis=1) < 0.) | ~finite)
    softened = np.any(moved[:len(rgb)] > hard[:len(rgb)], axis=1)
    result.update(gradient_finite=bool(finite.all()), softened=int(softened.sum()))
    return result


def screen(design, theta, scene, mode, weights, *, backend=model, ramp=_ramp, output=None, stress=_stress,
           prepared=()):
    """Test all supplied chart colors, including those without photographic support."""
    scene = np.asarray(scene, dtype=np.float64)
    count = len(scene)
    if (mode not in ("aces", "xyz") or not count or scene.shape != (count, 3)
            or weights is not None and np.shape(weights) != (count,)):
        raise ValueError("Expected a nonempty chart with a weight per row")
    theta = jnp.asarray(theta)
    forward, backward, stage = _programs(design, backend)

    def roundtrip(rows):
        result = forward(theta, rows, *prepared)
        return result, _error(backward(theta, result, *prepared), rows)

    rgb, error = _blocks(roundtrip, scene)
    screens = {"open_roundtrip": _summary(scene, count, error)}
    points, = _blocks(lambda rows: (_ENTER(theta, rows),), scene)
    effective = laws.settings(theta, laws.knots(design.locations))
    for token in design.order.replace("A", "SC"):
        rows = np.vstack((points, stress(token, design, effective)))
        moved, error, drift = _blocks(lambda block: stage(token, effective, block, *prepared), rows)
        failed = ~np.isfinite(drift) | (drift > 1.e-10)
        if token != "B":
            failed |= np.sign(rows[:, 0]) != np.sign(moved[:, 0])
        result = _summary(rows, count, error, extra=failed)
        if token != "B":
            result["sign_preserved"] = bool(np.all(np.sign(rows[:, 0]) == np.sign(moved[:, 0])))
        if token in "HDXE":
            result["max_ray_error" if token == "E" else "max_brightness_error"] = float(drift.max())
        if token == "B":
            m, q = design.locations[6], design.locations[9]
            level = float(effective[alt_black.LEVEL])
            minimum = 1. - level * alt_black._k(laws.BLACK, q) / m
            result.update(min_slope=minimum, slope_bound=alt_black.minimum(laws.BLACK), level=level)
            result["passed"] &= bool(level >= 0. and minimum >= result["slope_bound"] - 1.e-10)
        screens[_NAMES[token]] = result
        points = moved[:count]
    _interpolation(design, theta, screens, ramp=ramp)
    if mode == "aces":
        screens["output"] = _display(design, theta, rgb, options=output)
    return {stage: alt_diagnostics._safe(check, {})[0] for stage, check in screens.items()}


def curves(design, theta, *, ramp=_ramp):
    """Sample each interpolation against its own input hue before neutral protection."""
    h, dest, gain, stops = ramp(design, jnp.asarray(theta))
    shift = dest - h
    shift -= 360. * np.rint(np.median(shift) / 360.)
    rate = np.gradient(dest, h)
    rate[0] = rate[-1] = (dest[1] + 360. - dest[-2]) / (2. * (h[1] - h[0]))
    series = {"Hue shift (°)": shift, "Hue rate": rate,
              "Radial gain": gain, "Exposure (EV)": stops}
    return {name: [h[::20].tolist(), values[::20].tolist()] for name, values in series.items()}
