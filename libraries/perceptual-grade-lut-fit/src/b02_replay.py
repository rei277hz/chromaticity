"""Replay one frozen B02 candidate on the matched training, holdout and validation charts."""
import argparse
from functools import lru_cache, partial
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import a02_spec, alt_diagnostics, alt_order_knots, alt_order_report as paired, alt_order_run as run
from . import alt_saturation, alt_tone, b01_replay, b01_tone, b02_color, b02_model, b02_tone
from . import balance_checks, control_appearance, control_scores, control_toning, f9_checks, f9_fit, f9_model
from . import f9_replay, f9_search, linear, optimizer, stages, tone, warp_checks, warp_replay, xyz
from .a02_highlights import A02_1000, ROUNDTRIP_TOLERANCE


BUDGET = f9_fit.BUDGET["screen"]
HALF = (0, 1, 4, 5)
_GUIDE_STEPS = 16


def _samples(edges, count):
    return jnp.r_[jnp.linspace(edges[:-1], edges[1:], count, axis=1, endpoint=False).ravel(), edges[-1]]


def _tone(design, theta, target):
    if isinstance(design, b02_model.Design):
        family = design.family
        prepared = b02_model.prepare_tone(theta, target, design)
        if hasattr(design, "tone_curve"):
            return prepared[0], partial(design.tone_curve.remap, prepared=prepared)
        return b02_tone.landmarks(prepared, family)[0], partial(b02_tone.remap, prepared=prepared, family=family)
    if design == A02_1000:
        prepared = f9_model._spline(theta, target, 1.)
        return prepared[0], partial(b02_tone.remap, prepared=prepared, family=1)
    prepared = b01_tone.prepare(theta, target)
    return alt_tone.landmarks_j((), theta)[1], partial(b01_tone.remap, prepared=prepared)


def _forward(curve, x):
    y, slope = jax.jvp(curve, (x,), (jnp.ones_like(x),))
    return y, slope, jnp.where(y > 0., x * slope / stages._denominator(y), 1.)


def _old_guides(design, theta, knots, h):
    target = knots[0]
    if design == A02_1000:
        _, curve = _tone(design, theta, target)
        x = curve(h, inverse=True)
        e = _forward(curve, x)[2]
        response = (e**2 - 1.) / (e**2 + 1.)
    else:
        response = b01_tone.amount(h, b01_tone.prepare(theta, target))
    s = stages._decode_saturation(jnp.array([.25, .5, .75])[:, None])
    c = s * jnp.exp2(theta[control_appearance.FOLLOW] * response)
    points = jnp.stack((jnp.ones_like(c), c, jnp.zeros_like(c)), axis=-1)
    moved = alt_saturation.radial(("sat-gain-contrast",), theta, points, pivot=knots[4][1])
    return b02_color.saturation(moved)


def _guides(design, theta, knots, h):
    if isinstance(design, b02_model.Design):
        _, color = b02_model.prepare(theta, knots, design)
        if hasattr(design, "guides"):
            return design.guides(theta, knots, h, color)
        return b02_color.guides(theta, knots, h, color, **b02_model.color_options(design))
    return _old_guides(design, theta, knots, h)


@partial(jax.jit, static_argnums=0)
def _series(design, theta, h=None):
    knots = alt_order_knots.knots(design.locations)
    target = knots[0]
    source, curve = _tone(design, theta, target)
    if isinstance(design, b02_model.Design):
        y = _samples(jnp.r_[target, 1.25 * target[-1]], 48)
        x = curve(y, inverse=True)
        result = dict(input=x, output=y, source=source, target=target, actual=curve(source))
    else:
        result = b01_replay._series(theta, target, design == A02_1000)
    _, result["slope"], result["elasticity"] = _forward(curve, result["input"])
    if h is None:
        h = _samples(target, _GUIDE_STEPS)
    result["guides"] = dict(v=b02_color.position(h, target[-1]), x=_guides(design, theta, knots, h))
    return result


def curves(design, theta, h=None):
    return jax.tree.map(lambda a: a.tolist(), _series(design, jnp.asarray(theta), h))


def profile_check(v, x):
    """Check the displayed coordinates themselves on the four irregularly spaced spans."""
    v, x = np.asarray(v), np.asarray(x)
    if (x.shape != (3, 4 * _GUIDE_STEPS + 1) or v.shape != x.shape[1:]
            or not np.isfinite(x).all() or not np.isfinite(v).all() or not np.all(np.diff(v) > 0.)
            or np.any(np.diff(x, axis=0) <= 0.)
            or np.min(x) < 0. or np.max(x) > 1.):
        return dict(passed=False)
    residual = jump = overshoot = reversal = 0.
    end = None
    for i in range(4):
        span = slice(i * _GUIDE_STEPS, (i + 1) * _GUIDE_STEPS + 1)
        p, f = v[span], x[:, span]
        width = p[-1] - p[0]
        t = (p - p[0]) / width
        m = _GUIDE_STEPS // 2
        delta = f[:, -1] - f[:, 0]
        a = (f[:, m] - f[:, 0] - t[m] * delta) / (t[m]**2 - t[m])
        b = delta - a
        error = f - (f[:, :1] + t * (b[:, None] + a[:, None] * t))
        residual = max(residual, float(np.max(np.abs(error))))
        overshoot = max(overshoot, float(np.max(np.ptp(f, axis=1) - np.abs(delta))))
        # A quadratic is monotone exactly when neither endpoint derivative points the wrong way.
        sign = np.where(delta >= 0., 1., -1.)
        reversal = max(reversal, float(np.max(np.maximum(-sign*b, -sign*(2.*a+b)))))
        if end is not None:
            jump = max(jump, float(np.max(np.abs(b / width - end))))
        end = (2. * a + b) / width
    return dict(passed=residual <= 1.e-10 and jump <= 1.e-8 and max(overshoot, reversal) <= 1.e-10,
                max_residual=residual, max_slope_jump=jump, max_overshoot=overshoot, max_reversal=reversal)


@partial(jax.jit, static_argnums=0)
def _probes(design, theta):
    if hasattr(design, "tone_curve"):
        return design.tone_curve.probes(design, theta, per_sample=hasattr(design, "inverse_tolerance"))
    knots = alt_order_knots.knots(design.locations)
    prepared, _ = b02_model.prepare(theta, knots, design)
    source, target, rates, slopes = prepared[:4]
    curve = partial(b02_tone.remap, prepared=prepared, family=design.family)
    # Include hidden bend nodes and approach each join from both sides.
    x = jnp.r_[source, 1.1 * source[-1], 2. * source[-1]]
    expect = jnp.r_[target, target[-1] + (x[-2:] - source[-1]) * slopes[-1]]
    endpoints = jnp.max(jnp.abs(curve(x) - expect) / (1. + expect))
    near = source[1:, None] + jnp.diff(source)[:, None] * jnp.array([-1.e-12, 0.])
    _, tangent, _ = _forward(curve, near)
    joins = jnp.max(jnp.abs(tangent - slopes[1:, None]) / (1. + slopes[1:, None]))
    samples = _samples(source, 256)
    mapped, slope, _ = _forward(curve, samples)
    error = jnp.max(jnp.abs(curve(mapped, inverse=True) - samples) / (1. + samples))
    return endpoints, joins, jnp.min(slope), error


@lru_cache(maxsize=1)
def _iterative_inverses(design):
    """Identify solver loops in each inverse, including nested JAX functions."""
    knots = alt_order_knots.knots(design.locations)
    result = []
    for token in design.order:
        inverse = partial(b02_model.advance, token, knots=knots, design=design, inverse=True)
        graph = jax.make_jaxpr(inverse)(jnp.asarray(design.reset), jnp.zeros((1, 3)))
        if balance_checks._has_iteration(graph.jaxpr):
            result.append(token)
    return tuple(result)


def _inverse_summary(rows, count, errors, *, tolerance, extra=False):
    """Compare both bounds on the same chart rows and signed probes."""
    record = warp_checks._summary(rows, count, errors, tolerance=tolerance, extra=extra)
    if tolerance != ROUNDTRIP_TOLERANCE:
        failed = ~np.isfinite(errors) | (errors > ROUNDTRIP_TOLERANCE) | extra
        record["strict"] = dict(tolerance=ROUNDTRIP_TOLERANCE, failures=int(failed.sum()),
                                chart_failures=int(failed[:count].sum()), probe_failures=int(failed[count:].sum()))
    return record


def _verify_tone(record, probes, analytic):
    endpoints, jump, slope = map(float, probes[:3])
    errors = np.asarray(probes[3])
    error = float(errors.max())
    record.update(max_landmark_error=endpoints, max_slope_jump=jump, min_slope=slope,
                  max_inverse_error=error, inverse="analytic" if analytic else "numerical")
    record["passed"] &= bool(endpoints <= 1.e-8 and jump <= 1.e-7 and slope > 0.
                             and error <= record["tolerance"])
    if "strict" in record:
        record["inverse_probe_count"] = errors.size
        for verdict in (record, record["strict"]):
            failed = ~np.isfinite(errors) | (errors > verdict["tolerance"])
            verdict["inverse_probe_failures"] = int(failed.sum())


@partial(jax.jit, static_argnums=0)
def _finish(design, theta, rows):
    """Exercise the actual forward Output and its gradients, without constructing an inverse."""
    knots = alt_order_knots.knots(design.locations)

    def evaluate(settings, points):
        moved = design.finish_chart(settings, points, knots)
        return moved.sum(), moved

    (_, moved), (controls, pixels) = jax.value_and_grad(evaluate, (0, 1), has_aux=True)(theta, rows)
    return moved, jnp.all(jnp.isfinite(controls)) & jnp.all(jnp.isfinite(pixels), axis=1)


def _forward_output(design, theta, points):
    """Check the signed shoulder after Exposure, including the knee and both transition joins."""
    strength, position, slope = map(float, theta[control_appearance.STRENGTH:control_appearance.SLOPE + 1])
    shadow = design.locations[5]
    legal = (0. <= strength <= a02_spec.MAX_STRENGTH and 0. <= position <= .95
             and abs(slope) <= design.density_limit(position) + 1.e-12)
    if not legal:
        result = warp_checks._summary(points, len(points), np.full(len(points), np.nan), tolerance=1.e-10)
        return dict(result, forward_only=True, gradient_finite=False, legal=False)
    knee = stages.chroma_slope.raw_saturation(position)
    rows = np.vstack((points, warp_checks.slope.stress(shadow, position)))
    moved, finite = warp_checks._blocks(partial(_finish, design, theta), rows)
    h, y = np.abs(rows[:, 0]), np.abs(moved[:, 0])
    c, radius = np.hypot(*rows[:, 1:].T), np.hypot(*moved[:, 1:].T)
    active = (strength > 0.) & (c > knee * h)
    # The chroma vector stays on its original ray and F(|J|) - slope*C
    # is constant away from signed zero. Inactive pixels stay unchanged.
    gain = radius / np.where(c > 0., c, 1.)
    radial = np.max(np.abs(moved[:, 1:] - rows[:, 1:] * gain[:, None]), axis=1)
    identity = np.max(np.abs(moved - rows), axis=1)

    def axis(level):
        return np.where(level < shadow, 2. * shadow - shadow**2 / np.where(level > 0., level, shadow), level)

    before, after = axis(h), axis(y)
    path = np.abs((after - before) - slope * (radius - c)) / (1. + np.abs(before) + np.abs(slope * c))
    # At J=0 the intersection is exactly the origin, for either density
    # direction. Test the specified half-power response, including strength zero.
    rim = np.abs(radius - c / (1. + strength * np.sqrt(.01 * c))**2) / (1. + c)
    error = np.maximum.reduce([
        np.where(active, radial, identity) / (1. + c),
        (radius - c) / (1. + c),
        np.where(active, knee * y - radius, 0.) / (1. + radius),
        np.where(h > 0., path, rim),
    ])
    sign = np.sign(rows[:, 0]) == np.sign(moved[:, 0])
    result = warp_checks._summary(rows, len(points), error, tolerance=1.e-10, extra=~sign | ~finite)
    result.update(forward_only=True, legal=True, gradient_finite=bool(finite.all()), sign_preserved=bool(sign.all()))
    return result


def screen(design, theta, scene, mode, weights):
    """Test the actual inputs of each stage including all signed and zero-weight chart rows."""
    if not isinstance(design, b02_model.Design):
        check = f9_checks.screen if design == A02_1000 else b01_replay.screen
        return check(design, theta, scene, mode, weights)
    knots = alt_order_knots.knots(design.locations)
    theta = jnp.asarray(theta)
    prepared = _prepare(design, theta)
    forward, backward, stage = warp_checks._programs(design, b02_model)

    def roundtrip(rows):
        rgb = forward(theta, rows, prepared)
        return rgb, warp_checks._error(backward(theta, rgb, prepared), rows)

    count = len(scene)
    rgb, error = warp_checks._blocks(roundtrip, scene)
    tolerance = getattr(design, "inverse_tolerance", ROUNDTRIP_TOLERANCE)
    summarize = partial(_inverse_summary, tolerance=tolerance)
    iterative = _iterative_inverses(design)
    analytic = b02_tone.rational(design.family) and not getattr(design, "smooth", False)
    forbidden = set(iterative) - (set() if analytic else {"T"})
    opened = summarize(scene, count, error)
    opened.update(iterative_inverses=list(iterative), analytic_outside_tone=set(iterative) <= {"T"})
    opened["passed"] &= not forbidden
    screens = {"open_roundtrip": opened}
    points, = warp_checks._blocks(lambda rows: (warp_checks._ENTER(theta, rows),), scene)
    effective = b02_model.settings(theta, knots, design)
    for token in design.order:
        if token in "FS" and getattr(design, "appearance_id", None) == "pivot":
            probes = warp_checks.slope.stress(design.locations[5], float(effective[-3]))
            if token == "F":
                probes = np.vstack((warp_checks._SIGNED, probes))
        elif token == "F":
            probes = np.vstack((warp_checks._SIGNED, balance_checks._stress("S", design.base, effective[:-3])))
        else:
            probes = balance_checks._stress(token, design.base, effective[:-3])
        rows = np.vstack((points, probes))
        moved, errors, drift = warp_checks._blocks(lambda block: stage(token, effective, block, prepared), rows)
        if token == "F":
            before = np.asarray(control_toning.brightness(rows))
            drift = np.abs(np.asarray(control_toning.brightness(moved)) - before) / (1. + before)
        failed = ~np.isfinite(drift) | (drift > 1.e-10)
        if token != "B":
            failed |= np.sign(rows[:, 0]) != np.sign(moved[:, 0])
        record = summarize(rows, count, errors, extra=failed)
        record["iterative_inverse"] = token in iterative
        record["passed"] &= token not in forbidden
        if token in "XEF":
            record["max_ray_error" if token == "E" else "max_brightness_error"] = float(drift.max())
        if token == "B":
            f9_checks._verify_black(design.base, effective[:-3], record,
                                    signed=getattr(design, "tone_id", None) == "signed")
        if token == "T":
            _verify_tone(record, _probes(design, theta), analytic)
        screens["color" if token == "F" else warp_checks._NAMES[token]] = record
        points = moved[:count]
    # The candidate can require a larger hue-sector gap than its base.
    f9_checks._verify_warp(design, theta[:-3], screens)
    if mode == "aces":
        if getattr(design, "node_output", False):
            screens["output"] = _forward_output(design, effective, points)
        else:
            screens["output"] = warp_checks._display(design.base, theta[:-3], rgb, options=design.base.output)
    balance_checks.hue_diagnostics(design.base, theta[:-3], screens)
    for name, result in screens.items():
        record = alt_diagnostics._safe(result, {})[0]
        if "strict" in record:
            # All geometry, finite-value and drift checks apply at both tolerances.
            strict = record["strict"]
            strict["passed"] = record["passed"] and not (strict["failures"] or strict.get("inverse_probe_failures"))
        screens[name] = record
    return screens


@partial(jax.jit, static_argnums=0)
def _prepare(design, theta):
    return b02_model.prepare(theta, alt_order_knots.knots(design.locations), design)


def controls(design):
    if isinstance(design, b02_model.Design):
        n, _ = b02_model.counts(design.family, design.color)
        return b02_model.numbers(design), n
    return (9, 10, 11, alt_tone.SHADOW, alt_tone.FIT, control_appearance.FOLLOW), 5


def _ranges(design, theta, indices, nt):
    """Available independent slider travel in EV, slope stops or color amount."""
    lo, hi = tone.LOWER[:3].copy(), tone.UPPER[:3].copy()
    gap = .1 if isinstance(design, b02_model.Design) else 0.
    j = 100. * np.asarray(tone._neutral_j(jnp.array(theta[9:11])))
    hi[0] = min(hi[0], control_toning.nits(j[1] - gap))
    lo[1] = max(lo[1], control_toning.nits(j[0] + gap))
    new = isinstance(design, b02_model.Design)
    shape = [3.] * (nt - 3) if new and design.family != 1 else [2., 4.]
    limit = getattr(design, "limit", b02_color.LIMIT) if new else 1.
    bounds = np.array(shape + [limit] * (len(indices) - nt))
    return np.r_[np.log2(lo), -bounds], np.r_[np.log2(hi), bounds]


@partial(jax.jit, static_argnums=0)
def _edits(design, theta, step, guide_heights=None):
    """Isolate each edit at fixed input brightness and fixed plotted output rows."""
    indices, nt = controls(design)
    ids = jnp.array([*indices, control_appearance.PIVOT, control_appearance.CONTRAST])
    original = theta[ids].at[:3].set(jnp.log2(theta[9:12]))
    knots = alt_order_knots.knots(design.locations)
    source = _tone(design, theta, knots[0])[0]
    t = (jnp.arange(_GUIDE_STEPS) + .5) / _GUIDE_STEPS

    def midpoints(edges):
        return (edges[:-1, None] + jnp.diff(edges)[:, None] * t).ravel()

    x = midpoints(source)
    y = midpoints(knots[0]) if guide_heights is None else guide_heights

    def measure(values):
        edited = theta.at[ids].set(values.at[:3].set(jnp.exp2(values[:3])))
        curve = _tone(design, edited, knots[0])[1]
        return jnp.r_[curve(x) / knots[0][-1], _guides(design, edited, knots, y).ravel()]

    value, push = jax.linearize(measure, original)
    eye = jnp.eye(len(ids))
    local = jax.lax.map(push, eye)
    moves = (step[:, :, None] * eye[None, :len(indices)]).reshape((-1, len(ids)))
    finite = jax.lax.map(lambda move: measure(original + move) - value, moves)
    return local, finite.reshape((2, len(indices), -1))


def _intent(name, direction):
    """Each edit has four intervals, repeated for each of the three saturation guides."""
    band = np.tile(np.repeat(np.arange(4), _GUIDE_STEPS), len(direction) // (4 * _GUIDE_STEPS))
    all_spans = np.ones_like(band, dtype=bool)
    if name in tone.LANDMARK_NAMES:
        anchor = (1, 2, 4)[tone.LANDMARK_NAMES.index(name)]
        return (band == anchor-1) | (band == anchor), -1.
    slopes = {"shadow_contrast": 1, "midtone_contrast": 2, "white_contrast": 3}
    if name in slopes:
        anchor = slopes[name]
        return (band == anchor-1) | (band == anchor), np.where(band < anchor, -1., 1.)
    if name in ("lower_bend", "upper_bend"):
        return band == (1 if name == "lower_bend" else 3), 1.
    if name in ("shadow_color", "highlight_color"):
        return (band < 2 if name == "shadow_color" else band >= 2), 1.
    if name == "color_balance":
        return all_spans, np.where(band < 2, -1., 1.)
    if name in ("contrast_color", "brightness_color", "color_follows_contrast", "tone_tangent_stops"):
        # Signed links and global tangent shaping have no uniform direction.
        # A finite move should follow its locally predicted direction.
        return all_spans, np.sign(direction)
    return all_spans, 1.


def _measure_control(name, jac, i, finite, steps, exempt, *, intent=_intent):
    vec = jac[i]
    local, expected = intent(name, vec)
    energy = float(vec @ vec)
    overlap = control_scores.projected_share(vec, np.delete(jac, i, 0).T)
    directions, cosines, reversals = [], [], 0
    for move, step in zip(finite, steps, strict=True):
        if abs(step) <= 1.e-9:
            continue
        actual = move / step
        dot = float(vec @ actual)
        size = float(actual @ actual)
        norms = np.sqrt(size * energy)
        cosines.append(float(np.clip(dot / norms, 0., 1.)) if norms > 1.e-18 else 0.)
        toward = local & (expected * actual > 0.)
        intended = float(actual[local] @ actual[local])
        directness = float(actual[toward] @ actual[toward]) / intended if intended > 1.e-18 else 0.
        directions.append(directness)
        reversals += int(directness < .5 and intended > 1.e-18)
    dead = overlap is None or max(cosines, default=0.) == 0.
    return dict(rms=float(np.sqrt(energy / len(vec))), overlap=overlap,
                leakage=float(vec[~local] @ vec[~local] / energy) if energy > 1.e-20 else None,
                directness=float(np.mean(directions)) if directions else None, reversals=reversals,
                consistency=float(np.mean(cosines)) if cosines else None, dead=dead,
                exempt=bool(exempt and dead), moves=len(directions))


def sensitivity(design, theta, *, reset=False, guide_heights=None, measure_color=_measure_control):
    """Turn local JVPs and two finite one-slider moves into comparable diagnostics."""
    indices, nt = controls(design)
    names = [design.names()[i] for i in indices]
    theta = np.asarray(theta)
    z = np.r_[np.log2(theta[9:12]), theta[list(indices[3:])]]
    lo, hi = _ranges(design, theta, indices, nt)
    travel = np.maximum(0., np.stack((z - lo, hi - z)))
    distance = np.r_[np.full(nt, .25), np.full(len(indices) - nt, .1)]
    steps = np.minimum(travel, distance) * np.array([[-1.], [1.]])
    jac, finite = map(np.asarray, _edits(design, jnp.asarray(theta), steps, guide_heights))
    if not np.isfinite(jac).all() or not np.isfinite(finite).all():
        return dict(passed=False, controls={})
    rows = {}
    boundary = 4 * _GUIDE_STEPS
    for i, name in enumerate(names):
        # Compare brightness sliders to each other. Compare color sliders
        # to other color adjustments including Saturation and its Contrast.
        if i < nt:
            matrix, j, edits = jac[:nt, :boundary], i, finite[:, i, :boundary]
        else:
            matrix, j, edits = jac[nt:, boundary:], i - nt, finite[:, i, boundary:]
        exempt = reset and name in ("contrast_color", "brightness_color", "color_follows_contrast")
        measure = _measure_control if i < nt else measure_color
        record = measure(name, matrix, j, edits, steps[:, i], exempt)
        if i < nt:
            # Keep the cross-panel effect separate from the within-panel
            # ranking. Linked color may move even at a fixed plotted height.
            record["guide_shift_pp"] = 100. * float(np.max(np.abs(finite[:, i, boundary:])))
        record.update(travel=travel[:, i].tolist(), at_bound=bool(travel[:, i].min() <= 1.e-6))
        rows[name] = record
    return dict(passed=True, controls=rows)


def _profile(design, data):
    return profile_check(**data["guides"])


def _reset(design, *, series=curves, diagnostics=sensitivity, profile=_profile):
    theta = jnp.asarray(design.reset)
    data = series(design, theta)
    err = float(np.max(np.abs(np.array(data["input"]) - data["output"]) / (1. + np.array(data["input"]))))
    guide_error = float(np.max(np.abs(np.asarray(data["guides"]["x"]) - np.array([.25, .5, .75])[:, None])))
    controls = diagnostics(design, theta, reset=True)
    shapes = profile(design, data)
    return dict(identity_error=err, guide_error=guide_error, diagnostics=controls, profile=shapes,
                passed=bool(controls["passed"] and shapes["passed"] and max(err, guide_error) <= 1.e-8))


def _scorer(design, backend, mode, fit, scene, target, keep, weights, train):
    """Score each distinct alternate once, preserving separate training and holdout masks."""
    starts = {s["start"]: s for s in fit["starts"]}
    if not all(np.isfinite(s["loss"]) and s["loss"] >= 0. for s in starts.values()):
        raise ValueError("Invalid start loss")
    cache = {}

    def score(index):
        if index not in cache:
            row = starts[index] if index is not None else {"loss": fit["reset_loss"], "best_unit": design.origin}
            unit = np.asarray(row["best_unit"])
            if (unit.shape != design.origin.shape or not np.all((unit >= 0.) & (unit <= 1.))
                    or not design.certified(design.warp_values(unit))):
                raise ValueError("Uncertified sensitivity winner")
            theta = design.reset if index is None else backend.decode(unit, design.mask(mode), design)
            coords = backend.render(theta, scene, mode=mode, design=design)[1]
            error = np.asarray(coords)[keep] - target
            loss = optimizer.replay_loss(error[train], weights[train])
            holdout = optimizer.replay_loss(error[~train], weights[~train])
            if not np.isclose(loss, row["loss"], rtol=1.e-6, atol=1.e-9) or not np.isfinite(holdout):
                raise ValueError("Inconsistent replay of alternate start")
            cache[index] = dict(start=index, loss=loss, holdout=holdout)
        return cache[index]
    return starts, score


def _sensitivity_scores(design, backend, mode, fit, scene, target, keep, weights, train):
    """Re-select by training loss only. Score each distinct alternate once on holdout."""
    starts, score = _scorer(design, backend, mode, fit, scene, target, keep, weights, train)

    def choose(ids):
        best = min(ids, key=lambda i: starts[i]["loss"])
        # The fitter compares the best optimizer start's replay loss to
        # the exact reset, with ties going to reset.
        return None if reset <= score(best)["loss"] else best

    reset = score(None)["loss"]
    best = choose(sorted(starts))
    if (fit["start"] != best or not np.isclose(fit["loss"], score(best)["loss"], rtol=1.e-6, atol=1.e-9)
            or not np.allclose(fit["unit"], design.origin if best is None
                               else starts[best]["best_unit"], atol=1.e-12, rtol=0.)):
        raise ValueError("Unexpected B02 winning start")
    ids = sorted(starts)
    return dict(half=score(choose(HALF)), omit=[score(choose(j for j in ids if j != i)) for i in ids])


def replay(args, *, entry=b02_model.entry, budget=BUDGET, scores=_sensitivity_scores, series=curves,
           diagnostics=sensitivity, profile=_profile):
    selection = run.read(args.selection)
    code, design, model = entry(selection, args.index)
    backend = model.backend(design)
    source = xyz.load_chart(args.chart)
    if selection.get("chart", source.digest) != source.digest:
        raise ValueError("Placement chart changed")
    scene = source.pixels @ linear.XYZ_D65_TO_AP1.T
    entries, units = {}, []
    for name, (mode, target, keep, weights) in f9_replay._grades(args, source).items():
        trial = f9_search.read_trial(args.trials, name, mode, design.fields(), budget, source.digest)
        if trial["code"] != code:
            raise ValueError(f"Unexpected {code} trial for {name}")
        for w in run.OBJECTIVES:
            fit = trial["winners"][w]
            fit["hits"] = f9_model.hits(design, fit["unit"], mode)
            fit["sensitivity"] = scores(
                design, backend, mode, fit, scene, target, keep, weights[w][keep], ~source.holdout[keep])
            units.append(fit["unit"])
        entries[name] = trial, target, keep, weights

    result = paired.replay(args, source, design, {}, units, entries, backend=backend, physical=model.physical,
                           screens=screen, curves=series, region_stats=warp_replay.region_stats)
    result.update(code=code, reset=_reset(design, series=series, diagnostics=diagnostics, profile=profile),
                  budget=budget)
    for row in result["targets"].values():
        for fit in row["values"].values():
            theta = model.decode(np.array(fit["unit"]), design.mask(row["mode"]), design)
            fit["diagnostics"] = diagnostics(design, theta)
            fit["profile"] = profile(design, fit["curves"])
            if isinstance(design, b02_model.Design):
                fit["passed"] &= fit["profile"]["passed"] and fit["diagnostics"]["passed"]
                if "strict" in fit["screens"]["open_roundtrip"]:
                    fit["strict_passed"] = fit["passed"] and all(
                        s["strict"]["passed"] for k, s in fit["screens"].items() if k != "output")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("chart", "selection", "trials", "output-dir", "validation", "validation-grades", "validation-profile"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    run.pin(args.index, 18)
    run.save(args.output_dir, replay(args))


if __name__ == "__main__":
    main()
