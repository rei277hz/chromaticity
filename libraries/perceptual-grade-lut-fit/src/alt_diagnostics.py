"""Replay fitted controls on the actual input of every stage and on signed probes."""
import jax
import jax.numpy as jnp
import numpy as np

from . import alt_appearance_checks, alt_black_checks, alt_model as model, alt_output_checks
from . import alt_tone_checks, alt_toning_checks, alt_warp_checks
from . import control_appearance as response, control_model, control_slope_replay as slope, control_toning


_CHECKS = {
    "warp": alt_warp_checks,
    "tone": alt_tone_checks,
    "black": alt_black_checks,
    "toning": alt_toning_checks,
    "appearance": alt_appearance_checks,
    "output": alt_output_checks,
}
# A change to a later stage, or to a learned constant in theta, must not
# force compilation of another copy of all the preceding stages.
_ENTER = jax.jit(control_model.enter)
_FOLLOW = model.prior.RESPONSE.follow
_STOPS = np.linspace(-4., 4., 161)


@jax.jit
def _follow(theta, toned, elasticity, probes):
    # Keep the elasticity from the actual Tone transform during inversion.
    rows = jnp.vstack((toned, probes))
    e = jnp.r_[elasticity, jnp.exp2(jnp.linspace(-8., 8., len(probes)))]
    moved = model.follow(theta, rows, e)
    recovered = response.follow(moved, e, theta, _FOLLOW, inverse=True)
    error = jnp.max(jnp.abs(recovered - rows) / (1. + jnp.abs(rows)), axis=1)
    before = control_toning.brightness(rows)
    drift = jnp.abs(control_toning.brightness(moved) - before) / (1. + before)
    failed = (~jnp.isfinite(error) | (error > slope.TOLERANCE)
              | ~jnp.isfinite(drift) | (drift > slope.TOLERANCE)
              | (jnp.sign(moved[:, 0]) != jnp.sign(rows[:, 0]))
              | ~jnp.isfinite(e) | (e <= 0.))
    ramp = response.follow_gain(jnp.exp2(_STOPS), theta, _FOLLOW)
    return moved[:len(toned)], jnp.max(error), jnp.max(drift), failed.sum(), ramp


def _check_follow(theta, toned, elasticity):
    probes = slope.stress(response.FIXED.transition, float(theta[response.KNEE]))
    adjusted, error, drift, failures, gain = _follow(theta, toned, elasticity, probes)
    record = {
        "passed": not int(failures), "chart": len(toned), "synthetic": len(probes),
        "tolerance": slope.TOLERANCE, "failures": int(failures), "max_error": float(error),
        "max_brightness_error": float(drift),
    }
    return adjusted, record, {"Follow gain vs log₂ elasticity": [_STOPS.tolist(), gain.tolist()]}


def _safe(screen, curves):
    """Fail the stage and preserve the remaining diagnostics if any number is invalid."""
    invalid = False

    def finite(x):
        nonlocal invalid
        if isinstance(x, float) and not np.isfinite(x):
            invalid = True
            return None
        return x

    screen = jax.tree.map(finite, screen)
    if not all(np.isfinite(series).all() for series in curves.values()):
        curves = jax.tree.map(finite, curves)
    if invalid:
        screen.update(passed=False, nonfinite=True)
    return screen, curves


def measure(theta, design, scene, mode, residual, weights, halves):
    """Check every chart row. Use image weights for Toning influence and Appearance overlap."""
    if mode not in ("xyz", "aces"):
        raise ValueError(f"Invalid replay mode {mode}")
    theta = jnp.asarray(theta)
    points = _ENTER(theta, scene)
    edits = dict(design.edits)
    screens, curves = {}, {}
    for token in design.order + ("O" if mode == "aces" else ""):
        stage = "output" if token == "O" else model.PARTS[token]
        if token in model.SPLIT:
            law = checks = model.split_module(token)
            options = token
        else:
            options = edits.get(stage, ())
            law = model.module(stage, options)
            checks = law if hasattr(law, "screen") else _CHECKS[stage]
        kwargs = {"weights": weights} if token in "NASC" else {}
        record = checks.screen(options, theta, points, **kwargs)
        screens[stage], curves[stage] = _safe(record, checks.curves(options, theta))
        if stage == "output":
            continue
        points = jax.jit(law.apply, static_argnums=0)(options, theta, points)
        if stage == "tone":
            points, record, series = _check_follow(theta, *points)
            screens["follow"], curves["follow"] = _safe(record, series)
    return {"screens": screens, "curves": curves}
