"""Independent six-sector Hue, Density and Exposure operations for stage-order fits."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_warp as model, alt_warp_checks as checks, control_density, control_hue as prior
from . import control_toning, full, warp


_COLUMNS = {"H": (2, 4), "D": (1, 3), "E": (0,), "X": (1, 2, 3, 4)}
_CURVES = {"H": ("Hue shift (°)", "Hue rate"), "D": ("Radial gain", "Midpoint weight"),
           "E": ("Exposure (EV)",)}
_CURVES["X"] = _CURVES["H"] + _CURVES["D"]


def _isolated(token, theta):
    """Native Warp settings for a single part's inverse and response plots."""
    mask = np.zeros(len(warp.DEFAULTS), bool)
    mask[:-1].reshape(6, 5)[:, _COLUMNS[token]] = True
    mask[-1] = token == "E"
    controls = jnp.where(mask, theta[full.WARP], warp.DEFAULTS)
    return jnp.asarray(theta).at[full.WARP].set(controls)


def apply(token, theta, points):
    """Use only this operation's input hue and, for Exposure, its input saturation."""
    if token not in _COLUMNS:
        raise ValueError(f"Unknown Warp operation {token}")
    if token == "X":
        return model.apply((), _isolated(token, theta), points)
    controls = jnp.asarray(theta[full.WARP])
    anchors = controls[:-1].reshape(6, 5)
    i, j, t, stops = warp.sector_exposure(points, anchors, controls[-1], angles=jnp.asarray(warp.ANCHOR_DEGREES))
    if token == "E":
        return points * jnp.exp2(stops)[..., None]
    ab = points[..., 1:]
    if token == "D":
        gain = model._radial((), anchors, i, j, t)
        return control_density.preserve(points[..., 0], ab, ab * gain[..., None])
    # Rotating a and b leaves both C and J_A unchanged.
    degrees = anchors[i, 2] + (model.hue_segment((), anchors, i, t) - 60. * t)
    angle = jnp.deg2rad(degrees)
    x, y = jnp.cos(angle), jnp.sin(angle)
    a, b = ab[..., 0], ab[..., 1]
    return jnp.stack((points[..., 0], x * a - y * b, y * a + x * b), axis=-1)


def inverse(token, theta, points):
    # Reuse the analytic full inverse with the other edits at identity. Its
    # destination-sector search is also valid after large, wrapped rotations.
    return checks.inverse((), _isolated(token, theta), points)


@partial(jax.jit, static_argnums=0)
def _recover(token, theta, rows):
    moved = apply(token, theta, rows)
    back = inverse(token, theta, moved)
    errors = jnp.max(jnp.abs(back - rows) / (1. + jnp.abs(rows)), axis=-1)
    sign = jnp.sign(moved[:, 0]) == jnp.sign(rows[:, 0])
    if token == "E":
        # A positive uniform scale preserves the whole signed ray.
        def direction(p):
            peak = jnp.max(jnp.abs(p), axis=-1, keepdims=True)
            return p / jnp.where(peak > 0., peak, 1.)
        drift = jnp.max(jnp.abs(direction(rows) - direction(moved)), axis=-1)
    else:
        h = control_toning.brightness(rows)
        drift = jnp.abs(control_toning.brightness(moved) - h) / (1. + h)
    failed = (~sign | ~jnp.isfinite(errors) | (errors > 1.e-8) | ~jnp.isfinite(drift) | (drift > 1.e-10))
    return errors.max(), drift.max(), failed.sum(), sign.all()


def screen(token, theta, points):
    rows = np.vstack((points, checks._probes()))
    error, drift, failed, sign = _recover(token, theta, rows)
    isolated = _isolated(token, theta)
    valid = prior.PARENT.certified(np.asarray(isolated[full.WARP]))
    h, dest, gain, stops, _ = map(np.asarray, checks._ramp((), isolated))
    rates = np.diff(dest) / np.diff(h)
    turn = float(dest[-1] - dest[0])
    passed = (valid and not int(failed) and np.isfinite([dest, gain, stops]).all() and rates.min() > 0.
              and abs(turn - 360.) < 1.e-8 and gain.min() > 0.)
    return {"passed": bool(passed), "tested": len(rows), "failures": int(failed),
            "max_error": float(error) if np.isfinite(error) else None, "sign_preserved": bool(sign),
            ("max_ray_error" if token == "E" else "max_brightness_error"): float(drift) if np.isfinite(drift) else None,
            "turn": turn, "min_rate": float(rates.min()), "max_rate": float(rates.max()),
            "min_gain": float(gain.min()), "max_gain": float(gain.max())}


def curves(token, theta):
    series = checks.curves((), _isolated(token, theta))
    return {name: series[name] for name in _CURVES[token]}
