"""Test destination-hue lookup and smaller control sets on the fixed six-hue Warp."""
from functools import partial
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_warp as warp_model, alt_warp_angle as angle_law, alt_warp_checks as checks
from . import alt_warp_gain as gains, control_density as density
from . import control_hue as prior, control_protection, full, stages, warp


OPTIONS = {
    "destination-exposure": ("warp-reference", "Exposure by destination",
                             "Read Exposure at the mapped hue, Density at the input hue.", 2),
    "destination-density": ("warp-reference", "Density by destination",
                            "Read Density and its midpoint edit at the mapped hue, Exposure at the input hue.", 2),
    "destination-both": ("warp-reference", "Both by destination",
                         "Read Exposure, Density and Midpoint Density at the mapped hue.", 2),
    "drop-exposure": ("warp-exposure", "No per-hue Exposure",
                      "Remove all six Exposure edits and their Neutral Protection.", -4),
    "drop-midpoint-hue": ("warp-midpoint-hue", "No Midpoint Hue",
                          "Fix every destination sector split at half its angular span.", -1),
    "drop-midpoint-density": ("warp-midpoint-density", "No Midpoint Density",
                              "Remove the midpoint bell from every Density interval.", -2),
}
DIAGNOSTIC = warp_model.DIAGNOSTIC
_DESTINATION = tuple(key for key in OPTIONS if key.startswith("destination-"))
_GROUPS = np.arange(full.WARP.start, full.WARP.stop - 1).reshape(6, 5)
_DROPS = {
    "drop-exposure": np.r_[_GROUPS[:, 0], full.WARP.stop - 1],
    "drop-midpoint-hue": _GROUPS[:, 4],
    "drop-midpoint-density": _GROUPS[:, 3],
}
INITIAL = tuple((key,) for key in _DESTINATION) + tuple(
    tuple(sorted(combo)) for n in range(1, 4) for combo in combinations(_DROPS, n)
) + gains.INITIAL + angle_law.INITIAL
OPTIONS.update(warp_model.OPTIONS | gains.OPTIONS | angle_law.OPTIONS)


def compatible(options):
    chosen = set(options)
    if not chosen <= OPTIONS.keys() or chosen.intersection(DIAGNOSTIC):
        return False
    factors = [OPTIONS[key][0] for key in options]
    if len(set(factors)) != len(options) or not angle_law.compatible(options):
        return False
    if not gains.compatible(tuple(k for k in options if k in gains.OPTIONS or k in warp_model.OPTIONS)):
        return False
    if "drop-exposure" in chosen and (chosen.intersection(("destination-exposure", "destination-both"))
                                      or any(k.startswith("exposure-") for k in options)
                                      or "density-protect" in chosen):
        return False
    if "drop-midpoint-density" in chosen and {"density-bell", "density-trim"}.intersection(factors):
        return False
    return not ("drop-midpoint-hue" in chosen and chosen.intersection(("hue-tight", "hue-wide")))


def configure(options, names, reset, active):
    for key in options:
        if key in _DROPS:
            active[_DROPS[key]] = False


def start(options, z, origin):
    warp_model.start(options, z, origin)
    for key in options:
        if key in _DROPS:
            z[_DROPS[key]] = prior.BASELINE.origin[_DROPS[key]]


def decode(options, z, theta):
    # Design.decode has already assigned the exact native reset to every inactive slider.
    return theta


def _shape(options, anchors, i, t, destination):
    """Destination controls stay on the fixed named grid after the angular edit."""
    if not any(k in _DESTINATION for k in options):
        return gains.shape(options, anchors, i, t)
    target = warp.sector_fraction(destination)
    moved = gains.shape(options, anchors, *target)
    if "destination-both" in options:
        return moved
    original = gains.shape(options, anchors, i, t)
    if "destination-exposure" in options:
        return original[0], moved[1]
    return moved[0], original[1]


def apply(options, theta, points):
    if set(options) <= _DROPS.keys():
        return warp_model.apply((), theta, points)
    controls = theta[full.WARP]
    anchors = controls[:-1].reshape(6, 5)
    a, b = points[..., 1], points[..., 2]
    chromatic = (a != 0.) | (b != 0.)
    hue = jnp.rad2deg(jnp.arctan2(b, jnp.where(chromatic, a, 1.)))
    i, t = warp.sector_fraction(hue, jnp.asarray(warp_model._ANGLES))
    rotation = anchors[i, 2] + (angle_law.hue_segment(options, anchors, i, t) - 60. * t)
    gain, stops = _shape(options, anchors, i, t, hue + rotation)
    weight = control_protection.weight(points, controls[-1], "current")
    if "density-protect" in options:
        gain = 1. / jnp.sqrt(1. - weight + weight / gain**2)
    angle = jnp.deg2rad(rotation)
    x, y = gain * jnp.cos(angle), gain * jnp.sin(angle)
    ab = jnp.stack((x * a - y * b, y * a + x * b), axis=-1)
    edited = density.preserve(points[..., 0], points[..., 1:], ab)
    return edited * jnp.exp2(stops * weight)[..., None]


def inverse(options, theta, output):
    if set(options) <= _DROPS.keys():
        return checks.inverse((), theta, output)
    controls = theta[full.WARP]
    anchors = controls[:-1].reshape(6, 5)
    chroma = stages._chroma(output[..., 1:])
    hue = jnp.rad2deg(jnp.arctan2(output[..., 2], jnp.where(chroma > 0., output[..., 1], 1.)))
    i, t = angle_law.source(options, anchors, hue)
    gain, stops = _shape(options, anchors, i, t, hue)
    weight = checks._inverse_weight(options, output, controls[-1], gain)
    if "density-protect" in options:
        gain = 1. / jnp.sqrt(1. - weight + weight / gain**2)
    scale = jnp.exp2(-stops * weight)
    angle = jnp.deg2rad(30. + 60. * (i + t))
    ab = (chroma * scale / gain)[..., None] * jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=-1)
    before = output * scale[..., None]
    return density.preserve(before[..., 0], before[..., 1:], ab)


@partial(jax.jit, static_argnums=0)
def _recover(options, theta, rows):
    out = apply(options, theta, rows)
    recovered = inverse(options, theta, out)
    errors = jnp.max(jnp.abs(recovered - rows) / (1. + jnp.abs(rows)), axis=-1)
    bad = ~jnp.isfinite(errors) | (errors > 1.e-8)
    return errors.max(), bad.sum(), jnp.all(jnp.sign(rows[:, 0]) == jnp.sign(out[:, 0]))


@partial(jax.jit, static_argnums=0)
def _ramp(options, theta):
    anchors = theta[full.WARP][:-1].reshape(6, 5)
    h = jnp.linspace(0., 360., 7201)
    i, t = warp.sector_fraction(h)
    span = jnp.mod(60. + jnp.roll(anchors[:, 2], -1) - anchors[:, 2], 360.)
    start = jnp.cumsum(jnp.r_[0., span[:-1]]) + anchors[0, 2] + 30.
    dest = start[i] + angle_law.hue_segment(options, anchors, i, t) - jnp.where(h < 30., 360., 0.)
    gain, stops = _shape(options, anchors, i, t, dest)
    bell = gains.bell(options, t)
    if "destination-density" in options or "destination-both" in options:
        bell = gains.bell(options, warp.sector_fraction(dest)[1])
    if "drop-midpoint-density" in options:
        bell = jnp.zeros_like(bell)
    return h, dest, gain, stops, bell


def screen(options, theta, points):
    if set(options) <= _DROPS.keys():
        result = checks.screen((), theta, points)
        if "drop-midpoint-density" in options:
            result.pop("bell_fwhm_deg")
    else:
        rows = np.vstack((points, checks._probes()))
        error, failed, sign = _recover(options, theta, rows)
        h, dest, gain, stops, _ = map(np.asarray, _ramp(options, theta))
        rates = np.diff(dest) / np.diff(h)
        turn = float(dest[-1] - dest[0])
        passed = (not int(failed) and bool(sign) and rates.min() > 0. and gain.min() > 0.
                  and abs(turn - 360.) < 1.e-8 and np.isfinite([dest, gain, stops]).all())
        result = {"passed": bool(passed), "tested": len(rows), "failures": int(failed),
                  "max_error": float(error) if np.isfinite(error) else None, "sign_preserved": bool(sign),
                  "turn": turn, "min_rate": float(rates.min()), "max_rate": float(rates.max()),
                  "min_gain": float(gain.min()), "max_gain": float(gain.max())}
    fixed = all(np.array_equal(theta[indices], prior.BASELINE.reset[indices])
                for key, indices in _DROPS.items() if key in options)
    result["fixed_at_reset"] = fixed
    result["passed"] &= fixed and prior.PARENT.certified(np.asarray(theta[full.WARP]))
    return result


def curves(options, theta):
    h, dest, gain, stops, bell = map(np.asarray, _ramp(options, theta))
    shift = dest - h
    shift -= 360. * np.rint(np.median(shift) / 360.)
    return {key: [h[::20].tolist(), values[::20].tolist()] for key, values in (
        ("Hue shift (°)", shift), ("Hue rate", np.gradient(dest, h)), ("Radial gain", gain),
        ("Exposure (EV)", stops), ("Midpoint weight", bell))}
