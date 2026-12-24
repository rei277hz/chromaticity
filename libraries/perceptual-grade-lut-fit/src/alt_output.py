"""Display-only AP1 deficit curves and reduced cyan, magenta and yellow controls."""
import jax.numpy as jnp
import numpy as np

from . import ap1_guard, chart, control_density as density


OPTIONS = {
    "peak-smooth": ("peak", "Smooth peak", "Reference = Σ positive RGB⁸ / Σ positive RGB⁷.", 4),
    "coupled": ("coupling", "Coupled deficits", "Apply the largest relative lift to all hard-clipped deficits.", 2),
    "power-half": ("shoulder", "Square-root shoulder", "Set p = ½. Use square roots and a squared denominator.", -3),
    "power-one": ("shoulder", "Rational shoulder", "Set p = 1. Compress x to x / (1 + k x).", -5),
    "power-two": ("shoulder", "Algebraic shoulder", "Set p = 2. Compress x to x / √(1 + k x²).", -4),
    "shoulder-poly": ("shoulder", "Quadratic shoulder", "Join two quadratics at zero input, tangent to both tails.", -3),
    "power-extended": ("shoulder", "Extended Roll-off", "Lower the minimum p from 0.5 to 0.25.", 0),
    "share-threshold": ("cmy", "One Threshold", "Use one threshold for all channels and three independent limits.", 0),
    "share-limit": ("cmy", "One Limit", "Use one limit for all channels and three independent thresholds.", 0),
    "limit-only": ("cmy", "Limits only", "Fix all thresholds at 0.8 and edit three limits.", -1),
    "threshold-only": ("cmy", "Thresholds only", "Fix all limits at 2 and edit three thresholds.", -1),
    "cmy-amount": ("cmy", "Three amounts", "For each amount a, threshold = 1 − 0.8a, limit = 1 + a.", 1),
}
DIAGNOSTIC = ()
_FIXED = {"power-half": .5, "power-one": 1., "power-two": 2., "shoulder-poly": None}
_OUTPUT = density.OUTPUT
_T = slice(_OUTPUT.start, _OUTPUT.start + 3)
_L = slice(_T.stop, _T.stop + 3)
_P = _L.stop
_POWER_RESET = density.RESET[_P]
_POWER_ORIGIN = (_POWER_RESET - .25) / 3.75


def compatible(options):
    return not {"limit-only", "threshold-only", "cmy-amount"}.intersection(options) or bool(_FIXED.keys() & set(options))


def configure(options, names, reset, active):
    for opt in options:
        if opt in _FIXED:
            active[_P] = False
            if _FIXED[opt] is not None:
                reset[_P] = _FIXED[opt]
        elif opt in ("share-threshold", "share-limit"):
            slot = _T if opt == "share-threshold" else _L
            names[slot.start] = "output_shared_" + opt.split("-")[1]
            active[slot.start + 1:slot.stop] = False
        elif opt == "threshold-only":
            reset[_T], reset[_L], active[_L] = 1., 2., False
        elif opt in ("limit-only", "cmy-amount"):
            active[_T] = False
            if opt == "cmy-amount":
                names[_L] = ["output_" + name + "_amount" for name in ("cyan", "magenta", "yellow")]
                reset[_L] = 0.


def start(options, z, origin):
    if "power-extended" in options:
        # Encode reset directly so a bypassed Output decodes bit-for-bit
        # identically in an open XYZ combination.
        z[_P] = _POWER_ORIGIN if origin else (.25 + 3.5 * z[_P]) / 3.75
    if "share-threshold" in options:
        z[_T.start] = z[_T].mean()
    if "share-limit" in options:
        z[_L.start] = z[_L].mean()
    if "threshold-only" in options:
        # Preserve the hard clip of a reset draw by setting the width to zero.
        z[_T] = np.where(z[_L] == 0., 1., z[_T])


def decode(options, z, theta):
    if "power-extended" in options:
        theta = theta.at[_P].set(_POWER_RESET + 3.75 * (z[_P] - _POWER_ORIGIN))
    if "cmy-amount" in options:
        theta = theta.at[_L].set(z[_L])
    return theta


def parameters(options, theta):
    thresholds, limits = theta[_T], theta[_L]
    if "share-threshold" in options:
        thresholds = jnp.repeat(thresholds[:1], 3)
    elif "share-limit" in options:
        limits = jnp.repeat(limits[:1], 3)
    elif "cmy-amount" in options:
        thresholds, limits = 1. - .8 * limits, 1. + limits
    return thresholds, limits, theta[_P]


def _reference(rgb):
    # Normalization cancels analytically and bounds every power's input by one.
    peak = jnp.max(rgb, axis=-1, keepdims=True)
    x = jnp.maximum(rgb, 0.) / jnp.where(peak > 0., peak, 1.)
    x2 = x * x
    x4 = x2 * x2
    a = jnp.sum(x4 * x4, axis=-1, keepdims=True)
    b = jnp.sum(x4 * x2 * x, axis=-1, keepdims=True)
    return peak * (a / jnp.where(b > 0., b, 1.))


def _shoulder(options, w, r, x, p):
    """Return the amount to subtract from the shoulder entry level w."""
    if "power-one" in options:
        return x / (1. + (r / (w + r)) * (x / w))
    h = w / (w + r)
    if "power-half" in options:
        d = 1. + (1. - jnp.sqrt(h)) * jnp.sqrt(x / w)
        return x / (d * d)
    if "power-two" in options:
        q = x / w
        return x / jnp.sqrt(1. + (1. - h * h) * q * q)
    if "shoulder-poly" in options:
        # Integrate a piecewise linear slope declining from 1 to h to 0.
        # Clamp the inactive side before the division as r or w can be tiny.
        a = jnp.minimum(x, w)
        b = (w + r - jnp.maximum(x, w)) / r
        left = a * (1. - .5 * (1. - h) * a / w)
        right = w * (1. - .5 * (1. - h) * b * b)
        return jnp.where(x <= w, left, right)
    return x / (1. + (1. - h**p) * (x / w)**p)**(1. / p)


def compress(options, theta, rgb):
    thresholds, limits, p = parameters(options, theta)
    if not ({"peak-smooth", "coupled", *_FIXED} & set(options)):
        return ap1_guard.compress(rgb, thresholds, limits, p)
    peak = _reference(rgb) if "peak-smooth" in options else jnp.max(rgb, axis=-1, keepdims=True)
    w, r = 1. - thresholds, limits - 1.
    active = ((peak > 0.) & (w > 0.) & (r > 0.) & (rgb < peak * w) & (rgb > -peak * r))
    x = w - jnp.where(active, rgb, 0.) / jnp.where(active, peak, 1.)
    active &= x > 0.
    shoulder = _shoulder(options, jnp.where(active, w, 1.), jnp.where(active, r, 1.),
                         jnp.where(active, x, 1.), p)
    hard = jnp.maximum(rgb, 0.)
    result = jnp.where(active, jnp.maximum(hard, peak * (w - shoulder)), hard)
    if "coupled" in options:
        deficit = jnp.maximum(peak - hard, 0.)
        lift = (result - hard) / jnp.where(deficit > 0., deficit, 1.)
        result = hard + deficit * jnp.max(lift, axis=-1, keepdims=True)
    return result


def apply(options, theta, points):
    return compress(options, theta, ap1_guard.decode(chart.close(points)))
