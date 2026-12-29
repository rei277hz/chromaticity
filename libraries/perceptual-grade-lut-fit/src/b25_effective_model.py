"""Trace and isolate A02_1000 Appearance on the signed open chart."""
import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import isotonic_regression

from . import alt_order_knots, chart, control_appearance as app, control_density, control_model, f9_model, stages
from .a02_highlights import A02_1000 as DESIGN
from .b25_saturation_diagnostics import saturation


_SCALE = stages.chroma_slope.SATURATION_AXIS_SCALE
_EDITS = {
    "contrast": (app.CONTRAST,),
    "gain": (app.PIVOT,),  # The A02 design uses the old pivot slot for saturation stops.
    "compression": (app.STRENGTH,),
    "slope": (app.SLOPE,),
    "follow": (app.FOLLOW,),
    "global": (app.CONTRAST, app.PIVOT, app.STRENGTH),
}


def ablate(theta, key):
    """Reset only the indicated controls on a decoded, unprepared A02 vector."""
    ids = list(_EDITS[key])
    return jnp.asarray(theta).at[jnp.array(ids)].set(DESIGN.reset[ids])


def onset(theta):
    """Pull the post-Saturation knee back through gain and both contrast branches."""
    raw = stages.chroma_slope.raw_saturation
    knee = raw(float(theta[app.KNEE])) / 2.**float(theta[app.PIVOT])
    p = raw(DESIGN.locations[10])
    a = float(theta[app.CONTRAST])
    if knee < p:
        radius = a * knee / (1. + (a - 1.) * knee / p)
    else:
        radius = p + (knee - p) / a
    return radius / math.hypot(radius, _SCALE)


def _settings(theta):
    if DESIGN.order != "XTBNSCE":
        raise ValueError("Unexpected A02 stage order")
    knots = alt_order_knots.knots(DESIGN.locations)
    return f9_model.settings(theta, knots, DESIGN), knots


def _global_stages(controls, points, knots):
    contrast = f9_model.advance("S", ablate(controls, "gain"), points, knots, DESIGN)
    saturated = f9_model.advance("S", controls, points, knots, DESIGN)
    compressed = f9_model.advance("C", controls, saturated, knots, DESIGN)
    return contrast, saturated, compressed


@jax.jit
def global_stages(theta, points):
    """Apply the fitted Appearance steps to arbitrary incoming chart rays."""
    controls, knots = _settings(theta)
    return _global_stages(controls, points, knots)


@jax.jit
def trace(theta, scene):
    """Return Appearance's input and three successive outputs on AP1 source colors."""
    controls, knots = _settings(theta)
    points = control_model.enter(controls, scene)
    for token in DESIGN.order.split("S")[0]:
        points = f9_model.advance(token, controls, points, knots, DESIGN)
    return (points, *_global_stages(controls, points, knots))


@jax.jit
def finish(theta, points):
    """Replay the remaining Warp exposure and open output to the XYZ score domain."""
    controls, knots = _settings(theta)
    points = f9_model.advance("E", controls, points, knots, DESIGN)
    rgb = stages.output(chart.close(points), controls[control_density.OUTPUT], limit_to_gamut=False)
    return control_model.score_rgb(rgb, "xyz")[1]


def project(q_in, q_out, weights):
    """Fit a monotone q response to the supplied training rows, without a target LUT."""
    x, y, w = (np.asarray(v, dtype=float) for v in (q_in, q_out, weights))
    if (x.ndim != 1 or y.shape != x.shape or w.shape != x.shape
            or not np.all(np.isfinite(w) & (w >= 0.))
            or not np.all((x >= 0.) & (x <= 1.) & (y >= 0.) & (y <= 1.))):
        raise ValueError("Expected paired normalized saturations and nonnegative weights")
    # Neutral and the zero-lightness rim have fixed responses. Collapse tied
    # abscissae to avoid giving their input order any influence on the fit.
    keep = (w > 0.) & (x > 0.) & (x < 1.)
    if not np.any(keep):
        raise ValueError("Expected training mass inside the saturation axis")
    knots, inverse = np.unique(x[keep], return_inverse=True)
    mass = np.bincount(inverse, weights=w[keep])
    means = np.bincount(inverse, weights=w[keep] * y[keep]) / mass
    # The terminal interval needs a positive slope for finite chroma at
    # nonzero J_A, even when an observed q has rounded all the way to 1.
    fit = np.minimum(isotonic_regression(means, weights=mass).x, np.nextafter(1., 0.))
    return dict(input=np.r_[0., knots, 1.].tolist(), output=np.r_[0., fit, 1.].tolist())


def substitute(before, after, projection=None, *, fixed_ja=False):
    """Combine native or projected saturation with native or unchanged signed J_A."""
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    ja = before[..., 0] if fixed_ja else after[..., 0]
    if projection is None:
        # Scale along the exact output ray. This is stable even when the
        # normalized saturation rounds to one for a nonzero lightness.
        factor = np.divide(ja, after[..., 0], out=np.ones_like(ja), where=after[..., 0] != 0.)
        ab = after[..., 1:] * factor[..., None]
    else:
        x, y = np.asarray(projection["input"]), np.asarray(projection["output"])
        position = saturation(before)
        q = np.interp(position, x, y)
        # For C >> |J_A| the incoming q may round to 1. On the final
        # interpolation interval, (1-q_out) / (1-q_in) is exactly the
        # terminal slope. Cancel these small factors in the chroma ratio.
        slope = (1. - y[-2]) / (1. - x[-2])
        tail = (position >= x[-2]) & (position > 0.) & (before[..., 0] != 0.)
        c = _SCALE * np.abs(ja) * q / np.sqrt(np.where(tail | (ja == 0.), 1., (1. - q) * (1. + q)))
        old = np.hypot(before[..., 1], before[..., 2])
        factor = np.divide(c, old, out=np.zeros_like(old), where=old > 0.)
        tail_gain = (ja / np.where(tail, before[..., 0], 1.)) * (q / np.where(tail, position, 1.))
        factor = np.where(tail, tail_gain * np.sqrt((1. + position) / ((1. + q) * slope)), factor)
        # At zero J_A all nonzero chromas have q = 1, so q alone cannot
        # recover their magnitude. Retain native compression on this rim.
        ab = np.where((ja == 0.)[..., None], after[..., 1:], before[..., 1:] * factor[..., None])
    return np.concatenate((ja[..., None], ab), axis=-1)
