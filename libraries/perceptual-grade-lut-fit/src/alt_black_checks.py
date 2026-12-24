"""Independent inverse and signed-join probes for the Black Level study."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black as model


_NUMERIC = frozenset(("black-negative-cubic", "black-negative-symmetric", "black-positive-cubic"))
_TOLERANCE = 1.e-8


def _parameters(options, theta):
    if options:
        return theta[model.ENDPOINT], theta[model.FRACTION]
    return model.DEFAULT, .5


def inverse(options, theta, lifted):
    """Recover J_A including the lifted part of the negative branch."""
    m, q = _parameters(options, theta)
    if _NUMERIC.intersection(options):
        def halve(_, bounds):
            left, right = bounds
            mid = .5 * (left + right)
            lower = model.curve(options, theta, mid) < lifted
            return jnp.where(lower, mid, left), jnp.where(lower, right, mid)
        bound = jnp.full_like(lifted, m)
        result = sum(jax.lax.fori_loop(0, 56, halve, (-bound, bound))) * .5
        return jnp.where(jnp.abs(lifted) >= m, lifted, result)

    def root(a, b, c):
        # a x² + b x = c on a branch where b > 0 and x >= 0.
        return 2. * c / (b + jnp.sqrt(jnp.maximum(b**2 + 4. * a * c, 0.)))

    k = model._k(options, q)
    b = theta[model.LEVEL] / m
    y = jnp.clip(lifted / m, -1., 1.)
    y_neg = jnp.minimum(y, b)
    tail = root(b * (2. + .5 * k), 1., y_neg + 1.) - 1.
    center = -root(b * (2. + 1.5 * k), 1. - b * k, b - y_neg)
    negative = jnp.where(y_neg < -.5 + b * (.5 + .125 * k), tail, center)
    y_pos = jnp.maximum(y, b)
    if "black-positive-rational" in options:
        d = k - 2.
        positive = root(b + d, 1. - d * y_pos - 2. * b, y_pos - b)
    else:
        if "black-positive-quadratic" in options:
            q = 0.
        outer = 1. - root(-b / (1. - q**2), 1., 1. - y_pos)
        inner = (y_pos - b) / (1. - b * k)
        positive = jnp.where(inner <= q, inner, outer)
    result = m * jnp.where(y < b, negative, positive)
    return jnp.where(jnp.abs(lifted) >= m, lifted, result)


def _value_and_slope(options, theta, x):
    return jax.jvp(lambda t: model.curve(options, theta, t), (x,), (jnp.ones_like(x),))


@partial(jax.jit, static_argnums=0)
def _measure(options, theta, points):
    m, q = _parameters(options, theta)
    knots = jnp.array([-1., -.5, 0., q, 1.])
    near = m * (knots[:, None] + jnp.array([-1.e-9, 0., 1.e-9]))
    probes = jnp.r_[jnp.linspace(-1.1 * m, 1.1 * m, 1025), near.ravel(),
                    m / 6., m / jnp.sqrt(3.)]
    x = jnp.r_[points[:, 0], probes]
    mapped, slope = _value_and_slope(options, theta, x)
    recovered = inverse(options, theta, mapped)
    errors = jnp.abs(recovered - x) / (1. + jnp.abs(x))
    y, dy = _value_and_slope(options, theta, near)
    joins = jnp.maximum(jnp.ptp(y, axis=1) / m, jnp.ptp(dy, axis=1)).max()
    grad = jax.grad(lambda v: model.curve(options, v, probes).sum())(theta)
    return (jnp.max(errors), jnp.sum(~jnp.isfinite(errors) | (errors > _TOLERANCE)),
            jnp.min(slope), joins, jnp.all(jnp.isfinite(grad)) & jnp.all(jnp.isfinite(slope)),
            len(probes))


def screen(options, theta, points):
    worst, failures, slope, jump, gradients, probes = _measure(options, theta, points)
    m, q = _parameters(options, theta)
    limit, floor = model.maximum(options, m, q), model.minimum(options)
    passed = (not int(failures) and bool(gradients) and float(jump) < 1.e-7
              and float(slope) >= floor - 1.e-10 and 0. <= float(theta[model.LEVEL]) <= float(limit) + 1.e-10)
    return {"passed": passed, "chart": len(points), "synthetic": int(probes), "tolerance": _TOLERANCE,
            "max_error": float(worst) if np.isfinite(worst) else None, "failures": int(failures),
            "inverse": "bisection" if _NUMERIC.intersection(options) else "analytic",
            "gradient_finite": bool(gradients), "max_join_variation": float(jump),
            "min_slope": float(slope), "slope_bound": floor, "level": float(theta[model.LEVEL]),
            "max_level": float(limit), "endpoint": float(m),
            "linear_fraction": None if any(k.startswith("black-positive-") or k == "black-negative-symmetric"
                                           for k in options) else float(q)}


def curves(options, theta):
    x = jnp.linspace(-90., 90., 361)
    y, slope = _value_and_slope(options, theta, x)
    return {"Lifted J_A": [x.tolist(), y.tolist()], "Displacement": [x.tolist(), (y - x).tolist()],
            "Black Level slope": [x.tolist(), slope.tolist()]}
