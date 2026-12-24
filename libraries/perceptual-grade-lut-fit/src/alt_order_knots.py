"""Tone, Black Level and Toning at the continuous landmarks of one processing order."""
import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_model, control_appearance, control_landmarks as anchors, control_toning
from . import stages, tone as mapping


_BASE = control_appearance.FIXED.landmarks


def knots(locations):
    a, b, x, y, z, transition, endpoint, peak, highlight, positive, negative, *splits = locations
    return (jnp.array([0., a, b, 100., peak]), jnp.array([0., x, y, z, 100., highlight]),
            jnp.array([transition]), jnp.array([endpoint]), jnp.array([positive, negative]), jnp.array(splits))


BLACK = ("black-endpoint-shared",)


def settings(theta, knots):
    # Normalize the original Black Level coordinate by the new bound so
    # the minimum slope stays 0.1 for every possible endpoint.
    endpoint, fraction = knots[3][0], knots[4][0]
    bound = alt_black.maximum(BLACK, endpoint, fraction)
    level = theta[alt_black.LEVEL] * (bound / alt_black.maximum(BLACK, alt_black.DEFAULT, .5))
    return (jnp.asarray(theta).at[anchors.TRANSITION].set(knots[2][0])
            .at[alt_black.ENDPOINT].set(endpoint).at[alt_black.FRACTION].set(fraction)
            .at[alt_black.LEVEL].set(level))


def tone(theta, points, knots):
    return control_toning.map_brightness(points, lambda h: anchors.curve(h, theta, _BASE, knots[0]))


def negative_coefficients(k, r):
    # At t = −r match both the value and derivative of the two quadratics.
    # At zero match the positive branch's slope. The most negative derivative
    # of the displacement stays −k for every r, so the lift bound is unchanged.
    outer = (1. + .5 * k * r) / (1. - r)
    inner = (1. + .5 * k * (1. + r)) / r
    return outer, inner


def _black(theta, j, r):
    t = jnp.clip(j / theta[alt_black.ENDPOINT], -1., 0.)
    k = alt_black._k(BLACK, theta[alt_black.FRACTION])
    outer, inner = negative_coefficients(k, r)
    shape = jnp.where(t < -r, outer * (1. + t)**2, 1. - k * t - inner * t**2)
    return jnp.where(j < 0., j + theta[alt_black.LEVEL] * shape, alt_black.curve(BLACK, theta, j))


def black(theta, points, knots):
    j = _black(theta, points[..., 0], knots[4][1])
    return jnp.concatenate((j[..., None], points[..., 1:]), axis=-1)


@jax.jit
def _check_black(theta, points, r):
    m, q = theta[alt_black.ENDPOINT], theta[alt_black.FRACTION]
    near = m * (jnp.array([-1., -r, 0., q, 1.])[:, None] + jnp.array([-1.e-9, 0., 1.e-9]))
    probes = jnp.r_[jnp.linspace(-1.1 * m, 1.1 * m, 1025), near.ravel()]
    x = jnp.r_[points[:, 0], probes]
    y, slope = jax.jvp(lambda j: _black(theta, j, r), (x,), (jnp.ones_like(x),))

    def halve(_, limits):
        lo, hi = limits
        mid = (lo + hi) * .5
        left = _black(theta, mid, r) < y
        return jnp.where(left, mid, lo), jnp.where(left, hi, mid)

    bound = jnp.full_like(y, m)
    recovered = .5 * sum(jax.lax.fori_loop(0, 56, halve, (-bound, bound)))
    errors = jnp.abs(jnp.where(jnp.abs(y) >= m, y, recovered) - x) / (1. + jnp.abs(x))
    max_jump = jnp.ptp(y[-near.size:].reshape(near.shape), axis=1).max() / m
    jump = jnp.maximum(max_jump, jnp.ptp(slope[-near.size:].reshape(near.shape), axis=1).max())
    grad = jax.grad(lambda v, u: _black(v, probes, u).sum(), (0, 1))(theta, r)
    return (errors.max(), jnp.sum(~jnp.isfinite(errors) | (errors > 1.e-8)), slope.min(), jump,
            jnp.all(jnp.isfinite(jnp.r_[grad[0], grad[1], slope])), len(probes))


def check_black(theta, points, knots):
    m, (q, r) = float(knots[3][0]), map(float, knots[4])
    worst, failures, slope, jump, finite, probes = _check_black(theta, points, r)
    level = float(theta[alt_black.LEVEL])
    bound, floor = alt_black.maximum(BLACK, m, q), alt_black.minimum(BLACK)
    j = np.asarray(points[:, 0])
    return {"passed": bool(not failures and finite and slope >= floor - 1.e-10 and jump < 1.e-7
                           and 0. <= level <= bound + 1.e-10),
            "chart": len(points), "synthetic": int(probes), "tolerance": 1.e-8,
            "max_error": float(worst), "failures": int(failures), "inverse": "bisection",
            "gradient_finite": bool(finite), "max_join_variation": float(jump),
            "min_slope": float(slope), "slope_bound": floor, "level": level, "max_level": bound,
            "endpoint": m, "linear_fraction": q, "negative_fraction": r,
            "negative_support": int(np.count_nonzero((j > -m) & (j < 0.)))}


def advance(token, theta, points, knots):
    if token == "B":
        return black(theta, points, knots)
    if token == "T":
        return alt_model.follow(theta, *tone(theta, points, knots))
    if token == "N":
        return anchors.tint(points, theta, _BASE, knots[1])
    raise ValueError("Expected Tone, Black Level or Toning")


def inverse_tone(theta, y, knots):
    # Invert the exact curve at the learned locations. Bracket the root
    # independently of the original input, including the linear upper tail.
    source = jnp.r_[0., mapping._neutral_j(jnp.r_[theta[9:11], mapping.INPUT_WHITE_NITS, theta[11]]) * 100.]
    # Source joins are guarded to a minimum spacing of 0.1 J_A.
    for i in range(1, len(source)):
        source = source.at[i].set(jnp.maximum(source[i], source[i - 1] + .1))
    floor = jnp.min(jnp.diff(knots[0]) / jnp.diff(source))
    high = source[-1] + y / floor

    def halve(_, limits):
        lo, hi = limits
        mid = (lo + hi) * .5
        left = anchors.curve(mid, theta, _BASE, knots[0]) < y
        return jnp.where(left, mid, lo), jnp.where(left, hi, mid)

    h = .5 * sum(jax.lax.fori_loop(0, 62, halve, (jnp.zeros_like(y), high)))
    return jnp.where(y == 0., 0., h)


@jax.jit
def _check_tone(theta, points, knots):
    source = jnp.r_[0., mapping._neutral_j(jnp.r_[theta[9:11], mapping.INPUT_WHITE_NITS, theta[11]]) * 100.]
    x = jnp.r_[source, knots[0], jnp.linspace(0., 400., 201)]
    j = jnp.repeat(jnp.r_[-x, x], 3)
    c = jnp.tile(jnp.array([0., .05, 120.]), 2 * len(x))
    rows = jnp.vstack((points, jnp.column_stack((j, .6 * c, -.8 * c))))
    mapped, elasticity = tone(theta, rows, knots)
    y = control_toning.brightness(mapped)
    h = inverse_tone(theta, y, knots)
    gain = mapping.ray_gain(mapped[:, 0], mapping.HK * stages._chroma(mapped[:, 1:]),
                            jnp.where(y == 0., 1., h), y == 0.)
    error = jnp.max(jnp.abs(mapped * gain[:, None] - rows) / (1. + jnp.abs(rows)))
    return error, elasticity.min()


def check_tone(theta, points, knots):
    error, rate = map(float, _check_tone(theta, points, knots))
    return {"passed": bool(np.isfinite([error, rate]).all() and error <= 1.e-8 and rate > 0.),
            "max_error": error, "min_elasticity": rate}


@jax.jit
def _check_toning(theta, points, knots):
    sides = knots[1][1:, None] + jnp.array([-1.e-7, 1.e-7])
    j = jnp.r_[sides.ravel(), -sides.ravel(), 0.]
    rows = jnp.vstack((points, jnp.column_stack((j, j * 0., j * 0.))))
    moved = advance("N", theta, rows, knots)
    recovered = advance("N", theta.at[_BASE.colors].set(-theta[_BASE.colors]), moved, knots)
    jumps = moved[len(points):-1, 1:].reshape((-1, 2, 2))
    return (jnp.max(jnp.abs(recovered - rows) / (1. + jnp.abs(rows))),
            jnp.max(jnp.abs(jumps[:, 1] - jumps[:, 0])), jnp.all(moved[:, 0] == rows[:, 0]))


def check_toning(theta, points, knots, weights=None):
    # Translation depends on J_A alone and leaves J_A intact. Its determinant is one.
    error, jump, same = _check_toning(theta, points, knots)
    return {"passed": bool(same and error <= 1.e-8 and jump < 1.e-3),
            "max_error": float(error), "max_join_jump": float(jump), "determinant": 1.}
