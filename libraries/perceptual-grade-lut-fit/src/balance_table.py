"""Reversible lookup for the original integrated Tone and separate Shadow Contrast.

Uniform input cells share their values and positive derivatives. In output
space, choose a power-of-two bin width no greater than the shortest cell.
A prefix sum then locates the inverse segment with one boundary comparison.
"""
from collections import Counter
from functools import lru_cache, partial
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import control_appearance as appearance, control_landmarks as anchors, control_toning
from . import stages, tone as mapping, warp_cost, warp_pipeline


SCALAR_LIMIT = 1.e-5
ROUNDTRIP_LIMIT = 1.e-8
CELLS = tuple(2**k for k in range(8, 15))


class Table(NamedTuple):
    values: np.ndarray
    slopes: np.ndarray
    step: np.ndarray
    shadow: np.ndarray
    scale: np.ndarray
    directory: np.ndarray


def _source(theta):
    return jnp.stack([theta[9], theta[10], mapping.INPUT_WHITE_NITS, theta[11]])


def _knots(source):
    levels = [0.]
    for x in mapping._neutral_j(source):
        levels.append(jnp.maximum(x, levels[-1] + .001))
    return 100. * jnp.stack(levels)


def _integrated(theta, target, x):
    return mapping._curve(x, _source(theta), 0., theta[anchors.FIT], target=target / 100., extended=True)


@partial(jax.jit, static_argnums=2)
def _sample(theta, target, cells):
    # At t >= 1 + 48w the original integrals are constant. The derivative
    # here is the slope of the analytic tail, which extends without clipping.
    span = _knots(_source(theta))[-1]
    step = (span * (1. + 48. * .05 * jnp.exp2(-theta[anchors.FIT]))) / cells
    grid = jnp.arange(cells + 1, dtype=theta.dtype) * step
    values, slopes = jax.jvp(lambda x: _integrated(theta, target, x), (grid,), (jnp.ones_like(grid),))
    shadow = jnp.stack((target[1], target[2], jnp.exp2(theta[anchors.SHADOW])))
    return values.at[0].set(0.), slopes, step, shadow


def _pack(samples, dtype):
    values, slopes, step, shadow = (np.asarray(x, dtype=dtype) for x in samples)
    gap = np.min(np.diff(values))
    if (not np.isfinite(gap) or gap <= 0. or not np.isfinite(slopes).all() or np.min(slopes) <= 0.
            or not np.isfinite(step) or step <= 0. or values[0] != 0. or not np.isfinite(shadow).all()
            or not 0. < shadow[0] < shadow[1] or shadow[2] <= 0.):
        raise ValueError("Integrated Tone requires finite, strictly increasing knots and positive slopes")
    # Multiplication by this power of two is exact in either precision. Form
    # the directory from the stored knots, including their rounding to fp32.
    scale = np.asarray(math.ldexp(1., 1 - math.frexp(float(gap))[1]), dtype=dtype)
    bins = 1 + int(values[-1] * scale)
    if bins > 2**23:
        raise ValueError("Reverse directory exceeds the study allocation limit")
    ids = np.floor(values[1:-1] * scale).astype(np.int32)
    counts = np.bincount(ids, minlength=bins)
    if counts.max() > 1:
        raise ValueError("More than one inverse boundary in an output bin")
    directory = np.empty(bins, dtype=np.int32)
    directory[0] = 0
    np.cumsum(counts[:-1], out=directory[1:], dtype=np.int32)
    return Table(values, slopes, step, shadow, scale, directory)


def build(theta, target, cells, *, dtype=np.float64):
    """Prepare a grade outside the pixel kernel. Rounding precedes indexing."""
    if cells not in CELLS or dtype not in (np.float32, np.float64):
        raise ValueError("Expected 256 to 16384 power-of-two cells and float32 or float64")
    samples = _sample(jnp.asarray(theta, dtype=jnp.float64), jnp.asarray(target, dtype=jnp.float64), cells)
    return _pack(samples, dtype)


def pad(table, directory_size):
    """Share a JIT shape across fits without changing the live reverse index."""
    n = directory_size - len(table.directory)
    if n < 0:
        raise ValueError("Cannot truncate the reverse directory")
    return table._replace(directory=np.pad(table.directory, (0, n), mode="edge"))


def _segment(xp, unit, secant, left, right, inverse):
    """Monotone rational quadratic and its forward derivative in physical units."""
    if inverse:
        # Positive discriminant even near a nearly linear or very flat end.
        offset = left * (1. - unit) - right * unit
        b = offset + 2. * secant * unit
        root = xp.sqrt(offset**2 + 4. * secant**2 * unit * (1. - unit))
        positive = b >= 0.
        t = xp.where(positive, 2. * secant * unit, root - b) / xp.where(
            positive, b + root, 2. * (secant - b))
    else:
        t = unit
    cross = t * (1. - t)
    den = secant + (left + right - 2. * secant) * cross
    slope = (secant / den)**2 * (right * t**2 + 2. * secant * cross + left * (1. - t)**2)
    return (t if inverse else (secant * t**2 + left * cross) / den), slope


def _shadow(xp, shadow, h, inverse):
    # Only the two intervals touching the Shadows knot differ from identity.
    mid, end, rate = shadow
    low = h < mid
    one = xp.ones_like(rate)
    origin = xp.where(low, xp.zeros_like(mid), mid)
    width = xp.where(low, mid, end - mid)
    unit = xp.minimum((h - origin) / width, 1.)
    t, slope = _segment(xp, unit, one, xp.where(low, one, rate), xp.where(low, rate, one), inverse)
    return xp.where(h >= end, h, origin + t * width), xp.where(h >= end, 1., slope)


def _lookup(xp, table, h, inverse):
    y, d, step, _, scale, directory = table
    cells = len(y) - 1
    end = step * cells
    if inverse:
        index = xp.floor(xp.minimum(h, y[-1]) * scale).astype(xp.int32)
        candidate = directory[index]
        # At most one interior boundary belongs to this bin. A value exactly
        # on that boundary selects its right segment, just as in forward.
        i = xp.minimum(candidate + (h >= y[candidate + 1]).astype(xp.int32), cells - 1)
    else:
        position = xp.minimum(h / step, cells)
        i = xp.minimum(xp.floor(position).astype(xp.int32), cells - 1)
    start = y[i]
    height = y[i + 1] - start
    unit = xp.minimum((h - start) / height, 1.) if inverse else position - i.astype(h.dtype)
    t, slope = _segment(xp, unit, height / step, d[i], d[i + 1], inverse)
    if inverse:
        value = (i.astype(h.dtype) + t) * step
        tail = end + (h - y[-1]) / d[-1]
        outside = h >= y[-1]
    else:
        value = start + t * height
        tail = y[-1] + (h - end) * d[-1]
        outside = h >= end
    return xp.where(outside, tail, value), xp.where(outside, d[-1], slope)


def _evaluate(xp, table, h, inverse):
    if inverse:
        unshaped, shape = _shadow(xp, table.shadow, h, True)
        x, slope = _lookup(xp, table, unshaped, True)
        y = h
    else:
        x = h
        remapped, slope = _lookup(xp, table, x, False)
        y, shape = _shadow(xp, table.shadow, remapped, False)
    black = h == 0.
    elasticity = xp.where(black, 1., x * slope * shape / xp.where(black, 1., y))
    return (x if inverse else y), elasticity


def evaluate(table, h, *, inverse=False):
    """Return the scalar mapping and forward elasticity in either direction."""
    table = Table(*map(jnp.asarray, table))
    h = jnp.asarray(h, dtype=table.values.dtype)
    value, e = _evaluate(jnp, table, jnp.abs(h), inverse)
    return jnp.where(h < 0., -value, value), e


def tone(theta, points, target, table, *, forward_table, inverse, follow):
    """Preserve signed chart rays and the analytic training gradients."""
    theta, target = jnp.asarray(theta), jnp.asarray(target)

    def curve(x):
        return anchors.curve(x, theta, warp_pipeline._BASE, target)

    if not forward_table and not inverse:
        if follow:
            output, e = control_toning.map_brightness(points, curve)
            return appearance.follow(output, e, theta, "stronger")
        h = control_toning.brightness(points)
        mapped = curve(h)
    else:
        h = control_toning.brightness(points)
        table = Table(*map(jnp.asarray, table))
        mapped, e = _evaluate(jnp, table, h.astype(table.values.dtype), inverse)
        if inverse and follow:
            if not forward_table:
                # The analytic forward follows the true slope. Recompute it
                # at the recovered input without solving for that input again.
                x = jnp.where(h == 0., 1., mapped)
                value, tangent = jax.jvp(curve, (x,), (x,))
                e = jnp.where(h == 0., 1., tangent / value)
            points = appearance.follow(points, e, theta, "stronger", inverse=True)
    black = h == 0.
    gain = mapping.ray_gain(points[..., 0], mapping.HK * stages._chroma(points[..., 1:]),
                            jnp.where(black, 1., mapped), black)
    result = points * gain[..., None]
    if follow and not inverse:
        return appearance.follow(result, e, theta, "stronger")
    return result


@lru_cache(maxsize=None)
def _sample_counts(cells):
    # Trace the same live value and derivative computations as build().
    theta = jnp.zeros(1 + max(anchors.SHADOW, anchors.FIT), dtype=jnp.float64)
    graph = jax.make_jaxpr(lambda p, unused: _sample(p, jnp.ones(5), cells))(theta, 0.)
    return sum((fixed for fixed, _ in warp_cost._trace(graph).values()), Counter())


def setup(table):
    """Setup operator profile plus live storage, excluding temporary histograms."""
    cells, bins = len(table.values) - 1, len(table.directory)
    # First differences and minimum, exponent/size selection, scaled indices,
    # histogram increment and prefix sums. Validation checks are offline.
    counts = _sample_counts(cells) + Counter(
        arithmetic=cells + cells - 1 + 4 + 3 * (cells - 1) + bins - 1,
        lookup=cells - 1)
    scalars = 2 * (cells + 1) + 5  # two endpoint fields, step, shadow triplet, scale
    return {**warp_cost._profile(counts), "cells": cells, "bins": bins,
            "bytes": scalars * 4 + bins * 4, "bytes64": scalars * 8 + bins * 4,
            "directory_bytes": bins * 4}


def _probes(theta, domain, cells, dense):
    """Cover every cell, source transitions, float32 rounding and the tail."""
    theta = np.asarray(theta)
    source = np.r_[0., anchors.neutral(mapping.input_nits(theta[9:12]))]
    for i in range(1, len(source)):
        source[i] = max(source[i], source[i - 1] + .1)
    width = .05 * np.exp2(-theta[anchors.FIT]) * source[-1]
    near = np.maximum(0., source[:, None] + width * np.linspace(-3., 3., 257 if dense else 17))
    uniform = np.linspace(0., domain, cells * (16 if dense else 2) + 1)
    transitions = np.r_[near.ravel(), source, domain]
    center = transitions.astype(np.float32)
    lower = np.nextafter(center, np.float32(-np.inf)).astype(float)
    upper = np.nextafter(center, np.float32(np.inf)).astype(float)
    # Subnormal bins at zero do not have a meaningful float32 elasticity.
    edges = np.r_[np.nextafter((lower + center) * .5, center), np.nextafter((upper + center) * .5, center)]
    edges[edges < np.finfo(np.float32).tiny] = 0.
    tail = np.r_[domain + width * np.arange(1, 65), np.geomspace(1.e-5, 1.e8, 513 if dense else 65)]
    return np.r_[uniform, transitions, np.maximum(0., edges), tail], len(uniform)


@jax.jit
def _reference(theta, target, x):
    y, tangent = jax.jvp(lambda v: anchors.curve(v, theta, warp_pipeline._BASE, target), (x,), (x,))
    return y, jnp.where(x == 0., 1., tangent / jnp.where(x == 0., 1., y))


def _error(actual, expected):
    delta = np.abs(np.asarray(actual, dtype=float) - expected) / np.maximum(1., np.abs(expected))
    worst = float(np.max(delta))
    return worst if np.isfinite(worst) else None


def _joins(table):
    # Both neighbouring cells must recover the same value and derivative at
    # their shared endpoint. Include the join onto the analytic tail.
    y, d, step = table[:3]
    height = np.diff(y)
    secant = height / step
    unit = np.ones_like(secant)
    left, dl = _segment(np, 1. - unit, secant, d[:-1], d[1:], False)
    right, dr = _segment(np, unit, secant, d[:-1], d[1:], False)
    errors = [_error(y[:-1] + height * left, y[:-1]), _error(y[:-1] + height * right, y[1:]),
              _error(dl, d[:-1]), _error(dr, d[1:])]
    return max(errors) if None not in errors else None


def _precision(table, x, expected, elasticity, grid):
    dtype = table.values.dtype
    y, e = _evaluate(np, table, x.astype(dtype), False)
    inverse, inverse_e = _evaluate(np, table, expected.astype(dtype), True)
    recovered, paired_e = _evaluate(np, table, y, True)
    tail = x >= table.step * (len(table.values) - 1)
    finite = all(np.isfinite(v).all() for v in (expected, elasticity, y, e, inverse, inverse_e, recovered, paired_e))
    monotone = (np.all(np.diff(table.values) > 0.) and np.all(table.slopes > 0.) and
                np.all(np.diff(y[:grid]) >= 0.) and np.all(np.diff(inverse[:grid]) >= 0.) and
                np.all(e > 0.) and np.all(inverse_e > 0.) and np.all(paired_e > 0.))
    joins = _joins(table)
    return {"forward": _error(y, expected), "inverse": _error(inverse, x),
            "elasticity": _error(e, elasticity), "inverse_elasticity": _error(inverse_e, elasticity),
            "roundtrip": _error(recovered, x), "roundtrip_elasticity": _error(paired_e, e),
            "tail": _error(y[tail], expected[tail]), "join_error": joins,
            "continuous": bool(joins is not None and joins <= 8 * np.finfo(dtype).eps),
            "monotone": bool(monotone), "finite": bool(finite), "bins": len(table.directory),
            "exact_zero": bool(y[0] == inverse[0] == recovered[0] == 0. and e[0] == inverse_e[0] == 1.)}


def audit(theta, target, table, *, dense=True):
    """Compare the dual lookup and analytic-forward paths independently.

    Inverse error uses the analytic forward as input. Paired roundtrip instead
    feeds the table's own forward result to its inverse. Neither path uses a
    numerical root finder, including during setup and reference evaluation.
    """
    cells = len(table.values) - 1
    if table.values.dtype != np.float64:
        table = build(theta, target, cells)
    x, grid = _probes(theta, float(table.step) * cells, cells, dense)
    expected, e = map(np.asarray, _reference(jnp.asarray(theta, dtype=jnp.float64),
                                            jnp.asarray(target, dtype=jnp.float64), x))
    fp64 = _precision(table, x, expected, e, grid)
    try:
        packed = _pack(table[:4], np.float32)
        fp32 = _precision(packed, x, expected, e, grid)
    except ValueError as exc:
        fp32 = {k: None for k in fp64}
        fp32.update(finite=False, monotone=False, exact_zero=False, continuous=False, reason=str(exc))
    # A rounded minimum gap can move the bin width by a power of two.
    # Count both the histogram scan and storage for the deployed directory.
    work = setup(packed if fp32["bins"] is not None else table)
    work["bytes64"] = sum(x.nbytes for x in table)
    valid = all(p["finite"] and p["monotone"] and p["continuous"] and p["exact_zero"] for p in (fp32, fp64))
    common = valid and fp32["inverse"] <= SCALAR_LIMIT
    return {"cells": cells, "probes": len(x), "fp32": fp32, "fp64": fp64, "setup": work,
            "inverse_passed": bool(common and fp64["inverse"] <= ROUNDTRIP_LIMIT),
            "paired_passed": bool(common and fp32["forward"] <= SCALAR_LIMIT
                                  and fp64["roundtrip"] <= ROUNDTRIP_LIMIT)}


def remap_cost(table, inverse=False):
    """Trace scalar remapping only, before Shadow Contrast, chart rays and Follow."""
    prepared = Table(*map(jnp.asarray, table))

    def apply(unused, pixel):
        y, _ = _lookup(jnp, prepared, pixel[:, 0], inverse)
        return jnp.stack((y, y, y), axis=-1)

    return warp_cost.measure(apply, jnp.ones(1), jnp.ones((1, 3)))


def _quintic(xp, jets, params, h):
    # Same cell basis as the native endpoint-jet lookup in Blender.
    span, domain, slope, high = params
    t = h / span
    cells = len(jets) - 1
    position = xp.clip(t / domain, 0., 1.) * cells
    i = xp.minimum(xp.floor(position).astype(xp.int32), cells - 1)
    u = position - i.astype(h.dtype)
    v = 1. - u
    u2, v2 = u * u, v * v
    u3, v3 = u2 * u, v2 * v
    blend = u3 * (u * (6. * u - 15.) + 10.)
    a, b = jets[i], jets[i + 1]
    left = (a[..., 0] * (1. - blend) + a[..., 1] * (u * v3 * (1. + 3. * u))) + a[..., 2] * (.5 * u2 * v3)
    right = (b[..., 0] * blend + b[..., 1] * (u3 * v * (3. * u - 4.))) + b[..., 2] * (.5 * u3 * v2)
    return 100. * xp.where(t == 1., high, slope * t + (left + right))


@lru_cache(maxsize=None)
def _quintic_cost(cells):
    jets = jnp.zeros((cells + 1, 3))

    def apply(params, pixel):
        y = _quintic(jnp, jets, params, pixel[:, 0])
        return jnp.stack((y, y, y), axis=-1)

    return warp_cost.measure(apply, jnp.ones(4), jnp.ones((1, 3)))


def _jets(knots, residual, width, domain, cells):
    # As in the Blender reference, tabulate only the nonlinear residual.
    left, right = knots[:-1] / width, knots[1:] / width
    gap = right - left
    factor = -np.expm1(-gap)

    def integral(t):
        with np.errstate(divide="ignore"):
            logq = (gap - np.logaddexp(0., right - t) - np.logaddexp(0., -left)
                    + np.log(factor) + np.log(-np.expm1(-t)))
        return np.logaddexp(0., logq)

    step = domain / (cells * width)
    t = np.arange(cells + 1)[:, None] * step
    weights = residual / integral(1. / width)
    value = integral(t) @ weights
    a = 1. / (1. + np.exp(left - t))
    b = 1. / (1. + np.exp(t - right))
    first = a * b * factor * step
    data = np.column_stack((value, first @ weights, (first * (b - a) * step) @ weights)).astype(np.float32)
    data[-1, 1:] = 0.

    # Bernstein coefficients of the derivative in cell coordinates. Zeroing
    # both endpoint jets of a failed interval yields a smoothstep. This can
    # only increase the middle coefficient of a passing neighbour because
    # the two outer coefficients removed from its sum were nonnegative.
    def bad():
        y, m, c = data.astype(float).T
        a, b = m[:-1] + .25 * c[:-1], m[1:] - .25 * c[1:]
        middle = 5. * np.diff(y) - (m[:-1] + a + b + m[1:])
        limit = 64. * np.finfo(float).eps * max(1., np.max(np.abs(y)))
        return np.minimum.reduce([m[:-1], a, middle, b, m[1:]]) < -limit

    failed = bad()
    limited = np.r_[False, failed] | np.r_[failed, False]
    data[limited, 1:] = 0.
    return data, int(limited.sum()), not bool(bad().any())


def quintic(theta, target, cells=256):
    """Forward-only Blender-style baseline with this study's extended Fit range."""
    theta, target = np.asarray(theta, dtype=float), np.asarray(target, dtype=float)
    source = np.asarray(_knots(_source(jnp.asarray(theta))))
    span = source[-1]
    knots = source / span
    dx, dy = np.diff(knots), np.diff(target / 100.)
    slope = np.min(dy / dx)
    width = .05 * np.exp2(-theta[anchors.FIT])
    domain = 1. + 32. * width
    jets, limited, monotone = _jets(knots, np.maximum(0., dy - slope * dx), width, domain, cells)
    x, _ = _probes(theta, span * domain, cells, True)
    expected = np.asarray(_remap_reference(theta, target, x))
    params = np.asarray([span, domain, slope, target[-1] / 100.], dtype=np.float32)
    actual = _quintic(np, jets, params, x.astype(np.float32))
    error = _error(actual, expected)
    # A packed RGBA image with 512 texels per row, including any padding.
    size = ((cells + 512) // 512) * 512 * 16
    return {"cells": cells, "bytes": size, "cost": _quintic_cost(cells), "probes": len(x),
            "monotone": monotone, "limited": limited, "forward": error,
            "passed": bool(monotone and error is not None and error <= SCALAR_LIMIT)}


_remap_reference = jax.jit(_integrated)
