"""Closed-form stage alternatives for the one-pass Toning study."""
import jax
import jax.numpy as jnp
import numpy as np

from . import alt_compression, alt_tone, alt_tone_checks, alt_toning, alt_warp_angle, alt_warp_checks
from . import chart, control_appearance as appearance, control_density, control_toning
from . import control_warp_tone as geometry, full, stages, tone, warp, warp_kernels as kernels
from . import warp_pipeline as prior


def _sectors(anchors):
    gaps = jnp.mod(60. + jnp.roll(anchors[:, 2], -1) - anchors[:, 2], 360.)
    rates = gaps / 60.
    slopes = geometry._harmonic(jnp.roll(rates, 1), rates)
    return gaps, rates, slopes


def hue_options(design):
    return ("hue-linear",) if design.hue == "linear" else ()


def hue_segment(design, anchors, i, t):
    if "drop-midpoint-hue" not in design.edits:
        return alt_warp_angle.hue_segment(hue_options(design), anchors, i, t)
    # With midpoint edits removed, use a single segment between each pair of primaries.
    gaps, rates, slopes = _sectors(anchors)
    if design.hue == "rational":
        t = geometry._rational(t, rates[i], slopes[i], slopes[(i + 1) % 6])
    return gaps[i] * t


def source(design, anchors, hue):
    if "drop-midpoint-hue" not in design.edits:
        return alt_warp_angle.source(hue_options(design), anchors, hue)
    gaps, rates, slopes = _sectors(anchors)
    rel = jnp.mod(hue - (30. + anchors[0, 2]), 360.)
    starts = jnp.cumsum(jnp.r_[0., gaps[:-1]])
    i = jnp.searchsorted(starts[1:], rel, side="right", method="compare_all")
    t = jnp.clip((rel - starts[i]) / gaps[i], 0., 1.)
    if design.hue == "rational":
        t = alt_warp_checks._invert_rational(t, rates[i], slopes[i], slopes[(i + 1) % 6])
    return i, t


def density(design, anchors, i, t):
    if "drop-midpoint-density" in design.edits:
        return kernels._interpolate("linear", 1. + .01 * anchors[:, 1], i, t)
    return kernels.density(kernels.DENSITY[design.choice[2]], anchors, i, t)


def ramp(design, theta):
    """Unwrap one turn of the actual design's Hue, Density and EV curves."""
    anchors = theta[full.WARP][:-1].reshape(6, 5)
    h = jnp.linspace(0., 360., 7201)
    i, t = warp.sector_fraction(h)
    starts = 30. + anchors[0, 2] + jnp.cumsum(jnp.r_[0., _sectors(anchors)[0][:-1]])
    dest = starts[i] + hue_segment(design, anchors, i, t) - jnp.where(h < 30., 360., 0.)
    stops = (jnp.zeros_like(h) if "drop-exposure" in design.edits
             else kernels.exposure("linear", design.choice[1] * anchors[:, 0], i, t))
    return tuple(map(np.asarray, (h, dest, density(design, anchors, i, t), stops)))


def slope_jumps(design, theta):
    """Exact signed right-minus-left angular speeds, including the wrap at Red."""
    anchors = np.asarray(theta[full.WARP][:-1]).reshape(6, 5)
    rates = np.mod(60. + np.roll(anchors[:, 2], -1) - anchors[:, 2], 360.) / 60.
    if "drop-midpoint-hue" not in design.edits:
        split = .5 + .005 * anchors[:, 4]
        rates = np.column_stack((2. * rates * split, 2. * rates * (1. - split))).ravel()
    # Rational segments share their knot derivatives exactly.
    return rates - np.roll(rates, 1) if design.hue == "linear" else np.zeros_like(rates)


def warp_step(token, theta, points, design, *, inverse):
    if token == "E":
        if "drop-exposure" in design.edits:
            return points
        return kernels.apply(token, theta, points, design.choice, inverse=inverse)
    if design.hue == "rational" and {"drop-midpoint-density", "drop-midpoint-hue"}.isdisjoint(design.edits):
        return kernels.apply(token, theta, points, design.choice, inverse=inverse)
    anchors = theta[full.WARP][:-1].reshape(6, 5)
    ab = points[..., 1:]
    a, b = ab[..., 0], ab[..., 1]
    hue = jnp.rad2deg(jnp.arctan2(b, jnp.where((a != 0.) | (b != 0.), a, 1.)))
    if inverse and token in ("H", "X"):
        i, t = source(design, anchors, hue)
    else:
        i, t = warp.sector_fraction(hue)
    shifted = ab
    if token in ("H", "X"):
        if inverse:
            angle = jnp.deg2rad(30. + 60. * (i + t) - hue)
        else:
            angle = jnp.deg2rad(anchors[i, 2] + (hue_segment(design, anchors, i, t) - 60. * t))
        x, y = jnp.cos(angle), jnp.sin(angle)
        shifted = jnp.stack((x * a - y * b, y * a + x * b), axis=-1)
        if token == "H":
            return jnp.concatenate((points[..., :1], shifted), axis=-1)
    gain = density(design, anchors, i, t)[..., None]
    return control_density.preserve(points[..., 0], ab, shifted / gain if inverse else shifted * gain)


def tone_options(design):
    return ("tone-kernel-direct",) if "drop-tangent" in design.edits else prior._TONE


def _tone(theta, points, target, design, inverse):
    options = tone_options(design)
    _, inputs, _ = alt_tone.landmarks_j(options, theta)

    def curve(x):
        return alt_tone._exact(options, theta, inputs, target, x)

    follow = "drop-follow" not in design.edits
    if follow and not inverse:
        toned, e = control_toning.map_brightness(points, curve)
        return appearance.follow(toned, e, theta, "stronger")
    h = control_toning.brightness(points)
    black = h == 0.
    mapped = alt_tone_checks.inverse(options, theta, h, target=target) if inverse else curve(h)
    x = jnp.where(black, 1., mapped)
    if follow:
        value, tangent = jax.jvp(curve, (x,), (x,))
        e = jnp.where(black, 1., tangent / value)
        points = appearance.follow(points, e, theta, "stronger", inverse=True)
    scale = tone.ray_gain(points[..., 0], tone.HK * stages._chroma(points[..., 1:]), x, black)
    return points * scale[..., None]


def _toning(theta, points, knots, edits, inverse):
    # Continuing the Midtones–White secant through Highlights and beyond gives
    # the same line as dropping Highlights entirely and retaining a linear tail.
    indices = [0, 2, 3] if "drop-middle" in edits else [0, 1, 2, 3]
    if "tint-white" not in edits and "tint-extend" not in edits:
        indices.append(4)
    levels = knots[np.r_[0, np.asarray(indices) + 1]]
    pairs = theta[alt_toning.PAIRS[indices]]
    height, ab = jnp.abs(points[..., 0]), points[..., 1:]
    if "tint-opponent" not in edits:
        pairs = chart._opponent_scale(pairs, inverse=True)
        ab = chart._opponent_scale(ab, inverse=True)
    if "tint-linear" not in edits:
        levels = alt_toning._coordinate(("tint-root",), levels)
        height = alt_toning._coordinate(("tint-root",), height)
    u = (height[..., None] - levels[:-1]) / jnp.diff(levels)
    t = jnp.clip(u, 0., 1.)
    if "tint-linear-fade" not in edits:
        t = t.at[..., 0].set(t[..., 0]**2 * (3. - 2. * t[..., 0]))
    if "tint-white" not in edits:
        t = t.at[..., -1].set(jnp.maximum(u[..., -1], 0.))
    shift = t @ jnp.diff(jnp.concatenate((jnp.zeros((1, 2)), pairs)), axis=0)
    moved = ab - shift if inverse else ab + shift
    if "tint-opponent" not in edits:
        moved = chart._opponent_scale(moved, inverse=False)
    return jnp.concatenate((points[..., :1], moved), axis=-1)


def _flat_compression(theta, points, rational, inverse):
    # A zero slope leaves J_A unchanged, making both slope-axis solves redundant.
    strength, knee = theta[appearance.STRENGTH], theta[appearance.KNEE]
    ja, ab = points[..., 0], points[..., 1:]
    chroma = stages._chroma(ab)
    start = stages._decode_saturation(knee) * jnp.abs(ja)
    excess = jnp.maximum(chroma - start, 0.)
    if rational:
        u = strength * (excess / 100.)
        ratio = 1. / (jnp.where(u < 1., 1. - u, jnp.nan) if inverse else 1. + u)
    else:
        ratio = alt_compression._gain("comp-soft", excess, strength, inverse)
    gain = 1. + (ratio - 1.) * (excess / stages._denominator(chroma))
    return jnp.concatenate((points[..., :1], ab * gain[..., None]), axis=-1)


def step(token, theta, points, knots, design, *, inverse):
    edits = design.edits
    if token == "T" and ("drop-tangent" in edits or "drop-follow" in edits):
        return _tone(theta, points, knots[0], design, inverse)
    if token == "B":
        if "drop-black" in edits:
            return points
        if "black-quadratic" in edits:
            # Use the same fitted fractional join on either side of zero. The
            # second coordinate is the learned saturation pivot, unrelated to B.
            q = knots[4][0]
            black_knots = (*knots[:4], jnp.stack((q, q)), knots[5])
            return prior.advance(token, theta, points, black_knots, inverse=inverse)
    if token == "N" and any(k.startswith("tint-") or k == "drop-middle" for k in edits):
        return _toning(theta, points, knots[1], edits, inverse)
    if token == "C":
        rational = "comp-rational" in edits
        if "comp-slope-zero" in edits:
            return _flat_compression(theta, points, rational, inverse)
        if rational:
            return prior.advance(token, theta, points, knots, inverse=inverse)
    if token == "S":
        if "sat-gain" in edits:
            ev = theta[appearance.PIVOT]
            gain = jnp.exp2(-ev if inverse else ev)
            return jnp.concatenate((points[..., :1], points[..., 1:] * gain), axis=-1)
        if "sat-contrast" in edits:
            ja, ab = points[..., 0], points[..., 1:]
            c = theta[appearance.CONTRAST]
            _, gain = stages._contrast(jnp.abs(ja), ab, 1. / c if inverse else c, knots[4][1])
            return jnp.concatenate((points[..., :1], ab * gain[..., None]), axis=-1)
    return prior.advance(token, theta, points, knots, f9=True, inverse=inverse)
