"""B06 regional saturation, global saturation and compression comparisons."""
import math

import jax.numpy as jnp

from . import alt_compression, alt_saturation, b02_color as color, control_toning, stages, tone


# At u = .5, the original ±.9 travel reaches .275 and .725. Match that
# displacement before testing larger ranges in stops of saturation odds.
REGIONAL_LIMITS = {
    "base": color.LIMIT, "wide": .97, "muted": color.LIMIT, "vivid": color.LIMIT,
    "odds-match": math.log2(.725 / .275), "odds2": 2., "odds3": 3.,
    **{f"h{gap}": color.LIMIT for gap in (1, 5, 8, 10, 12, 15)},
}
APPEARANCES = ("base", "gain-low", "gain-high", "dual", "pivot", "fixed-knee",
               "fixed-density", "strength-only", "algebraic", "rational", "root")


def global_sat(theta, points, knots, design, *, inverse=False):
    """Saturation Contrast and Saturation, or one of their two-control replacements."""
    key = getattr(design, "global_id", design.appearance_id)
    option = "sat-" + key if key in ("gain-low", "gain-high", "dual") else "sat-gain-contrast"
    pivot = theta[-3] if key == "pivot" else knots[4][1]
    return alt_saturation.radial((option,), theta, points, inverse=inverse, pivot=pivot)


def compress(theta, points, knots, design, *, inverse=False):
    """The fitter supplies sqrt(q) for soft, q² for algebraic, q for rational and root."""
    key = getattr(design, "compression_id", design.appearance_id)
    options = {"algebraic": ("comp-algebraic",), "rational": (), "root": ("comp-root",)}
    return alt_compression.apply(options.get(key, ("comp-soft",)), theta, points,
                                 inverse=inverse, shadow=knots[2][0])


def _response(h, prepared, design):
    """Coefficients d and k in u + d u (1−u) / (1 + max(−k,0) + k u)."""
    if hasattr(design, "regional_response"):
        return design.regional_response(h, prepared)
    key = design.regional_id
    if not key.startswith("odds"):
        return color.amount(h, prepared), {"muted": 1., "vivid": -1.}.get(key)

    target, levels, bands = prepared
    v = color.position(jnp.clip(h, 0., target[-1]), target[-1])
    # The two active supports never overlap. Fade the displacement of the
    # full-strength map, so every saturation follows exactly the same C²
    # ramp on each half, including at a collapsed neutral interval.
    shadow = 1. - color._smooth_ramp(*levels[:3], v)
    highlight = color._smooth_ramp(*levels[-3:], v)
    g = jnp.exp2(jnp.where(v < levels[2], bands[0], bands[-1]))
    # Multiplying odds by g maps u to g u / (1 + (g−1)u). Normalizing
    # both numerator and denominator by min(1,g) gives the skew form.
    # Its existing quadratic inverse also covers zero stops and both rims.
    skew = (g - 1.) / jnp.minimum(1., g)
    return (shadow + highlight) * skew, skew


def guides(theta, knots, h, prepared, design):
    """Three signed-ray saturation guides after isolated regional and global controls."""
    q = jnp.array([.25, .5, .75])
    rows = jnp.stack((jnp.ones_like(q), stages._decode_saturation(q), jnp.zeros_like(q)), axis=1)
    u = color.saturation(global_sat(theta, rows, knots, design))[:, None]
    d, skew = _response(h, prepared, design)
    if skew is not None:
        d = d / color._weight(u, skew)
    return u + d * u * (1. - u)


def regional(theta, points, knots, prepared, design, *, inverse=False):
    """Conjugate by the chosen global controls while preserving hue and H–K lightness."""
    h = control_toning.brightness(points)
    adjusted = global_sat(theta, points, knots, design)
    d, skew = _response(h, prepared, design)
    factor = color.gain(color.saturation(adjusted), d, inverse, skew=skew)
    rows = jnp.concatenate((points[..., :1], adjusted[..., 1:] * factor[..., None]), axis=-1)
    moved = global_sat(theta, rows, knots, design, inverse=True)
    ray = tone.ray_gain(points[..., 0], tone.HK * stages._chroma(moved[..., 1:]),
                        stages._denominator(h), h == 0.)
    return moved * ray[..., None]
