"""Six named Warp controls with fixed rational Hue and configurable radial gain and EV."""
from itertools import product

import jax
import jax.numpy as jnp

from . import alt_warp, alt_warp_checks, control_density, control_protection, full, warp


EXPOSURE = ("linear", "smooth", "cubic", "cubic-gain")
_GAIN = ("linear", "smooth", "rational", "cubic")
DENSITY = (
    *product(("log-smooth", "log-linear"), ("quartic", "triangle"), ("exp",)),
    *product(_GAIN, ("quartic", "triangle"), ("exp", "multiply")),
    *product(_GAIN, ("knots",), ("fixed",)),
)
CHOICES = tuple(product(range(len(EXPOSURE)), (1, 2), range(len(DENSITY))))


def describe(choice):
    e, scale, d = choice
    base, bell, trim = DENSITY[d]
    return dict(exposure=EXPOSURE[e], limit_ev=.5 * scale, density=base, bell=bell, trim=trim)


def _interpolate(law, values, i, t):
    # Precompute the polynomial coefficients per sector, including the wrap.
    delta = jnp.roll(values, -1) - values
    if law == "cubic":
        prior = jnp.roll(delta, 1)
        active = prior * delta > 0.
        a = jnp.where(active, 2. * prior * delta / jnp.where(active, prior + delta, 1.), 0.)
        b = jnp.roll(a, -1)
        quadratic, cubic = 3. * delta - 2. * a - b, a + b - 2. * delta
        return values[i] + t * (a[i] + t * (quadratic[i] + t * cubic[i]))
    if law == "smooth":
        t = alt_warp._smooth(t)
    elif law == "rational":
        t = t**2 / (t**2 + (1. - t)**2)
    elif law != "linear":
        raise ValueError(law)
    return values[i] + t * delta[i]


def exposure(law, stops, i, t):
    if law == "cubic-gain":
        return jnp.log2(_interpolate("cubic", jnp.exp2(stops), i, t))
    return _interpolate(law, stops, i, t)


def density(law, anchors, i, t):
    base, bell, trim = law
    gains, mid = 1. + .01 * anchors[:, 1], anchors[:, 3]
    if bell == "knots":
        knots = jnp.sqrt(gains * jnp.roll(gains, -1)) * jnp.exp2(mid)
        values = jnp.stack((gains, knots), axis=1).ravel()
        half = (t >= .5).astype(jnp.int32)
        return _interpolate(base, values, 2 * i + half, 2. * t - half)
    influence = 16. * (t * (1. - t))**2 if bell == "quartic" else 2. * jnp.minimum(t, 1. - t)
    if base.startswith("log-"):
        log = _interpolate(base[4:], jnp.log2(gains), i, t)
        return jnp.exp2(log + influence * mid[i])
    gain = _interpolate(base, gains, i, t)
    if trim == "multiply":
        return gain * (1. + influence * (jnp.exp2(mid) - 1.)[i])
    return gain * jnp.exp2(influence * mid[i])


def _select(fn, laws, index, *args):
    # The broad screening sweep shares one executable. Each static finalist
    # and each measured cost traces only its selected interpolation law.
    if isinstance(index, int):
        return fn(laws[index], *args)
    def branch(law):
        return lambda *xs: fn(law, *xs)
    return jax.lax.switch(index, tuple(map(branch, laws)), *args)


def apply(token, theta, points, choice, *, inverse=False):
    e, scale, d = choice
    controls = theta[full.WARP]
    anchors = controls[:-1].reshape(6, 5)
    ab = points[..., 1:]
    a, b = ab[..., 0], ab[..., 1]
    hue = jnp.rad2deg(jnp.arctan2(b, jnp.where((a != 0.) | (b != 0.), a, 1.)))
    if inverse and token in ("H", "X"):
        i, t = alt_warp_checks._source((), anchors, hue)
    else:
        i, t = warp.sector_fraction(hue)
    if token == "E":
        ev = _select(exposure, EXPOSURE, e, scale * anchors[:, 0], i, t)
        amount = control_protection.weight(points, controls[-1], "current") * ev
        return points * jnp.exp2(-amount if inverse else amount)[..., None]
    if token in ("H", "X"):
        if inverse:
            angle = jnp.deg2rad(30. + 60. * (i + t) - hue)
        else:
            angle = jnp.deg2rad(anchors[i, 2] + (alt_warp.hue_segment((), anchors, i, t) - 60. * t))
        x, y = jnp.cos(angle), jnp.sin(angle)
        shifted = jnp.stack((x * a - y * b, y * a + x * b), axis=-1)
        if token == "H":
            return jnp.concatenate((points[..., :1], shifted), axis=-1)
    elif token == "D":
        shifted = ab
    else:
        raise ValueError(token)
    gain = _select(density, DENSITY, d, anchors, i, t)[..., None]
    return control_density.preserve(points[..., 0], ab, shifted / gain if inverse else shifted * gain)
