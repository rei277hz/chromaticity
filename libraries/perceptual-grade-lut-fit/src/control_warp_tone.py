"""Fit-only comparison of two circular Warp interpolants and the Tone and Follow drivers."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import control_compact as compact, control_density as density, control_model as original
from . import full, stages, tone, warp


STARTS = density.STARTS
RESET, RESET_UNIT = density.RESET, density.RESET_UNIT
EXTRA, SCALES = density.EXTRA, density.SCALES
NAMES = density.NAMES
initial_points = density.initial_points
_PARENT = density.Design("independent", "slope", follow=True)
GEOMETRIES = ("matrix", "anchor", "midpoint")
# Secondary parameters occupy the old two tangent slots. The angular units
# are log2 separation for anchors and percent of the half-gap for midpoints.
_SECONDARY = {
    "anchor": (("density_balance", .5), ("hue_separation", 2.)),
    "midpoint": (("midpoint_density", 1.), ("midpoint_hue", 90.)),
}
_MIN_GAP = 1.e-4  # degrees, leave room for both halves of a split sector


def _bounds(geometry):
    if geometry == "matrix":
        return warp.LOWER, warp.UPPER
    (_, d), (_, h) = _SECONDARY[geometry]
    return (np.r_[np.tile([-.5, -95., -180., -d, -h], 6), .05],
            np.r_[np.tile([.5, 150., 180., d, h], 6), 1.])


BOUNDS = {key: _bounds(key) for key in GEOMETRIES}


@dataclass(frozen=True)
class Design:
    geometry: str
    ja_tone: bool
    ja_follow: bool

    @property
    def key(self):
        return f"{self.geometry}-{'ja' if self.ja_tone else 'hk'}-{'ja' if self.ja_follow else 'hk'}"

    def options(self):
        return {"geometry": self.geometry, "ja_tone": self.ja_tone, "ja_follow": self.ja_follow}

    def mask(self, mode):
        return _PARENT.mask(mode)

    def names(self):
        names = list(NAMES)
        for i, angle in enumerate(warp.ANCHOR_DEGREES.astype(int)):
            k = full.WARP.start + 5 * i
            names[k + 1] = f"warp_radial_density_{angle}"
            if self.geometry != "matrix":
                position = (angle + 30) % 360 if self.geometry == "midpoint" else angle
                for j, (field, _) in enumerate(_SECONDARY[self.geometry]):
                    names[k + 3 + j] = f"warp_{field}_{position}"
        return tuple(names)

    def warp_values(self, z):
        low, high = BOUNDS[self.geometry]
        return low + z[full.WARP] * (high - low)

    def certified(self, values, *, widths=60.):
        if self.geometry == "matrix":
            return warp.certified(values)
        low, high = BOUNDS[self.geometry]
        if not np.all((low <= values) & (values <= high)):
            return False
        # Positive gains and knot slopes are guaranteed by the slider domains.
        # Consecutive unwrapped destination gaps must make exactly one turn.
        angles = values[2:-1:5]
        gaps = (widths + np.roll(angles, -1) - angles) % 360.
        return bool(np.all(gaps >= _MIN_GAP) and abs(gaps.sum() - 360.) < 1.e-8)


BATCHES = {key: tuple(Design(key, ja, follow) for ja in (False, True) for follow in (False, True))
           for key in GEOMETRIES}
DESIGNS = tuple(d for batch in BATCHES.values() for d in batch)
BASELINE = Design("matrix", False, False)
FACTORS = (
    ("Anchor shaping vs Best Overall geometry", "geometry", "matrix", "anchor"),
    ("Transition editing vs Best Overall geometry", "geometry", "matrix", "midpoint"),
    ("Transition editing vs anchor shaping", "geometry", "anchor", "midpoint"),
    ("Use J_A for Tone", "ja_tone", False, True),
    ("Hold J_A fixed in Follow", "ja_follow", False, True),
)


def start(design, mode, point):
    z = density.start(_PARENT, mode, point)
    if design.geometry == "matrix":
        return z
    # Match the actual radial gain, angle and exposure. Center the two
    # secondary Sobol draws at their reset and retain both unit-box endpoints.
    gains = density.RADIAL[:, 0]
    z[gains] = np.clip((250. * z[gains] - 5.) / 245., 0., 1.)
    zero = RESET_UNIT[density.PERP]
    delta = z[density.PERP] - zero
    z[density.PERP] = .5 + .5 * delta / np.where(delta < 0., zero, 1. - zero)
    return z


def decode(z, active, *, geometry):
    theta = density.decode(z, active)
    if geometry == "matrix":
        return theta
    low, high = BOUNDS[geometry]
    return theta.at[full.WARP].set(low + z[full.WARP] * (high - low))


def _harmonic(a, b):
    return 2. * a * b / (a + b)


def _rational(t, secant, left, right):
    """Unit height monotone rational quadratic with positive native slopes."""
    cross = t * (1. - t)
    return (secant * t**2 + left * cross) / (secant + (left + right - 2. * secant) * cross)


def interpolate(anchors, i, j, t, geometry, *, angles=None):
    """Return hue offset in degrees and positive gain before brightness restoration."""
    offsets = anchors[:, 2]
    widths = 60. if angles is None else jnp.diff(jnp.append(angles, angles[0] + 360.))
    gaps = jnp.mod(widths + jnp.roll(offsets, -1) - offsets, 360.)
    rates = gaps / widths
    slopes = _harmonic(jnp.roll(rates, 1), rates)
    logs = jnp.log2(1. + .01 * anchors[:, 1])
    log_gain = logs[i] + (logs[j] - logs[i]) * t**2 * (3. - 2. * t)
    balance = anchors[:, 3]
    if geometry == "anchor":
        slopes *= jnp.exp2(anchors[:, 4])
        y = _rational(t, rates[i], slopes[i], slopes[j])
        log_gain += 8. * t * (1. - t) * ((1. - t) * balance[i] - t * balance[j])
    elif geometry == "midpoint":
        split = .5 + .005 * anchors[:, 4]
        first, last = 2. * rates * split, 2. * rates * (1. - split)
        middle = _harmonic(first, last)
        upper = t >= .5
        u = _rational(jnp.where(upper, 2. * t - 1., 2. * t),
                      jnp.where(upper, last[i], first[i]),
                      jnp.where(upper, middle[i], slopes[i]),
                      jnp.where(upper, slopes[j], middle[i]))
        y = jnp.where(upper, split[i] + (1. - split[i]) * u, split[i] * u)
        log_gain += 16. * (t * (1. - t))**2 * balance[i]
    else:
        raise ValueError(f"Unknown circular geometry {geometry}")
    span = 60. if angles is None else widths[i]
    return offsets[i] + (gaps[i] * y - span * t), jnp.exp2(log_gain)


def components(points, controls, geometry, *, weight=None, angles=None):
    if geometry == "matrix":
        return warp.components(points, controls)
    anchors = controls[:-1].reshape(6, 5)
    i, j, t, stops = warp.sector_exposure(points, anchors, controls[-1], weight=weight, angles=angles)
    degrees, gain = interpolate(anchors, i, j, t, geometry, angles=angles)
    angle = jnp.deg2rad(degrees)
    x, y = gain * jnp.cos(angle), gain * jnp.sin(angle)
    a, b = points[..., 1], points[..., 2]
    return jnp.stack((x * a - y * b, y * a + x * b), axis=-1), stops


def predict(theta, scene, *, mode, geometry, ja_tone, ja_follow):
    points = original.enter(theta, scene)
    ab, stops = components(points, theta[full.WARP], geometry)
    warped = density.preserve(points[..., 0], points[..., 1:], ab) * jnp.exp2(stops)[..., None]
    toned, slope = tone.apply(warped, theta[9:full.WARP.start], black_j=0.,
                               with_slope=True, ja_driver=ja_tone)
    adjusted = density.follow_contrast(toned, slope, theta[-2], fixed_ja=ja_follow)
    lifted = compact.lift(adjusted, 0., 0., theta[-4], 0.)
    ja, ab = compact.adapt_contrast(theta, lifted)
    shaped = stages._shoulder(ja, ab, theta[density.SHOULDER])
    return original.finish(shaped, theta[density.OUTPUT], mode)


def loss(z, scene, target, weights, active, *, mode, geometry, **options):
    theta = decode(z, active, geometry=geometry)
    _, coords = predict(theta, scene, mode=mode, geometry=geometry, **options)
    return jnp.average(jnp.sum((coords - target)**2, axis=-1), weights=weights)


gradient = jax.jit(jax.value_and_grad(loss), static_argnames=("mode", "geometry"))
render = jax.jit(predict, static_argnames=("mode", "geometry"))
