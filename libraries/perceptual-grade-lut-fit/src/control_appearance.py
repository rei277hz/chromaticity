"""Fit-only Appearance and Color Follows Contrast response screen."""
from dataclasses import asdict, dataclass
from functools import cached_property, partial
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import control_compact as compact, control_density as density, control_landmarks as landmarks
from . import control_model as original, control_protection as protection, control_slope as slope
from . import control_toning as parent, stages


STARTS = 8
FULL_FIT = {"solver": "scaled", "max_iterations": 250}
FIXED = slope.BASELINE
PARENT = slope.PARENT
APPEARANCES = ("current", "extended-contrast", "extended-strength", "smooth", "muted-vivid",
               "algebraic", "scaled", "shared", "gain-knee", "gain")
FOLLOWS = ("current", "extended", "stronger", "rational", "split")
STRENGTH = density.SHOULDER.start
CONTRAST, PIVOT, KNEE, SLOPE = STRENGTH - 2, STRENGTH - 1, STRENGTH + 1, STRENGTH + 2
FOLLOW = parent.BASE - 2
EXPANSION = landmarks.RISES.start + 4  # Unused by the settled layout.
APPEARANCE_INDICES = tuple(range(CONTRAST, SLOPE + 1))
FOLLOW_INDICES = (FOLLOW, EXPANSION)


@dataclass(frozen=True)
class Design:
    appearance: str = "current"
    follow: str = "current"

    def __post_init__(self):
        if self.appearance not in APPEARANCES or self.follow not in FOLLOWS:
            raise ValueError("Unknown Appearance or Follow response")
        if self.follow == "split" and self.appearance != "current":
            raise ValueError("Split Follow is an isolated diagnostic")

    @property
    def key(self):
        return self.appearance + "-follow-" + self.follow

    def fields(self):
        return asdict(self)

    @classmethod
    def read(cls, fields):
        return cls(**fields)

    @property
    def compression(self):
        return self.appearance if self.appearance in ("algebraic", "scaled") else "rational"

    @property
    def uniform(self):
        return self.appearance in ("gain", "gain-knee")

    def mask(self, mode):
        mask = FIXED.mask(mode)
        mask[PIVOT] = not (self.uniform or self.appearance == "shared")
        mask[KNEE] = self.appearance != "gain"
        mask[EXPANSION] = self.follow == "split"
        return mask

    @property
    def appearance_count(self):
        return int(self.mask("xyz")[CONTRAST:SLOPE + 1].sum())

    def names(self):
        labels = list(FIXED.names())
        if self.appearance == "muted-vivid":
            labels[CONTRAST:PIVOT + 1] = ["muted_stops", "vivid_stops"]
        if self.uniform:
            labels[CONTRAST] = "saturation_stops"
        if self.appearance == "shared":
            labels[KNEE] = "saturation_pivot_and_knee"
        if self.appearance == "algebraic":
            labels[STRENGTH] = "chroma_compression_strength_squared"
        if self.follow == "split":
            labels[FOLLOW], labels[EXPANSION] = "follow_compression", "follow_expansion"
        return tuple(labels)

    @cached_property
    def reset(self):
        theta = FIXED.reset.copy()
        if self.uniform or self.appearance == "muted-vivid":
            theta[CONTRAST] = 0.
        if self.appearance == "muted-vivid":
            theta[PIVOT] = 0.
        if self.appearance == "gain":
            theta[KNEE] = 0.
        return theta

    def _remap(self, z):
        # Retain the physical draws for extended ranges. New gain sliders use
        # the same draws centered at their neutral values.
        if self.appearance == "extended-contrast":
            z[CONTRAST] *= 3.9 / 7.9
        if self.appearance == "extended-strength":
            z[STRENGTH] *= .5
        if self.appearance == "algebraic":
            z[STRENGTH] **= 2
        if self.uniform or self.appearance == "muted-vivid":
            center = FIXED.origin[CONTRAST]
            delta = z[CONTRAST] - center
            z[CONTRAST] = .5 + .5 * delta / (center if delta < 0. else 1. - center)
        if self.appearance == "gain":
            z[KNEE] = 0.
        if self.follow == "extended":
            z[FOLLOW] = .25 + .5 * z[FOLLOW]
        if self.follow == "split":
            z[EXPANSION] = z[FOLLOW]
        return z

    @cached_property
    def origin(self):
        return self._remap(FIXED.origin.copy())

    def start(self, mode, point):
        z = self._remap(FIXED.start(mode, point))
        return np.where(self.mask(mode), z, self.origin)


BASELINE = Design()
INITIAL = tuple((Design(a),) for a in APPEARANCES) + tuple((Design(follow=f),) for f in FOLLOWS[1:])


def decode(z, active, design):
    z = jnp.where(active, z, design.origin)
    # The zero knee must participate in the native coupled slope bound.
    theta = protection.decode(z, FIXED.mask("aces"), FIXED)
    if design.appearance == "extended-contrast":
        theta = theta.at[CONTRAST].set(.1 + 7.9 * z[CONTRAST])
    if design.appearance == "extended-strength":
        theta = theta.at[STRENGTH].set(8. * z[STRENGTH])
    if design.appearance == "algebraic":
        theta = theta.at[STRENGTH].set(16. * z[STRENGTH])
    if design.uniform or design.appearance == "muted-vivid":
        theta = theta.at[CONTRAST].set(4. * z[CONTRAST] - 2.)
    if design.appearance == "muted-vivid":
        theta = theta.at[PIVOT].set(4. * z[PIVOT] - 2.)
    if design.follow == "extended":
        theta = theta.at[FOLLOW].set(4. * z[FOLLOW] - 2.)
    if design.follow == "split":
        theta = theta.at[EXPANSION].set(2. * z[EXPANSION] - 1.)
    return jnp.where(active, theta, design.reset)


def follow_gain(e, theta, law):
    if law == "stronger":
        e = e**2
    t = (e - 1.) / (e + 1.)
    k = theta[FOLLOW]
    if law == "rational":
        peak = jnp.exp2(k)
        delta = (peak - 1.) / (peak + 1.) * t
        return (1. + delta) / (1. - delta)
    if law == "split":
        k = jnp.where(e > 1., theta[EXPANSION], k)
    return jnp.exp2(k * t)


def follow(toned, e, theta, law, *, inverse=False):
    gain = follow_gain(e, theta, law)
    ab = toned[..., 1:]
    adjusted = ab / gain[..., None] if inverse else ab * gain[..., None]
    return density.preserve(toned[..., 0], ab, adjusted)


def _smooth_gain(c, p, low, high, *, inverse):
    """Gain (low*p + high*C)/(p+C), or inverse gain at the output radius."""
    if not inverse:
        return jnp.where(c + p > 0., (low * p + high * c) / stages._denominator(p + c), low)
    # high*x² + (low*p - c)*x - c*p = 0. Use the conjugate on the
    # positive side to keep the small root accurate near the neutral axis.
    d = low * p - c
    disc = jnp.sqrt(d**2 + 4. * high * c * p)
    return jnp.where(c == 0., 1. / low,
                     jnp.where(d >= 0., 2. * p / stages._denominator(d + disc),
                               (disc - d) / (2. * high * stages._denominator(c))))


def radial(points, theta, design, *, inverse=False):
    j, ab = jnp.abs(points[..., 0]), points[..., 1:]
    a, pivot = theta[CONTRAST], theta[PIVOT]
    if design.uniform:
        gain = jnp.exp2(-a if inverse else a)
    elif design.appearance in ("smooth", "muted-vivid"):
        if design.appearance == "smooth":
            p = j * stages._decode_saturation(pivot) * a
            low, high = 1. / a, a
        else:
            p = j * stages._decode_saturation(.5)
            low, high = jnp.exp2(a), jnp.exp2(pivot)
        gain = _smooth_gain(stages._chroma(ab), p, low, high, inverse=inverse)
    else:
        if design.appearance == "shared":
            pivot = theta[KNEE]
        _, gain = stages._contrast(j, ab, 1. / a if inverse else a, pivot)
    return jnp.concatenate((points[..., :1], ab * gain[..., None]), axis=-1)


def appearance(points, theta, design, *, inverse=False):
    def compress(rows):
        return stages._shoulder(rows[..., 0], rows[..., 1:], theta[density.SHOULDER],
                                shadow=theta[landmarks.TRANSITION], compression=design.compression, inverse=inverse)

    if inverse:
        return radial(compress(points), theta, design, inverse=True)
    return compress(radial(points, theta, design))


def tone_output(theta, scene):
    return map_tone(theta, parent.before_tone(theta, scene))


def map_tone(theta, warped):
    return parent.map_brightness(warped, lambda x: landmarks.curve(x, theta, FIXED.landmarks))


def incoming(theta, scene, design):
    return after_tone(theta, *tone_output(theta, scene), design)


def after_tone(theta, toned, e, design):
    adjusted = follow(toned, e, theta, design.follow)
    return compact.lift(adjusted, 0., 0., theta[parent.BASE - 4], 0.)


def predict(theta, scene, *, mode, design):
    return finish(theta, incoming(theta, scene, design), mode, design)


def finish(theta, points, mode, design):
    colored = landmarks.tint(points, theta, FIXED.landmarks)
    return original.finish(appearance(colored, theta, design), theta[density.OUTPUT], mode)


render = jax.jit(predict, static_argnames=("mode", "design"))


if __name__ == "__main__":
    from . import control_appearance, control_convergence, control_toning_search
    control_toning_search.main(control_appearance,
                               run_search=partial(control_convergence.run_search, model=control_appearance))
