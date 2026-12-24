"""Matched fit-only studies of brightness, chroma and Warp geometry."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from . import ap1_guard, chart, control_compact as compact, control_model as original
from . import full, full_search, stages, tone, warp


STARTS = compact.STARTS
EXTRA = ("merged_black_level", "density_mix", "color_follows_contrast", "print_strength")
SCALES = np.array([compact.SCALES[2], 1., 1., 1.])
NAMES = (*compact.NAMES[:-4], *EXTRA)
RESET = np.r_[compact.RESET[:-4], np.zeros(4)]
RESET_UNIT = np.r_[compact.RESET_UNIT[:-4], 0., 0., .5, 0.]
SHOULDER = slice(compact._SHOULDER, compact._OUTPUT.start)
OUTPUT = compact._OUTPUT
_ANCHORS = np.arange(full.WARP.start, full.WARP.stop - 1).reshape(6, 5)
RADIAL = _ANCHORS[:, 1:3]
PERP = _ANCHORS[:, 3:]
# Linked axes share the intersection of the two existing domains.
_LINK_LOW, _LINK_HIGH = warp.LOWER[3:5], warp.UPPER[3:5]
RESPONSES = ("exposure", "density", "blend", "independent", "minimal")
SHOULDERS = ("slope", "flat", "brightness")


@dataclass(frozen=True)
class Design:
    response: str
    shoulder: str
    simple: bool = False
    follow: bool = False

    @property
    def key(self):
        return (self.response + "-" + self.shoulder + ("-simple" if self.simple else "")
                + ("-follow" if self.follow else ""))

    def options(self):
        return {"radial": self.response in ("independent", "minimal"),
                "density": self.response == "density", "restore": self.shoulder == "brightness"}

    def mask(self, mode):
        if mode not in ("xyz", "aces") or self.response not in RESPONSES or self.shoulder not in (
                *SHOULDERS, "off", "print"):
            raise ValueError("Invalid density experiment")
        active = np.ones(len(NAMES), dtype=bool)
        active[full.BLACK_INDEX] = False
        active[OUTPUT] = mode == "aces"
        active[SHOULDER] = self.shoulder in SHOULDERS
        active[SHOULDER.stop - 1] = self.shoulder == "slope"
        active[-4:] = True, self.response == "blend", self.follow, self.shoulder == "print"
        if self.response == "minimal":
            active[_ANCHORS[:, 0]] = False
            active[full.WARP.stop - 1] = False
        if self.simple:
            active[PERP] = False
        return active

    def warp_values(self, z):
        if not self.simple:
            return full.warp_from_unit(z)
        values = full.warp_from_unit(z)
        anchors = values[:-1].reshape(6, 5)
        anchors[:, 1:3] = _LINK_LOW + z[RADIAL] * (_LINK_HIGH - _LINK_LOW)
        anchors[:, 3:] = anchors[:, 1:3]
        return values

    def fixed_correct(self, settings, active):
        fixed = ~active
        if self.simple:
            if not np.array_equal(settings[PERP], settings[RADIAL]):
                return False
            fixed[PERP] = False
        return np.array_equal(settings[fixed], RESET[fixed])


BASELINE = Design("exposure", "slope")
BATCHES = {s: tuple(Design(r, s) for r in RESPONSES[:-1]) for s in SHOULDERS}
BATCHES["minimal"] = tuple(Design("minimal", s) for s in (*SHOULDERS, "off"))
DESIGNS = tuple(d for group in BATCHES.values() for d in group)
FACTORS = (
    ("Density instead of Exposure", "response", "exposure", "density"),
    ("Shared response instead of Exposure", "response", "exposure", "blend"),
    ("Shared response instead of Density", "response", "density", "blend"),
    ("Density instead of radial spread", "response", "exposure", "independent"),
    ("Remove Exposure from radial Density", "response", "independent", "minimal"),
    ("Fix Compression Slope at zero", "shoulder", "slope", "flat"),
    ("Preserve brightness during compression", "shoulder", "slope", "brightness"),
    ("Remove the shoulder", "shoulder", "slope", "off"),
)


def followup(parents):
    """Two parents, two shapes, two Tone responses and two print choices.

    Reuse each unchanged parent from round one.
    """
    lookup = {d.key: d for d in DESIGNS}
    minimal, other = (lookup[k] for k in parents)
    if minimal.response != "minimal" or other.response == "minimal":
        raise ValueError("Expected Minimal followed by a two-adjustment parent")
    return {
        f"parent{i}-{style}": tuple(
            Design(d.response, shoulder, simple, follow)
            for follow in (False, True) for shoulder in (d.shoulder, "print")
            if simple or follow or shoulder == "print"
        )
        for i, d in enumerate((minimal, other))
        for style, simple in (("full", False), ("simple", True))
    }


def initial_points(mode, *, count=STARTS):
    # Preserve every shared draw from Merged Black Level, including its physical lift.
    points = compact.initial_points(mode, count=count)
    extra = np.tile([.5, .5, 0.], (count, 1))
    extra[0, 0] = 0.
    wide = ~original.local_rows(count)
    extra[wide] = qmc.Sobol(3, scramble=True, seed=full_search.SEED + 5).random_base2(4)[:wide.sum()]
    return np.column_stack((points[:, :-4], points[:, -2], extra))


def start(design, mode, point):
    z = np.where(design.mask(mode), point, RESET_UNIT)
    if design.simple:
        radial = full.warp_from_unit(z)[:-1].reshape(6, 5)[:, 1:3]
        z[RADIAL] = np.clip((radial - _LINK_LOW) / (_LINK_HIGH - _LINK_LOW), 0., 1.)
        origin = RESET_UNIT.copy()
        origin[RADIAL] = -_LINK_LOW / (_LINK_HIGH - _LINK_LOW)
        z = full_search.admit_start(z, origin, design.warp_values)
    return z


def decode(z, active):
    z = jnp.where(active, z, RESET_UNIT)
    common = compact.decode_common(z[:-4])
    extra = z[-4:].at[2].set(2. * z[-2] - 1.) * SCALES
    theta = jnp.where(active, jnp.concatenate((common, extra)), RESET)
    linked = _LINK_LOW + z[RADIAL] * (_LINK_HIGH - _LINK_LOW)
    simple = ~active[PERP[0, 0]]
    theta = theta.at[RADIAL].set(jnp.where(simple, linked, theta[RADIAL]))
    return theta.at[PERP].set(jnp.where(simple, linked, theta[PERP]))


def preserve(ja, before, after):
    """Move onto the new ray at the old sqrt(J_A² + 66 C), including signed J_A."""
    old = stages._chroma(before)
    new = stages._chroma(after)
    black = (old == 0.) & (ja == 0.)
    magnitude = jnp.sqrt(jnp.where(black, 1., ja**2 + tone.HK * old))
    gain = tone.ray_gain(ja, tone.HK * new, magnitude, black)
    # Avoid drift at reset but retain the analytic derivative of the gain.
    gain += jax.lax.stop_gradient(jnp.where(old == new, 1. - gain, 0.))
    return jnp.concatenate((ja[..., None], after), axis=-1) * gain[..., None]


def warp_density(points, controls, mix, *, radial, density):
    """At mix 1, pulling down increases C/|J_A| at fixed modeled brightness."""
    mapped, stops = warp.components(points, controls)
    fraction = jnp.where(density, 1., mix)
    adjusted = mapped * jnp.exp2(-fraction * stops)[..., None]
    before = jnp.where(radial, points[..., 1:], mapped)
    changed = preserve(points[..., 0], before, adjusted)
    return changed * jnp.exp2((1. - fraction) * stops)[..., None]


def follow_contrast(toned, slope, amount, *, fixed_ja=False):
    ab = toned[..., 1:]
    gain = jnp.exp2(amount * (slope - 1.) / (slope + 1.))
    adjusted = ab * gain[..., None]
    return jnp.where(fixed_ja, jnp.concatenate((toned[..., :1], adjusted), axis=-1),
                     preserve(toned[..., 0], ab, adjusted))


def print_rgb(rgb, strength):
    peak = jnp.max(jnp.abs(rgb), axis=-1, keepdims=True)
    return rgb * ((1. + strength * peak) / (1. + strength * jnp.abs(rgb)))


def compress(ja, ab, controls, restore):
    result = stages._shoulder(ja, ab, controls)
    return jnp.where(restore, preserve(ja, ab, result[..., 1:]), result)


def predict(theta, scene, *, mode, radial, density, restore, second=False):
    level, mix, follow, strength = theta[-4:]
    warped = warp_density(original.enter(theta, scene), theta[full.WARP], mix,
                          radial=radial, density=density)
    toned = tone.apply(warped, theta[9:full.WARP.start], black_j=0., with_slope=second)
    if second:
        toned = follow_contrast(*toned, follow)
    lifted = compact.lift(toned, 0., 0., level, 0.)
    ja, ab = compact.adapt_contrast(theta, lifted)
    shaped = compress(ja, ab, theta[SHOULDER], restore)
    if not second:
        return original.finish(shaped, theta[OUTPUT], mode)
    rgb = print_rgb(ap1_guard.decode(chart.close(shaped)), strength)
    if mode == "aces":
        rgb = ap1_guard.compress(rgb, *stages._output_parts(theta[OUTPUT]))
    return original.score_rgb(rgb, mode)


def loss(z, scene, target, weights, active, *, mode, second=False, **options):
    _, coords = predict(decode(z, active), scene, mode=mode, second=second, **options)
    return jnp.average(jnp.sum((coords - target)**2, axis=-1), weights=weights)


gradient = jax.jit(jax.value_and_grad(loss), static_argnames=("mode", "second"))
render = jax.jit(predict, static_argnames=("mode", "second"))
