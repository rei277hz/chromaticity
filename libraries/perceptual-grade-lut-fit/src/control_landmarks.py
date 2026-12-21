"""Shadow Contrast baseline, independent Tone/Toning landmarks and local curvature."""
from dataclasses import asdict, dataclass
from functools import cached_property
from itertools import combinations
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import control_toning as parent, control_warp_tone as warp, stages, tone


PARENT = parent.PARENT
STARTS = parent.STARTS
FIT = parent.FIT
SHADOW = parent.BASE
TRANSITION = SHADOW + 1
RISES = slice(TRANSITION + 1, TRANSITION + 7)
# Three-anchor layouts never fit bends or rises. Reuse three of those slots
# to keep the existing Warp and appearance settings at their original indices.
MIDDLE = RISES.start
MIDDLE_AB = np.array([MIDDLE + 1, MIDDLE + 2])
SIZE = RISES.stop
COLOR = parent.COLOR[:4]
PAIR = tuple(map(float, parent.GRID[[2, 4]]))
PEAK = float(parent.GRID[-1])
RESET_J = stages.chroma_slope.SHADOW_J
UPPER_J = 1093.
INTERVALS = ("black_to_shadow", "shadow_to_midtone", "midtone_to_white", "white_to_peak")
LAYOUTS = ("tone", "toning", "shared", "independent")
THREE = ("tone3", "toning3", "shared3")
PREVIOUS = parent.Design(shape="regional", omit=(parent.TANGENTS.start + 1,))


def neutral(nits):
    """Host-side J_A for bounds, without creating XLA threads in the fork parent."""
    p = (tone._FL * np.asarray(nits) / tone._REFERENCE)**.42
    return 100. * (p / (27.13 + p) / tone._WHITE_RESPONSE)**tone.GAMMA


LOW = neutral(tone.LOWER[:2])
HIGH = neutral(tone.UPPER[:2])
GAP = .1  # Same 0.001 minimum gap in normalized J as the source map.


def valid(pair):
    a = np.asarray(pair)
    return (a.shape == (2,) and np.all(LOW <= a) and np.all(a <= HIGH)
            and a[0] + GAP <= a[1] and a[1] + GAP <= 100.)


@dataclass(frozen=True)
class Design:
    # Pairs are nominal neutral J_A. Each design uses the same pairs on all grades.
    layout: str = "original"
    tone_pair: tuple = PAIR
    toning_pair: tuple = PAIR
    rounded: bool = False
    free: bool = True
    intervals: tuple = ()
    probe: bool = False
    omit: tuple = ()
    extra_tone: float | None = None
    extra_toning: float | None = None
    middle_contrast: bool = False

    def __post_init__(self):
        if self.layout not in ("original", *LAYOUTS, *THREE) or not all(map(valid, (self.tone_pair, self.toning_pair))):
            raise ValueError("Invalid layout or unordered landmarks")
        if ((self.extra_tone is not None) != (self.layout in ("tone3", "shared3"))
                or (self.extra_toning is not None) != (self.layout in ("toning3", "shared3"))
                or (self.middle_contrast and self.extra_tone is None)
                or (self.layout in THREE and (self.intervals or self.probe or self.omit or not self.free))):
            raise ValueError("Third anchors disagree with their layout")
        if self.layout in THREE:
            if self.layout == "shared3" and not np.array_equal(*self.knots):
                raise ValueError("Expected identical Tone and Toning landmarks")
            if any(not np.all(np.diff(k) >= GAP - 1.e-10) for k in self.knots):
                raise ValueError("Unordered third anchor")
        if ((self.layout in ("original", "tone") and self.toning_pair != PAIR)
                or (self.layout in ("original", "toning") and self.tone_pair != PAIR)
                or (self.layout == "shared" and self.tone_pair != self.toning_pair)):
            raise ValueError("Landmarks disagree with their layout")
        if (tuple(sorted(set(self.intervals))) != self.intervals
                or not set(self.intervals) <= set(range(4))
                or len(self.intervals) > 2 or (self.intervals and self.probe)):
            raise ValueError("Expected one or two distinct intervals or the independent rise probe")

    def fields(self):
        fields = asdict(self)
        if self.layout not in THREE:
            for key in ("extra_tone", "extra_toning", "middle_contrast"):
                del fields[key]
        return {k: list(v) if isinstance(v, tuple) else v for k, v in fields.items()}

    @classmethod
    def read(cls, fields):
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in fields.items()})

    @property
    def key(self):
        result = self.layout + ("-half" if self.rounded else "")
        if self.extra_tone is not None:
            result += "-middle" if self.middle_contrast else "-low"
        if not self.free:
            result += "-fixed60"
        if self.probe:
            result += "-six-rises"
        if self.intervals:
            result += "-bend" + "".join(str(i + 1) for i in self.intervals)
        if self.omit:
            result += "-omit" + "_".join(map(str, self.omit))
        return result

    @cached_property
    def knots(self):
        def levels(pair, middle):
            lower = pair if middle is None else (pair[0], middle, pair[1])
            return np.array([0., *lower, 100., PEAK])

        x = levels(self.tone_pair, self.extra_tone)
        z = levels(self.toning_pair, self.extra_toning)
        return (x, z) if self.layout in THREE else np.stack((x, z))

    @cached_property
    def colors(self):
        return COLOR if self.extra_toning is None else np.vstack((COLOR[0], MIDDLE_AB, COLOR[1:]))

    @property
    def sources(self):
        return (9, 10) if self.extra_tone is None else (9, MIDDLE, 10)

    @cached_property
    def target(self):
        return self.knots[0] / 100.

    @cached_property
    def reset(self):
        theta = np.r_[warp.RESET, 0., RESET_J, np.zeros(6)]
        if self.tone_pair != PAIR:
            theta[9:11] = np.clip(parent.nits(self.tone_pair), tone.LOWER[:2], tone.UPPER[:2])
        if self.extra_tone is not None:
            theta[MIDDLE] = parent.nits(self.extra_tone)
        return theta

    @cached_property
    def origin(self):
        unit = np.r_[PREVIOUS.origin[:parent.BASE], .5, np.log(RESET_J) / np.log(UPPER_J), np.full(6, .5)]
        unit[9:11] = tone.to_unit(self.reset[9:FIT + 1])[:2]
        if self.extra_tone is not None:
            lo, hi = self.tone_pair
            floor = max(tone.LOWER[1], parent.nits(lo + 2. * GAP))
            unit[10] = np.clip(np.log(self.reset[10] / floor) / np.log(tone.UPPER[1] / floor), 0., 1.)
            room = hi - lo - 2. * GAP
            if room > 1.e-10:
                unit[MIDDLE] = np.clip((self.extra_tone - lo - GAP) / room, 0., 1.)
        return unit

    def names(self):
        names = list(PREVIOUS.names()[:parent.BASE])
        for pair, label in zip(COLOR, ("shadows", "midtones", "white", "highlights"), strict=True):
            for i, axis in zip(pair, "ab", strict=True):
                names[i] = f"toning_{label}_{axis}"
        names.extend(("shadow_contrast", "shadow_slope_transition"))
        if self.probe:
            names.extend([*(f"below_white_rise_{i}" for i in range(1, 6)), "above_white_rise"])
        else:
            names.extend([*(f"bend_{name}" for name in INTERVALS), "unused_5", "unused_6"])
        if self.layout in THREE:
            names[RISES] = ["input_low_midtones_nits", "toning_low_midtones_a", "toning_low_midtones_b",
                            "unused_4", "unused_5", "unused_6"]
        return tuple(names)

    def mask(self, mode):
        active = np.r_[PARENT.mask(mode), True, self.free, np.full(6, self.probe)]
        for i in self.intervals:
            active[RISES.start + i] = True
        if self.layout in THREE:
            active[MIDDLE] = self.extra_tone is not None
            active[MIDDLE_AB] = self.extra_toning is not None
        if any(i < 0 or i >= SIZE or i == TRANSITION or not active[i] for i in self.omit):
            raise ValueError("Expected an active grading control to omit")
        active[list(self.omit)] = False
        return active

    def count(self, mode):
        return int(self.mask(mode).sum()) - int(self.free)

    def start(self, mode, point):
        start = self.origin.copy()
        start[:parent.BASE] = PREVIOUS.start(mode, point)[:parent.BASE]
        if np.array_equal(start[9:11], PREVIOUS.origin[9:11]):
            start[9:11] = self.origin[9:11]
        # Interpolate the old starting tint, including the exact neutral black.
        for axis, original in zip(self.colors.T, COLOR.T, strict=True):
            start[axis] = np.interp(self.knots[1][1:], parent.GRID[::2], np.r_[.5, start[original]])
        return np.where(self.mask(mode), start, self.origin)


FIXED = Design(free=False)
BASELINE = Design()
INITIAL = ((FIXED,), (BASELINE,), (Design(probe=True),))


def bends():
    return [indices for size in (1, 2) for indices in combinations(range(4), size)]


def decode(z, active, design, *, transition_upper=UPPER_J):
    z = jnp.where(active, z, design.origin)
    theta = warp.decode(z[:parent.BASE], active[:parent.BASE], geometry="midpoint")
    theta = theta.at[FIT].set(6. * z[FIT] - 2.)
    transition = jnp.exp(z[TRANSITION] * np.log(transition_upper))
    controls = jnp.concatenate((theta, jnp.array([4. * z[SHADOW] - 2., transition]), 4. * z[RISES] - 2.))
    if design.extra_tone is not None:
        # Keep both outer domains and reserve enough room for the extra source.
        # Interpolate in neutral J so even at a box endpoint the curve stays ordered.
        low = tone._neutral_j(theta[9]) * 100.
        floor = jnp.maximum(tone.LOWER[1], tone._nits_from_j((low + 2. * GAP) / 100.))
        upper = floor * jnp.exp(z[10] * jnp.log(tone.UPPER[1] / floor))
        mid = low + GAP + z[MIDDLE] * (tone._neutral_j(upper) * 100. - low - 2. * GAP)
        controls = controls.at[10].set(upper).at[MIDDLE].set(tone._nits_from_j(mid / 100.))
    if design.extra_toning is not None:
        controls = controls.at[MIDDLE_AB].set(200. * z[MIDDLE_AB] - 100.)
    return jnp.where(active, controls, design.reset)


def _spline(y, x, dest, rates, slopes):
    i = jnp.searchsorted(x[1:-1], y, side="right", method="compare_all")
    t = (jnp.where(y > x[-1], x[-1], y) - x[i]) / (x[i + 1] - x[i])
    value = warp._rational(t, rates[i], slopes[i], slopes[i + 1])
    return jnp.where(y > x[-1], y, dest[i] + (dest[i + 1] - dest[i]) * value)


def _probe(y, knots, controls):
    # Five relative rises below white, one above. Each region's final
    # interval is the unit reference, so no variable can move nominal white.
    x = jnp.append(jnp.stack((knots[:-1], (knots[1:] + knots[:-1]) * .5), axis=1).ravel(), knots[-1])
    weights = jnp.exp2(jnp.r_[controls[:5], 0., controls[5], 0.])
    rises = jnp.diff(x) * weights
    below = 100. * jnp.cumsum(rises[:5]) / jnp.sum(rises[:6])
    above = 100. + (PEAK - 100.) * rises[6] / jnp.sum(rises[6:])
    dest = jnp.r_[0., below, 100., above, PEAK]
    rates = jnp.diff(dest) / jnp.diff(x)
    slopes = jnp.r_[rates[0], warp._harmonic(rates[:-1], rates[1:]), 1.]
    return _spline(y, x, dest, rates, slopes)


def _bend(y, knots, controls):
    # A local edit has unit slope at both ends. At the midpoint, the
    # harmonic mean of both rates joins the two quadratics smoothly.
    i = jnp.searchsorted(knots[1:-1], y, side="right", method="compare_all")
    length = knots[i + 1] - knots[i]
    t = (jnp.where(y > PEAK, PEAK, y) - knots[i]) / length
    ratio = jnp.exp2(controls[:4])
    middle = (ratio / (1. + ratio))[i]
    left, right = 2. * middle, 2. * (1. - middle)
    tangent = warp._harmonic(left, right)
    upper = t >= .5
    value = warp._rational(jnp.where(upper, 2. * t - 1., 2. * t),
                           jnp.where(upper, right, left), jnp.where(upper, tangent, 1.),
                           jnp.where(upper, 1., tangent))
    dest = jnp.where(upper, middle + (1. - middle) * value, middle * value)
    return jnp.where(y > PEAK, y, knots[i] + length * dest)


def reshape(y, theta, design, knots):
    slopes = jnp.ones(len(knots)).at[2 if design.middle_contrast else 1].set(jnp.exp2(theta[SHADOW]))
    value = _spline(y, knots, knots, jnp.ones(len(knots) - 1), slopes)
    if design.probe:
        return _probe(value, knots, theta[RISES])
    if design.intervals:
        return _bend(value, knots, theta[RISES])
    return value


def curve(x, theta, design, knots=None):
    knots = jnp.asarray(design.knots[0]) if knots is None else knots
    source = jnp.stack([*(theta[i] for i in design.sources), tone.INPUT_WHITE_NITS, theta[11]])
    y = tone._curve(x, source, 0., theta[FIT], target=knots / 100., extended=True)
    return reshape(y, theta, design, knots)


def incoming(theta, scene, design, knots=None, *, protection=None):
    warped = parent.before_tone(theta, scene, protection=protection)
    points, slope = parent.map_brightness(warped, lambda x: curve(x, theta, design, knots))
    return parent.after_tone(theta, points, slope)


def tint(points, theta, design, knots=None):
    x = design.knots[1] if knots is None else knots
    ab = stages._adapt(jnp.abs(points[..., 0]), points[..., 1:], theta[design.colors], anchors=x)
    return jnp.concatenate((points[..., :1], ab), axis=-1)


def predict(theta, scene, *, mode, design, knots=None):
    x, z = map(jnp.asarray, design.knots) if knots is None else knots
    colored = tint(incoming(theta, scene, design, x), theta, design, z)
    return parent.finish(theta, colored, mode, shadow=theta[TRANSITION])


render = jax.jit(predict, static_argnames=("mode", "design"))


if __name__ == "__main__":
    from . import control_landmarks, control_toning_search
    control_toning_search.main(control_landmarks)
