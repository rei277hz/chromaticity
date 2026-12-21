"""Soft Tone mapping and Toning experiments on the midpoint Warp model."""
from dataclasses import asdict, dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np

from . import control_compact as compact, control_density as density, control_model as original
from . import control_warp_tone as prior, full, stages, tone


PARENT = prior.Design("midpoint", False, False)
STARTS = prior.STARTS
BASE_LEVELS = (2, 4, 6, 8)
DENSE = tuple(range(1, 9))
GRID = np.interp(np.arange(9) * .5, np.arange(5), 100. * tone._TARGET)
# Keep full.WARP at its original offset for the certified solver. Reuse the
# four existing tint slots and append up to four more plus the shaping controls.
BASE = len(prior.NAMES)
COLOR = np.r_[full.EFFECTS.start:full.EFFECTS.start + 8, BASE:BASE + 8].reshape(8, 2)
FIT = full.WARP.start - 1
HIGH_FIT = BASE + 8
TANGENTS = slice(HIGH_FIT + 1, HIGH_FIT + 3)
RISES = slice(TANGENTS.stop, TANGENTS.stop + 7)
SIZE = RISES.stop
NEUTRAL = np.r_[prior.RESET, np.zeros(SIZE - BASE)]
SHAPES = ("current", "extended", "softness", "midtone", "regional", "combined", "rich")
DIRECTIONS = np.array([[np.sqrt(.75), .5], [-np.sqrt(.75), .5], [0., -1.]])


def nits(height):
    r = (np.asarray(height) / 100.)**(1. / tone.GAMMA) * tone._WHITE_RESPONSE
    return tone._REFERENCE / tone._FL * (27.13 * r / (1. - r))**(1. / .42)


@dataclass(frozen=True)
class Design:
    shape: str = "current"
    family: str = "linear"
    levels: tuple = BASE_LEVELS
    shared: bool = False
    responsive: bool = False
    select_m: bool = False
    preserve_m: bool = False
    before_lift: bool = False
    omit: tuple = ()

    def __post_init__(self):
        if self.shape not in SHAPES or self.family not in ("linear", "cubic", "broad"):
            raise ValueError("Unknown Tone or Toning model")
        if (not self.levels or tuple(sorted(set(self.levels))) != self.levels
                or not set(self.levels) <= set(DENSE)):
            raise ValueError("Toning levels must be increasing grid indices")
        if self.shared and (len(self.levels) != 4 or self.levels[2:] != (6, 8)):
            raise ValueError("Shared locations must include White and peak")
        if self.family == "broad" and self.levels not in (BASE_LEVELS, (2, 4, 8)):
            raise ValueError("Broad Toning needs shadows, midtones and highlights")

    @classmethod
    def read(cls, fields):
        return cls(**{**fields, "levels": tuple(fields["levels"]), "omit": tuple(fields["omit"])})

    def fields(self):
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @property
    def key(self):
        pieces = [self.shape, self.family + "".join(map(str, self.levels))]
        pieces += [label for flag, label in ((self.shared, "shared"), (self.responsive, "response"),
                   (self.select_m, "selectM"), (self.preserve_m, "keepM"), (self.before_lift, "first")) if flag]
        if self.omit:
            pieces.append("omit" + "_".join(map(str, self.omit)))
        return "-".join(pieces)

    @property
    def split(self):
        return self.shape in ("softness", "combined")

    @property
    def capacity(self):
        return self.shape == "rich" or self.levels == DENSE

    @cached_property
    def target(self):
        return GRID[[0, *self.levels]] / 100. if self.shared else tone._TARGET

    @cached_property
    def reset(self):
        settings = NEUTRAL.copy()
        if self.shared:
            settings[9:11] = nits(self.target[1:3] * 100.)
        return settings

    @cached_property
    def origin(self):
        z = np.r_[prior.start(PARENT, "aces", prior.RESET_UNIT), np.full(SIZE - BASE, .5)]
        if self.shared:
            z[9:FIT + 1] = tone.to_unit(self.reset[9:FIT + 1])
        if self.shape != "current":
            z[FIT] = z[HIGH_FIT] = 1. / 3.
        return z

    def names(self):
        names = [*PARENT.names(), *[f"extra_tint_{i}" for i in range(8)], "highlight_fit",
                 "midtone_contrast", "white_contrast", *(f"interval_rise_{i}" for i in range(1, 8))]
        if self.split:
            names[FIT] = "shadow_fit"
        if self.shape == "regional":
            names[TANGENTS.start] = "shadow_contrast"
        labels = {2: "shadows", 4: "midtones", 6: "white", 8: "highlights"}
        for i, pair in enumerate(COLOR):
            level = self.levels[i] if i < len(self.levels) else None
            label = (labels[level] if self.family == "broad" else f"level_{level}") if level else f"unused_{i}"
            for k, axis in zip(pair, "ab", strict=True):
                names[k] = f"toning_{label}_{axis}"
        return tuple(names)

    def mask(self, mode):
        active = np.r_[PARENT.mask(mode), np.zeros(SIZE - BASE, dtype=bool)]
        active[COLOR] = False
        active[COLOR[:len(self.levels)]] = True
        active[HIGH_FIT] = self.split
        active[TANGENTS] = self.shape in ("midtone", "regional", "combined"), self.shape == "regional"
        active[RISES] = self.shape == "rich"
        if any(i < 0 or i >= SIZE or not active[i] for i in self.omit):
            raise ValueError("Ablation requires active controls")
        active[list(self.omit)] = False
        return active

    def start(self, mode, point):
        z = prior.start(PARENT, mode, point)
        start = np.r_[z, self.origin[BASE:]]
        # Preserve the physical initial tint curve where the locations coincide.
        for axis in range(2):
            start[COLOR[:len(self.levels), axis]] = np.interp(
                GRID[list(self.levels)], GRID[::2], np.r_[.5, z[COLOR[:4, axis]]])
        if self.shape != "current":
            start[FIT] = start[HIGH_FIT] = z[FIT] * (4. / 6.)
        if self.shared and np.array_equal(z[9:11], prior.RESET_UNIT[9:11]):
            start[9:11] = self.origin[9:11]
        return np.where(self.mask(mode), start, self.origin)


BASELINE = Design()
INITIAL = (
    (BASELINE, Design(shape="extended"), Design(shape="softness")),
    (Design(shape="midtone"), Design(shape="regional"), Design(shape="combined")),
    (Design(shape="rich"), Design(levels=DENSE), Design(shape="rich", levels=DENSE)),
)


def decode(z, active, design):
    z = jnp.where(active, z, design.origin)
    theta = prior.decode(z[:BASE], active[:BASE], geometry="midpoint")
    if design.shape != "current":
        theta = theta.at[FIT].set(6. * z[FIT] - 2.)
    extra = jnp.concatenate((200. * z[BASE:HIGH_FIT] - 100., jnp.array([6. * z[HIGH_FIT] - 2.]),
                             4. * z[TANGENTS.start:] - 2.))
    return jnp.where(active, jnp.concatenate((theta, extra)), design.reset)


def _reshape(y, theta, design):
    """Increasing rational quadratics with a unit slope at the peak and a linear tail."""
    if design.shape == "rich":
        x = jnp.asarray(GRID)
        rises = jnp.diff(x) * jnp.exp2(jnp.append(theta[RISES], 0.))
        dest = jnp.append(0., jnp.cumsum(rises) * (x[-1] / jnp.sum(rises)))
        rates = jnp.diff(dest) / jnp.diff(x)
        slopes = jnp.concatenate((rates[:1], prior._harmonic(rates[:-1], rates[1:]), jnp.ones(1)))
    elif design.shape in ("midtone", "regional", "combined"):
        x = dest = jnp.asarray(design.target * 100.)
        rates = jnp.ones(4)
        slopes = jnp.ones(5)
        if design.shape == "regional":
            slopes = slopes.at[1:4:2].set(jnp.exp2(theta[TANGENTS]))
        else:
            slopes = slopes.at[2].set(jnp.exp2(theta[TANGENTS.start]))
    else:
        return y
    i = jnp.searchsorted(x[1:-1], y, side="right", method="compare_all")
    t = (jnp.where(y > x[-1], x[-1], y) - x[i]) / (x[i + 1] - x[i])
    f = prior._rational(t, rates[i], slopes[i], slopes[i + 1])
    return jnp.where(y > x[-1], y, dest[i] + (dest[i + 1] - dest[i]) * f)


def curve(x, theta, design):
    anchors = jnp.stack(tone.input_nits(theta[9:FIT + 1]))
    y = tone._curve(x, anchors, 0., theta[FIT], target=design.target,
                    split_fit=theta[HIGH_FIT] if design.split else None,
                    extended=design.shape != "current")
    return _reshape(y, theta, design)


def brightness(points):
    energy = points[..., 0]**2 + tone.HK * stages._chroma(points[..., 1:])
    return jnp.where(energy > 0., jnp.sqrt(jnp.where(energy > 0., energy, 1.)), 0.)


def apply_tone(points, theta, design):
    if design.shape == "current" and not design.shared:
        return tone.apply(points, theta[9:FIT + 1], black_j=0., with_slope=True, ja_driver=False)
    return map_brightness(points, lambda v: curve(v, theta, design))


def map_brightness(points, mapping):
    """Share the H–K ray and local contrast definition across Tone designs."""
    x = brightness(points)
    black = x == 0.
    h = jnp.where(black, 1., x)
    y, tangent = jax.jvp(mapping, (h,), (h,))
    gain = tone.ray_gain(points[..., 0], tone.HK * stages._chroma(points[..., 1:]), y, black)
    slope = jnp.where(black, 1., tangent / y)
    return points * gain[..., None], slope


def tint_weights(z, design):
    """Basis for the editable a/b pairs, including black fade and highlight tail."""
    if design.family == "broad":
        u = jnp.clip(z / 100., 0., 1.)

        def smooth(a, b):
            t = jnp.clip((z - a) / (b - a), 0., 1.)
            return t**2 * (3. - 2. * t)

        weights = [(256. / 27.) * u * (1. - u)**3, 16. * (u * (1. - u))**2]
        if len(design.levels) == 4:
            weights.append(smooth(GRID[4], 100.) - smooth(100., GRID[-1]))
        weights.append(smooth(GRID[4], GRID[-1]))
        return jnp.stack(weights, axis=-1)

    x = GRID[[0, *design.levels]]
    t = jnp.clip((z[..., None] - x[:-1]) / np.diff(x), 0., 1.)
    # Differences of successive clamped ramps are the piecewise linear weights.
    subtract_next = lambda v: v - jnp.concatenate((v[..., 1:], jnp.zeros_like(v[..., :1])), axis=-1)
    if design.family == "linear":
        return subtract_next(t)
    # Cubic Hermite interpolation, centered secants and a flat upper extension.
    basis = np.eye(len(x))[:, 1:]
    slopes = np.zeros_like(basis)
    slopes[0] = basis[1] / x[1]
    slopes[1:-1] = (basis[2:] - basis[:-2]) / (x[2:] - x[:-2])[:, None]
    offset = t * (1. - t) * np.diff(x)
    return (subtract_next(t**2 * (3. - 2. * t)) + (offset * (1. - t)) @ slopes[:-1]
            - (offset * t) @ slopes[1:])


def level(points, design):
    return brightness(points) if design.select_m else jnp.abs(points[..., 0])


def tint(points, theta, design):
    z = level(points, design)
    ab = points[..., 1:]
    values = theta[COLOR[:len(design.levels)]]
    if design.family == "linear" and design.levels == BASE_LEVELS and not design.responsive:
        moved = stages._adapt(z, ab, values)
    else:
        moved = ab + tint_weights(z, design) @ values
    if design.responsive:
        # A centered secant keeps contrast continuous even at linear knots.
        # The three unit directions form a tight frame, sum(u u^T) = 3 I / 2.
        derivative = ((tint_weights(z + 5., design) - tint_weights(z - 5., design)) @ values) * .1
        change = .75 * jnp.tanh((derivative @ DIRECTIONS.T) / .75)
        moved = moved + (2. / 3.) * ((ab @ DIRECTIONS.T) * change) @ DIRECTIONS
    if design.preserve_m:
        return density.preserve(points[..., 0], ab, moved)
    return jnp.concatenate((points[..., :1], moved), axis=-1)


def before_tone(theta, scene, *, protection=None):
    return warp_opened(theta, original.enter(theta, scene), protection=protection)


def warp_opened(theta, points, *, protection=None, angles=None):
    ab, stops = prior.components(points, theta[full.WARP], "midpoint",
                                 weight=None if protection is None else protection(points), angles=angles)
    return density.preserve(points[..., 0], points[..., 1:], ab) * jnp.exp2(stops)[..., None]


def after_tone(theta, toned, slope, *, lift=True):
    adjusted = density.follow_contrast(toned, slope, theta[BASE - 2])
    return compact.lift(adjusted, 0., 0., theta[BASE - 4], 0.) if lift else adjusted


def incoming(theta, scene, design):
    toned, slope = apply_tone(before_tone(theta, scene), theta, design)
    return after_tone(theta, toned, slope, lift=not design.before_lift)


def predict(theta, scene, *, mode, design):
    colored = tint(incoming(theta, scene, design), theta, design)
    if design.before_lift:
        colored = compact.lift(colored, 0., 0., theta[BASE - 4], 0.)
    return finish(theta, colored, mode)


def before_shoulder(theta, colored):
    ja, ab = colored[:, 0], colored[:, 1:]
    _, gain = stages._contrast(jnp.abs(ja), ab, *theta[density.SHOULDER.start - 2:density.SHOULDER.start])
    return ja, ab * gain[:, None]


def finish(theta, colored, mode, *, shadow=stages.chroma_slope.SHADOW_J, shape=1.):
    ja, ab = before_shoulder(theta, colored)
    shaped = stages._shoulder(ja, ab, theta[density.SHOULDER], shadow=shadow, shape=shape)
    return original.finish(shaped, theta[density.OUTPUT], mode)


def loss(z, scene, target, weights, active, *, mode, design):
    theta = decode(z, active, design)
    _, coords = predict(theta, scene, mode=mode, design=design)
    return jnp.average(jnp.sum((coords - target)**2, axis=-1), weights=weights)


render = jax.jit(predict, static_argnames=("mode", "design"))
gradient = jax.jit(jax.value_and_grad(loss), static_argnames=("mode", "design"))
