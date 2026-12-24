"""Opt-in forward model for matched EXR control experiments."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from . import aces, chart, full, full_search, linear, metric, stages, tone, warp


STARTS = 8
MID_GRAY = float(100. * tone._TARGET[2])
TONAL = ("shadow_chroma", "highlight_chroma", "tone_crossover", "tone_crossover_width")
LIGHTNESS = ("current", "toe", "black")
EXTRA = ("toe_lift", "black_level", "chroma_retention")
SCALES = np.array([.25 * MID_GRAY, .45 * MID_GRAY, 1.])
NAMES = (*full.NAMES, *EXTRA)
RESET = np.r_[full.DEFAULTS, np.zeros(len(EXTRA))]
RESET_UNIT = np.r_[full.to_unit(full.DEFAULTS), np.zeros(len(EXTRA))]


@dataclass(frozen=True)
class Design:
    lightness: str
    tonal: bool
    retention: bool

    @property
    def key(self):
        return "-".join((self.lightness, "tonal" if self.tonal else "plain",
                         "retain" if self.retention else "standard"))

    def options(self):
        return {}

    def mask(self, mode):
        if mode not in ("xyz", "aces") or self.lightness not in LIGHTNESS:
            raise ValueError("Unknown chart mode or lightness control")
        active = np.ones(len(NAMES), dtype=bool)
        if mode == "xyz":
            active[full.OUTPUT] = False
        if not self.tonal:
            active[[NAMES.index(name) for name in TONAL]] = False
        active[-3:] = [self.lightness == "toe", self.lightness == "black", self.retention]
        return active


DESIGNS = tuple(Design(lightness, tonal, retention)
                for lightness in LIGHTNESS for tonal in (True, False) for retention in (False, True))
BASELINE = Design("current", True, False)
FACTORS = (
    ("Remove tonal chroma", "tonal", True, False),
    ("Add Toe Lift", "lightness", "current", "toe"),
    ("Add Black Level", "lightness", "current", "black"),
    ("Add Chroma Retention", "retention", False, True),
)


def local_rows(count):
    """Keep start IDs stable when extending the 32-start study with 32 local draws."""
    rows = np.arange(count)
    if count == 64:
        return (rows < 16) | (rows >= 32)
    return rows < (count + 1) // 2


def balanced_samples(width, seed, count):
    """Extend the original four local and four wide auxiliary Sobol draws."""
    points = qmc.Sobol(width, scramble=True, seed=seed).random_base2(count.bit_length() - 1)
    if count == STARTS:
        return points
    if count not in (32, 64):
        raise ValueError("Expected eight, 32 or 64 starts")
    return points[np.r_[0:4, 8:20, 4:8, 20:count]]


def initial_points(mode, *, count=STARTS):
    """Never change the Sobol dimension of any existing controls."""
    local = local_rows(count)
    n = int(local.sum())
    original = full_search.initial_points(chart_mode=mode, count=2 * n)
    points = np.tile(RESET_UNIT, (count, 1))
    points[local, :original.shape[1]] = original[:n]
    points[~local, :original.shape[1]] = original[n:count]
    # The alternatives share a normalized lift draw. Retention has its own dimension.
    extra = balanced_samples(2, full_search.SEED + 3, count)
    extra[local] *= .12
    extra[:2 if mode == "aces" else 1] = 0.
    points[:, -3:] = extra[:, [0, 0, 1]]
    return points


def decode(z, active):
    values = jnp.concatenate((full.from_unit(z[:len(full.NAMES)]), z[-3:] * SCALES))
    return jnp.where(active, values, RESET)


def lift(ja, toe, black):
    """Use at most one lift. The joined quadratics are monotone at both maxima."""
    x = jnp.minimum(jnp.abs(ja) / MID_GRAY, 1.)
    tail = 2. * (1. - x)**2
    # Use signed J directly near zero to preserve the derivative through black.
    toe_shape = jnp.where(x <= 1. / 3., 8. * (ja / MID_GRAY) * (1. - 2. * x),
                          jnp.sign(ja) * tail)
    pedestal = jnp.where(x <= .5, 1. - 2. * x**2, tail)
    return ja + toe * toe_shape + black * pedestal


def enter(theta, scene):
    matrix = linear.XYZ_D65_TO_AP1 @ linear.linear_matrix(theta[:9]) @ linear.AP1_TO_XYZ_D65
    return chart.enter(scene @ matrix.T)


def apply_tone(theta, scene, black_j, *, ja_only=None):
    opened = warp.apply(enter(theta, scene), theta[full.WARP], ja_only=ja_only)
    return tone.apply(opened, theta[9:full.WARP.start], black_j=black_j)


def finish(shaped, output, mode):
    """Return XYZ and modCAM16 UCS in the appropriate scoring domain."""
    rgb = stages.output(chart.close(shaped), output, limit_to_gamut=mode == "aces")
    return score_rgb(rgb, mode)


def score_rgb(rgb, mode):
    if mode == "aces":
        display = aces.display_linear(rgb)
        return display @ linear.REC709_TO_XYZ_D65.T, metric.ucs(display)
    if mode == "xyz":
        pixels = rgb @ linear.AP1_TO_XYZ_D65.T
        return pixels, metric.xyz_ucs(pixels)
    raise ValueError(f"Unknown chart mode {mode}")


def predict(theta, scene, *, mode, black_j=None):
    toe, black, retention = theta[-3:]
    toned = apply_tone(theta, scene, black_j)
    adjusted = toned.at[:, 0].set(lift(toned[:, 0], toe, black))
    shaped = stages.apply(adjusted, theta[full.EFFECTS], retention=retention)
    return finish(shaped, theta[full.OUTPUT], mode)


def loss(z, scene, target, weights, active, *, mode):
    _, coords = predict(decode(z, active), scene, mode=mode,
                        black_j=tone.black_from_unit(z[full.BLACK_INDEX]))
    return jnp.average(jnp.sum((coords - target)**2, axis=-1), weights=weights)


gradient = jax.jit(jax.value_and_grad(loss), static_argnames=("mode",))
render = jax.jit(predict, static_argnames=("mode",))
