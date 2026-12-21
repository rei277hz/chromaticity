"""Black Level study with no tonal Appearance controls in the fit vector or forward path."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import control_model as original, full, full_search, stages, tone


# Keep the first two local starts and the first wide one from the first study.
_START_ROWS = [0, 1, original.STARTS // 2]
STARTS = len(_START_ROWS)
MID_GRAY = original.MID_GRAY
LIGHTNESS = ("separate", "lift", "extended", "merged")
EXTRA = ("black_level", "extended_black_level", "merged_black_level", "lift_chroma")
# Mutually exclusive curves, parametrized by their actual displacement at zero.
SCALES = np.array([.45 * MID_GRAY, .675 * MID_GRAY, .675 * MID_GRAY, .8])
_KEEP = np.array([i for i, name in enumerate(full.NAMES) if name not in original.TONAL])
NAMES = (*(full.NAMES[i] for i in _KEEP), *EXTRA)
RESET = np.r_[full.DEFAULTS[_KEEP], np.zeros(len(EXTRA))]
RESET_UNIT = np.r_[full.to_unit(full.DEFAULTS)[_KEEP], 0., 0., 0., .5]
_OUTPUT = slice(NAMES.index(stages.OUTPUT_NAMES[0]), len(_KEEP))
_SHOULDER = _OUTPUT.start - len(stages.SHOULDER_NAMES)


@dataclass(frozen=True)
class Design:
    lightness: str
    link: bool
    ja_only: bool

    @property
    def key(self):
        return "-".join((self.lightness, "linked" if self.link else "plain",
                         "ja" if self.ja_only else "ray"))

    def options(self):
        return {"ja_only": self.ja_only}

    def mask(self, mode):
        if mode not in ("xyz", "aces") or self.lightness not in LIGHTNESS:
            raise ValueError("Unknown chart mode or Black Level option")
        active = np.ones(len(NAMES), dtype=bool)
        active[_OUTPUT] = mode == "aces"
        active[full.BLACK_INDEX] = self.lightness == "separate"
        active[-4:] = (self.lightness in ("separate", "lift"), self.lightness == "extended",
                       self.lightness == "merged", self.link)
        return active


DESIGNS = tuple(Design(lightness, link, ja_only)
                for lightness in LIGHTNESS for link in (False, True) for ja_only in (False, True))
BASELINE = Design("separate", False, False)
FACTORS = (
    ("Remove Black Compression", "lightness", "separate", "lift"),
    ("Extend Black Level", "lightness", "lift", "extended"),
    ("Merge vs extended", "lightness", "extended", "merged"),
    ("Merge vs separate", "lightness", "separate", "merged"),
    ("Apply Warp Exposure to J_A only", "ja_only", False, True),
    ("Add Lift Chroma", "link", False, True),
)


def initial_points(mode, *, count=STARTS):
    n = original.STARTS if count == STARTS else count
    points = original.initial_points(mode, count=n)
    black = points[:, original.NAMES.index("black_level")]
    link = original.balanced_samples(1, full_search.SEED + 4, n)[:, 0]
    local = original.local_rows(n)
    link[local] = .5 + .24 * (link[local] - .5)
    link[:2 if mode == "aces" else 1] = .5
    # All curves start at the same native displacement despite their different ceilings.
    wide = black * (SCALES[0] / SCALES[1])
    draws = np.column_stack((points[:, _KEEP], black, wide, wide, link))
    return draws[_START_ROWS] if count == STARTS else draws


def decode_common(z):
    # The shared unit decoder also applies the existing knee-dependent slope limit.
    return full.from_unit(jnp.zeros(len(full.NAMES)).at[_KEEP].set(z))[_KEEP]


def decode(z, active):
    z = jnp.where(active, z, RESET_UNIT)
    common = decode_common(z[:-4])
    extra = z[-4:].at[-1].set(2. * z[-1] - 1.) * SCALES
    return jnp.where(active, jnp.concatenate((common, extra)), RESET)


def lift(toned, black, extended, merged, link):
    """Move J_A smoothly, preserving both gray anchors at ±M and the opponent hue."""
    ja = toned[..., 0]
    x = jnp.minimum(jnp.abs(ja) / MID_GRAY, 1.)
    standard = jnp.where(x <= .5, 1. - 2. * x**2, 2. * (1. - x)**2)
    # The extended curve has a constant slope from 1/4 to 3/4, with
    # quadratic joins. Its maximum slope magnitude is 4/3 instead of 2.
    wide = jnp.where(x <= .25, 1. - (8. / 3.) * x**2,
                     jnp.where(x < .75, (7. - 8. * x) / 6., (8. / 3.) * (1. - x)**2))
    # Keep the same maximum displacement and minimum slope as the extended
    # curve. Start its low slope at black. Match value and slope from below.
    t = jnp.clip(ja / MID_GRAY, -1., 1.)
    positive = jnp.where(t < .5, 1. - (4. / 3.) * t, (4. / 3.) * (1. - t)**2)
    negative = jnp.where(t < -.5, (8. / 3.) * (1. + t)**2, 1. - (4. / 3.) * t - 4. * t**2)
    delta = black * standard + extended * wide + merged * jnp.where(t >= 0., positive, negative)
    gain = 1. + link * (delta / SCALES[1])
    return jnp.concatenate(((ja + delta)[..., None], toned[..., 1:] * gain[..., None]), axis=-1)


def adapt_contrast(theta, lifted):
    ja = lifted[:, 0]
    height = jnp.abs(ja)
    adapted = stages._adapt(height, lifted[:, 1:], theta[full.EFFECTS.start:_SHOULDER - 2])
    _, gain = stages._contrast(height, adapted, *theta[_SHOULDER - 2:_SHOULDER])
    return ja, adapted * gain[:, None]


def predict(theta, scene, *, mode, ja_only=False, black_j=None):
    toned = original.apply_tone(theta, scene, black_j, ja_only=ja_only)
    lifted = lift(toned, *theta[-4:])
    ja, ab = adapt_contrast(theta, lifted)
    shaped = stages._shoulder(ja, ab, theta[_SHOULDER:_OUTPUT.start])
    return original.finish(shaped, theta[_OUTPUT], mode)


def loss(z, scene, target, weights, active, *, mode, ja_only):
    black = jnp.where(active[full.BLACK_INDEX], z[full.BLACK_INDEX], 0.)
    _, coords = predict(decode(z, active), scene, mode=mode, ja_only=ja_only,
                        black_j=tone.black_from_unit(black))
    return jnp.average(jnp.sum((coords - target)**2, axis=-1), weights=weights)


gradient = jax.jit(jax.value_and_grad(loss), static_argnames=("mode",))
render = jax.jit(predict, static_argnames=("mode",))
