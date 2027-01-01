"""Controlled PG-Hue-001 inputs. One horizontal line has exactly one J and M."""
from dataclasses import dataclass, asdict
from itertools import combinations

import jax
import numpy as np

from .. import ap1_guard, b16_cone, linear, pg012_model, pg013_model as model, pg013_spec as spec


@dataclass(frozen=True)
class OutputSettings:
    compression_strength: float = spec.DEFAULTS["compression_strength"]
    compression_knee: float = spec.DEFAULTS["compression_knee"]
    compression_density: float = spec.DEFAULTS["compression_density"]
    clip_negative: bool = False

    def __post_init__(self):
        for name in spec.OUTPUT_NAMES:
            lo, hi = spec.LIMITS[name]
            if not lo <= getattr(self, name) <= hi:
                raise ValueError(f"Out of range {name}")
        if self.clip_negative:
            raise ValueError("The chart requires signed scene RGB")

LABEL = "PG-Hue-001"
WIDTH, HEIGHT = 1920, 1080
EXTREME = 32.
SPACES = b16_cone.GAMUTS
# PG 0.1.3 retains PG 0.1.2's JMh Output and its exact calibration.
TABLE = pg012_model.tables()
TABLES = {key: t.astype(np.float64) for key, t in zip(SPACES, TABLE, strict=True)}
LOOKS = {
    "off": OutputSettings(),
    "full": OutputSettings(1.),
    "bright": OutputSettings(1., .65, spec.DENSITY_MIN),
    "dark": OutputSettings(1., .65, spec.DENSITY_MAX),
    "early": OutputSettings(1., 0.),
    "late": OutputSettings(1., spec.KNEE_MAX),
}
CONTRASTS = {
    "strength": ("off", "full"), "negative_density": ("bright", "full"),
    "positive_density": ("dark", "full"), "knee": ("early", "late"),
}
SDR = ("ACES", "OpenDRT", "AgX", "Khronos")
HDR = ("ACES_HDR", "OpenDRT_HDR")
NATIVE = {name: ("rec709" if name in ("Direct", "AgX", "Khronos") else "ap1")
          for name in ("Direct", *SDR, *HDR)}


def comparisons(hdr):
    views = HDR if hdr else SDR
    for name, gamut in NATIVE.items():
        if (name in HDR) == hdr:
            for factor, (a, b) in CONTRASTS.items():
                yield factor, (gamut, a, name), (gamut, b, name)
    for a, b in combinations(views, 2):
        for setting in ("off", "full"):
            yield "view_" + setting, ("ap1", setting, a), ("ap1", setting, b)


def renditions():
    return sorted({r for hdr in (False, True) for _, a, b in comparisons(hdr) for r in (a, b)})


def response(j):
    return spec.WHITE_RESPONSE * (np.abs(j) / 100.)**(1. / spec.GAMMA)


# Atlas reciprocals are linearly interpolated between positive corners.
# One constant across all three tables, including the row above 10,000 nits,
# bounds M/r without introducing the shape of any hue ridge into the ramp.
_MAX_R = response(spec.neutral(10000.))
_MAX_U = _MAX_R / (_MAX_R + .5)
# In this range the shipping vertical coordinate is 16*u.
assert _MAX_U < .25
_MAX_ROW = int(np.ceil(16. * _MAX_U))
MAX_RATIO = 1. / float(TABLE[:, :_MAX_ROW + 1, 3:].min())


def envelope(j):
    return response(j) * MAX_RATIO


def points(j, m, hue):
    angle = np.deg2rad(hue)
    return np.stack(np.broadcast_arrays(j, m * np.cos(angle), m * np.sin(angle)), axis=-1)


def capacity(space, j, hue):
    j, hue = np.broadcast_arrays(j, hue)
    r = response(j)
    return r * b16_cone._ratio(TABLES[space], hue, r / (r + .5), np)


_compress = jax.jit(model.compress, static_argnames=("gamut",))
_leave = jax.jit(model.leave)


def compress(source, setting, gamut):
    """Run the native LUT-fit model on the chart before RGB conversion."""
    if not jax.config.x64_enabled:
        raise RuntimeError("PG-Hue-001 requires JAX_ENABLE_X64=1")
    if not setting.compression_strength:
        return source
    return np.asarray(_compress(source, setting.compression_knee, setting.compression_density,
                                setting.compression_strength, gamut=gamut))


def decode(points, gamut):
    rgb = np.asarray(_leave(points))
    if gamut != "ap1":
        rgb = rgb @ (ap1_guard.gamut_matrix(gamut) @ linear.AP1_TO_XYZ_D65).T
    return rgb


@dataclass(frozen=True)
class Panel:
    name: str
    left: int
    top: int
    width: int
    height: int
    start: float
    stop: float
    nits: float | None

    @property
    def rect(self):
        return np.s_[self.top:self.top + self.height, self.left:self.left + self.width]

    @property
    def hue(self):
        return np.linspace(self.start, self.stop, self.width, endpoint=False)

    def levels(self):
        y = np.linspace(1., 0., self.height)
        if self.nits is None:
            light = np.geomspace(1000., .1, self.height)
            fraction = np.ones_like(y)
        else:
            light = np.full_like(y, self.nits)
            # The first 40% of the climb covers about one peak capacity.
            fraction = np.expm1(8. * np.log(2.) * y) / 255.
        j = np.array([spec.neutral(l) for l in light])
        return j, EXTREME * fraction * envelope(j)

    def rows(self, first, last):
        j, m = self.levels()
        return points(j[first:last, None], m[first:last, None], self.hue)


PANELS = (
    Panel("saturation", 0, 0, WIDTH, 400, 0., 360., 36.54),
    Panel("lightness", 0, 404, WIDTH, 396, 0., 360., None),
    Panel("red", 0, 804, 636, 276, -10., 70., 3.65),
    Panel("green", 642, 804, 636, 276, 90., 170., 3.65),
    Panel("blue_cyan", 1284, 804, 636, 276, 175., 295., 3.65),
)


def contract():
    return dict(label=LABEL, model=spec.MODEL, panels=[asdict(p) for p in PANELS],
                settings={k: asdict(v) for k, v in LOOKS.items()}, extreme=EXTREME, max_m_per_r=MAX_RATIO)
