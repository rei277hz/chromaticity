"""One-pass Toning study with exact Tone, linear Density and linear Exposure."""
from dataclasses import dataclass
from functools import cached_property
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_interleave, alt_model, alt_order_knots, alt_output, alt_tone, alt_toning
from . import balance_pipeline as pipeline, chart, control_appearance as appearance, control_density
from . import control_model, full, stages, warp_kernels, warp_model as prior, warp_pipeline


PREFIXES = ("XTBN", "HDTBN", "TDBNH", "TBHDN", "TBXN", "TBDNH")
APPEARANCES = ("SC", "CS")
HUES = ("rational", "linear")
PARENT = prior.PARENT
# The reference uses the shared placement published with the 32-start F9-044 fit.
LOCATIONS = (8.625254207195436, 54.66723157442984, 17.358071626463676, 36.09475060661091,
             57.33572571312268, 70.32616262775511, 60.72045744564676, 166.50835599593208,
             144.64581164113795, .25, .4974710985563657)

_EDITS = (
    "drop-exposure", "drop-midpoint-density", "drop-midpoint-hue", "drop-tangent", "drop-shadow",
    "drop-follow", "black-quadratic", "drop-black", "tint-opponent", "tint-linear", "tint-linear-fade",
    "tint-white", "tint-extend", "drop-middle", "sat-gain", "sat-contrast", "comp-rational",
    "comp-knee-default", "comp-slope-zero", "threshold-only", "cmy-amount",
)
REDUCTIONS = tuple((k,) for k in _EDITS[:3]) + (_EDITS[1:3],) + tuple((k,) for k in _EDITS[3:])
_CONFLICTS = ({"black-quadratic", "drop-black"}, {"tint-white", "tint-extend"},
              {"sat-gain", "sat-contrast"}, {"threshold-only", "cmy-amount"})
_WARP = np.arange(full.WARP.start, full.WARP.stop - 1).reshape(6, 5)
_DISABLED = {
    "drop-exposure": np.r_[_WARP[:, 0], full.WARP.stop - 1],
    "drop-midpoint-density": _WARP[:, 3],
    "drop-midpoint-hue": _WARP[:, 4],
    "drop-shadow": alt_tone.SHADOW,
    "drop-follow": appearance.FOLLOW,
    "drop-black": alt_black.LEVEL,
    "tint-white": alt_toning.PAIRS[-1],
    "tint-extend": alt_toning.PAIRS[-1],
    "drop-middle": alt_toning.PAIRS[1],
    "sat-gain": appearance.CONTRAST,
    "sat-contrast": appearance.PIVOT,
    "comp-knee-default": appearance.KNEE,
    "comp-slope-zero": appearance.SLOPE,
}


def compatible(edits):
    edits = set(edits)
    return edits.issubset(_EDITS) and not any(pair <= edits for pair in _CONFLICTS)


@dataclass(frozen=True)
class Design:
    prefix: str = "XTBN"
    appearance: str = "SC"
    hue: str = "rational"
    edits: tuple = ()
    locations: tuple | None = None

    def __post_init__(self):
        if self.prefix not in PREFIXES or self.appearance not in APPEARANCES or self.hue not in HUES:
            raise ValueError("Unknown balanced order or Hue interpolation")
        if not compatible(self.edits):
            raise ValueError("Unknown or incompatible reductions")
        object.__setattr__(self, "edits", tuple(sorted(set(self.edits))))
        object.__setattr__(self, "locations", LOCATIONS if self.locations is None else tuple(self.locations))
        if len(self.locations) != 11 or not .01 <= self.locations[10] <= .99:
            raise ValueError("Invalid balanced layout")
        self.layout

    @property
    def order(self):
        return self.prefix + self.appearance + "E"

    @property
    def key(self):
        base = "f9-044" if (self.prefix, self.appearance, self.hue) == ("XTBN", "SC", "rational") else (
            self.order + "-" + self.hue)
        return "-".join((base, *self.edits))

    @property
    def choice(self):
        return warp_kernels.CHOICES[44]

    @property
    def f9(self):
        # The shared placement and probe helpers use this to identify the learned pivot.
        return True

    @cached_property
    def layout(self):
        # The last position is the saturation pivot, independent of Black Level.
        return alt_interleave.Design(self.order, (*self.locations[:10], .5))

    @property
    def output(self):
        guard = next((k for k in self.edits if k in ("threshold-only", "cmy-amount")), "share-limit")
        return (guard, "shoulder-poly")

    @cached_property
    def controls(self):
        sat = ("sat-gain-contrast",)
        if "comp-rational" not in self.edits:
            sat += ("comp-soft",)
        return alt_model.Design.make({"tone": pipeline.tone_options(self), "appearance": sat,
                                      "output": self.output})

    def mask(self, mode):
        active = self.controls.mask(mode)
        for key in self.edits:
            if key in _DISABLED:
                active[_DISABLED[key]] = False
        return active

    def names(self):
        return self.controls.names()

    @cached_property
    def reset(self):
        values = self.controls.reset.copy()
        values[9:12] = self.layout.reset[9:12]
        return values

    @cached_property
    def origin(self):
        return self.controls._remap(self.layout.origin.copy(), True)

    def start(self, mode, point):
        z = self.controls._remap(self.layout.start(mode, point), False)
        z[_WARP[:, 0]] = .5 + (z[_WARP[:, 0]] - .5) / self.choice[1]
        bound = alt_black.maximum(alt_order_knots.BLACK, self.locations[6], self.locations[9])
        z[alt_black.LEVEL] = min(1., z[alt_black.LEVEL] * alt_black.compact.SCALES[2] / bound)
        if "comp-knee-default" in self.edits:
            # The fixed knee admits the entire slope range. Preserve the original draw.
            limit = stages.chroma_slope.slope_limit(.95 * z[appearance.KNEE])
            z[appearance.SLOPE] = .5 + (z[appearance.SLOPE] - .5) * limit
        return np.where(self.mask(mode), z, self.origin)

    def fields(self):
        return dict(prefix=self.prefix, appearance=self.appearance, hue=self.hue, edits=list(self.edits),
                    locations=list(self.locations), order=self.order,
                    controls={m: int(self.mask(m).sum()) for m in ("xyz", "aces")})

    @classmethod
    def read(cls, fields):
        d = cls(fields["prefix"], fields["appearance"], fields["hue"], tuple(fields["edits"]),
                tuple(fields["locations"]))
        if fields != d.fields():
            raise ValueError("Unmatched balanced model")
        return d


BASELINE = Design()
ORDERS = tuple(Design(*choice) for choice in product(PREFIXES, APPEARANCES, HUES))


def decode(z, active, design):
    theta = alt_model.decode(z, active, design.controls)
    # Decoders that remap fit coordinates can otherwise restore disabled sliders.
    if design.edits:
        theta = jnp.where(active, theta, design.reset)
    return theta


def physical(theta, design):
    return prior.physical(theta, design)


def advance(token, theta, points, knots, design, choice=None, *, inverse=False):
    with jax.named_scope("pg_" + token):
        if token in "HDXE":
            return pipeline.warp_step(token, theta, points, design, inverse=inverse)
        return pipeline.step(token, theta, points, knots, design, inverse=inverse)


def grade(theta, scene, *, design, display=False, inverse=False, knots=None):
    """Open AP1 round trip or forward Grade with the optional display limiter."""
    if display and inverse:
        raise ValueError("The display limiter has no unique inverse")
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    with jax.named_scope("pg_BlackSettings"):
        if "drop-black" not in design.edits:
            theta = alt_order_knots.settings(theta, knots)
    with jax.named_scope("pg_Enter"):
        points = chart.enter(scene) if inverse else control_model.enter(theta, scene)
    for token in reversed(design.order) if inverse else design.order:
        points = advance(token, theta, points, knots, design, inverse=inverse)
    with jax.named_scope("pg_Output"):
        if display:
            return alt_output.apply(design.output, theta, points)
        rgb = stages.output(chart.close(points), theta[control_density.OUTPUT], limit_to_gamut=False)
    if inverse:
        with jax.named_scope("pg_Linear"):
            return warp_pipeline.undo_linear(theta, rgb)
    return rgb


def predict(theta, scene, *, mode, design, knots=None):
    rgb = grade(theta, scene, design=design, display=mode == "aces", knots=knots)
    return control_model.score_rgb(rgb, mode)


render = jax.jit(predict, static_argnames=("mode", "design"))
