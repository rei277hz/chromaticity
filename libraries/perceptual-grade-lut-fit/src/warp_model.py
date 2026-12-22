"""Late Exposure in the two leading orders, their curve hybrids and exact-Tone controls."""
from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_interleave, alt_model, alt_order_knots, alt_output
from . import chart, control_density, control_landmarks, control_model, control_slope, full, stages
from . import warp_kernels as kernels, warp_pipeline as pipeline


PARENT = alt_model.PARENT
FAMILIES = ("split", "together", "f9", "hybrid-split", "hybrid-together")
CONTROLS = (*FAMILIES, "exact-split", "exact-together")
# Published full-precision placements, shared between all nine grades.
_SPLIT = (5.917174475506999, 51.88136912631422, 13.538196526743981, 36.5037098362086,
          56.63058431544195, 65.13990746019311, 58.36750123191751, 189.89681155754423,
          184.57288515215075, .28840364704630705, .5)
_TOGETHER = (6.14323873496644, 52.29419624882059, 14.202026065071486, 36.34788985236182,
             58.309754141093215, 66.12113039205191, 59.368418016350795, 191.3666948013825,
             184.62623924281678, .2641030160982321, .5012377128891083)
_F9 = (*control_slope.TONE, *control_slope.TONING, 65., 60.83948829418135,
       control_landmarks.PEAK, control_landmarks.PEAK, .2685038008262441, .5)
_TANGENT = ("tone-kernel-tangent",)
_OUTPUT = ("share-limit", "shoulder-poly")
_EXPOSURES = slice(full.WARP.start, full.WARP.stop - 1, 5)


@dataclass(frozen=True)
class Design:
    family: str
    index: int = 0
    locations: tuple | None = None

    def __post_init__(self):
        if self.family not in CONTROLS or not 0 <= self.index < len(kernels.CHOICES):
            raise ValueError("Unknown Warp family or interpolation")
        if self.locations is None:
            seed = _F9 if self.f9 else _TOGETHER if self.family.endswith("together") else _SPLIT
            object.__setattr__(self, "locations", seed)
        if len(self.locations) != 11 or self.f9 and not .01 <= self.locations[10] <= .99:
            raise ValueError("Invalid Warp layout")
        self.layout

    @property
    def order(self):
        if self.family == "f9":
            return "XTBNAE"
        return "TDBNHCSE" if self.family.endswith("together") else "TDBLHUCSE"

    @property
    def f9(self):
        return self.family == "f9" or self.family.startswith("hybrid-")

    @property
    def exact(self):
        return self.f9 or self.family.startswith("exact-")

    @property
    def choice(self):
        return kernels.CHOICES[self.index]

    @property
    def key(self):
        return self.family if not self.index else f"{self.family}-{self.index:03}"

    @cached_property
    def layout(self):
        # F9 uses a cubic negative branch. Its eleventh constant is the
        # saturation pivot, independent of the layout helper's negative join.
        loc = (*self.locations[:10], .5) if self.f9 else self.locations
        return alt_interleave.Design(self.order, loc)

    @cached_property
    def controls(self):
        groups = {"tone": _TANGENT} if self.exact else {}
        if self.f9:
            groups.update(appearance=("comp-soft", "sat-gain-contrast"), output=_OUTPUT)
        return alt_model.Design.make(groups)

    def mask(self, mode):
        return self.controls.mask(mode)

    def names(self):
        return self.controls.names()

    @cached_property
    def reset(self):
        result = self.controls.reset.copy()
        result[9:12] = self.layout.reset[9:12]
        return result

    @cached_property
    def origin(self):
        return self.controls._remap(self.layout.origin.copy(), True)

    def start(self, mode, point):
        z = self.controls._remap(self.layout.start(mode, point), False)
        z[_EXPOSURES] = .5 + (z[_EXPOSURES] - .5) / self.choice[1]
        if self.f9:
            bound = alt_black.maximum(alt_order_knots.BLACK, self.locations[6], self.locations[9])
            z[alt_black.LEVEL] = min(1., z[alt_black.LEVEL] * alt_black.compact.SCALES[2] / bound)
        return np.where(self.mask(mode), z, self.origin)

    def fields(self):
        warp = kernels.describe(self.choice)
        return dict(family=self.family, index=self.index, locations=list(self.locations), order=self.order,
                    parent=self.family if self.index else None, warp=warp,
                    controls={m: int(self.mask(m).sum()) for m in ("xyz", "aces")},
                    label=self.key + " " + " / ".join(map(str, warp.values())))

    @classmethod
    def read(cls, fields):
        d = cls(fields["family"], fields["index"], tuple(fields["locations"]))
        if fields != d.fields():
            raise ValueError("Unmatched Warp model")
        return d


def decode(z, active, design):
    return alt_model.decode(z, active, design.controls)


def physical(theta, design):
    values = np.array(alt_order_knots.settings(theta, alt_order_knots.knots(design.locations)))
    values[_EXPOSURES] *= design.choice[1]
    return values


def advance(token, theta, points, knots, design, choice, *, inverse=False):
    with jax.named_scope("pg_" + token):
        if token in "DHXE":
            return kernels.apply(token, theta, points, choice, inverse=inverse)
        return pipeline.advance(token, theta, points, knots, f9=design.f9, exact=design.exact, inverse=inverse)


def grade(theta, scene, *, design, display=False, inverse=False, knots=None, choice=None):
    """AP1 to AP1, independent of the scoring transform and its derivative."""
    if display and inverse:
        raise ValueError("The display limiter has no unique inverse")
    if knots is None:
        knots = alt_order_knots.knots(design.locations)
    choice = design.choice if choice is None else choice
    with jax.named_scope("pg_BlackSettings"):
        theta = alt_order_knots.settings(theta, knots)
    with jax.named_scope("pg_Enter"):
        points = chart.enter(scene) if inverse else control_model.enter(theta, scene)
    order = design.order.replace("A", "SC")
    for token in reversed(order) if inverse else order:
        points = advance(token, theta, points, knots, design, choice, inverse=inverse)
    with jax.named_scope("pg_Output"):
        if display and design.f9:
            return alt_output.apply(_OUTPUT, theta, points)
        rgb = stages.output(chart.close(points), theta[control_density.OUTPUT], limit_to_gamut=display)
    if inverse:
        with jax.named_scope("pg_Linear"):
            return pipeline.undo_linear(theta, rgb)
    return rgb


def predict(theta, scene, *, mode, design, knots=None, choice=None):
    rgb = grade(theta, scene, design=design, display=mode == "aces", knots=knots, choice=choice)
    return control_model.score_rgb(rgb, mode)


render = jax.jit(predict, static_argnames=("mode", "design"))
