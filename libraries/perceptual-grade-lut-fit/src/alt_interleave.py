"""Fit-only split steps that share the original sliders and re-evaluate each local input."""
from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_model as model, control_appearance as appearance, control_model, control_protection, full
from . import control_landmarks, control_toning, tone


PARENT = model.PARENT
TOKENS = "WHDETBNSCAXedncsPRLU"
_HALVES = "edncs"
_PARTS = {"P": "D", "R": "D", "L": "N", "U": "N"}
_NAMES = {"P": "primary_density", "R": "midpoint_density", "L": "lower_toning", "U": "upper_toning"}
_PAIR = appearance.FIXED.landmarks.colors
_EXPOSURE, _DENSITY, _TRIM = (slice(full.WARP.start + i, full.WARP.stop - 1, 5) for i in (0, 1, 3))


@dataclass(frozen=True)
class Design:
    order: str = model.DEFAULT_ORDER
    locations: tuple | None = None

    def __post_init__(self):
        # Collapse complete pairs, even when another operation lies between them.
        # A residual lowercase or complementary token signals an unmatched pass.
        code = self.order
        for part in _HALVES:
            if code.count(part) == 2:
                code = code.replace(part, part.upper(), 1).replace(part, "")
        for left, right in ("PR", "LU"):
            if code.count(left) == code.count(right) == 1:
                code = code.replace(left, _PARTS[left]).replace(right, "")
        model.Design(order=code)
        if self.locations is not None:
            # Validate the five locations with the same ordered domains as the
            # earlier continuous Tone and Toning study.
            object.__setattr__(self, "locations", tuple(map(float, self.locations)))
            if (len(self.locations) != 11 + len(self.splits) or not 35. <= self.locations[6] <= 80.
                    or not control_landmarks.neutral(500.) - 1.e-9 <= self.locations[7] <= control_landmarks.neutral(2500.) + 1.e-9
                    or not 105. <= self.locations[8] <= 300. or not all(.25 <= s <= .75 for s in self.locations[9:11])
                    or not all(0. <= s <= 1. for s in self.locations[11:])):
                raise ValueError("Expected the continuous landmarks and a fraction for each repeated step")
            self._layout

    @cached_property
    def splits(self):
        return sorted(set(self.order) & set(_HALVES))

    @cached_property
    def _layout(self):
        return control_protection.Design("current", self.locations[5], "continuous", self.locations[:2],
                                         self.locations[2:5])

    @property
    def key(self):
        return "reference" if self.order == model.DEFAULT_ORDER else "order-" + self.order

    def fields(self):
        result = {"groups": {}, "constants": {}, "order": self.order}
        if self.locations is not None:
            result["locations"] = list(self.locations)
        return result

    @classmethod
    def read(cls, fields):
        result = cls(fields["order"], tuple(fields["locations"]) if "locations" in fields else None)
        if fields != result.fields():
            raise ValueError("Split passes require the reference controls")
        return result

    def names(self):
        return model.BASELINE.names()

    @cached_property
    def origin(self):
        if self.locations is None:
            return model.BASELINE.origin
        unit = model.BASELINE.origin.copy()
        unit[9:12] = tone.to_unit(self.reset[9:control_toning.FIT + 1])[:3]
        return unit

    @cached_property
    def reset(self):
        if self.locations is None:
            return model.BASELINE.reset
        theta = model.BASELINE.reset.copy()
        theta[9:11] = self._layout.reset[9:11]
        theta[11] = control_toning.nits(self.locations[7])
        return theta

    def mask(self, mode):
        return model.BASELINE.mask(mode)

    def start(self, mode, point):
        z = model.BASELINE.start(mode, point)
        if self.locations is not None:
            # Retain the matched Warp rotations, Squared Follow and extended
            # Strength. Only source locations and interpolated tints move.
            mapped = self._layout.start(mode, point)
            if z[11] == model.BASELINE.origin[11]:
                z[11] = self.origin[11]
            z[9:11], z[_PAIR] = mapped[9:11], mapped[_PAIR]
            for indices in _PAIR.T:
                z[indices[-1]] = np.interp(self.locations[8], self._layout.landmarks.knots[1],
                                            np.r_[.5, mapped[indices]])
        return z


BASELINE = Design()


def decode(z, active, design):
    return model.decode(z, active, model.BASELINE)


def _step(token, theta, share=.5):
    """Return the original operation and its effective settings for this pass."""
    if token in model.PARTS:
        return token, theta
    theta = jnp.asarray(theta)
    if token == "e":
        # The EV multiplier preserves the saturation used for protection.
        return "E", theta.at[_EXPOSURE].set(share * theta[_EXPOSURE])
    if token == "d":
        # The signed ray correction preserves H–K brightness. The ratio C/|J_A|
        # accumulates log gains from both the primary and the midpoint term.
        fraction = 100. * ((1. + .01 * theta[_DENSITY])**share - 1.)
        return "D", theta.at[_DENSITY].set(fraction).at[_TRIM].set(share * theta[_TRIM])
    if token == "n":
        return "N", theta.at[_PAIR].set(share * theta[_PAIR])
    if token == "s":
        # On either side of the pivot, successive contrast factors multiply.
        k = appearance.CONTRAST
        return "S", theta.at[k].set(theta[k]**share)
    if token == "c":
        # In reciprocal excess chroma the rational shoulder adds q/100.
        return "C", theta.at[appearance.STRENGTH].multiply(share)
    if token in ("P", "R"):
        return "D", theta.at[_TRIM if token == "P" else _DENSITY].set(0.)
    if token in ("L", "U"):
        return "N", theta.at[_PAIR[3:] if token == "L" else _PAIR[:3]].set(0.)
    raise ValueError(f"Unknown stage token {token}")


def advance(token, theta, points, knots=None, share=.5):
    operation, settings = _step(token, theta, share)
    if knots is not None and operation in ("T", "B", "N"):
        from . import alt_order_knots
        return alt_order_knots.advance(operation, settings, points, knots)
    return model.advance(operation, settings, points, model.BASELINE)


def steps(design, knots, *, inspect=False):
    seen = set()
    order = design.order.replace("A", "SC") if inspect and knots is not None else design.order
    for token in order:
        share = .5
        if knots is not None and token in design.splits:
            share = knots[-1][design.splits.index(token)]
            if token in seen:
                share = 1. - share
            seen.add(token)
        yield token, share


def predict(theta, scene, *, mode, design, knots=None):
    if knots is None and design.locations is not None:
        from . import alt_order_knots
        knots = alt_order_knots.knots(design.locations)
    if knots is not None:
        from . import alt_order_knots
        theta = alt_order_knots.settings(theta, knots)
    points = control_model.enter(theta, scene)
    for token, share in steps(design, knots):
        points = advance(token, theta, points, knots, share)
    return model.output(theta, points, mode, model.BASELINE)


render = jax.jit(predict, static_argnames=("mode", "design"))


def screen(design, theta, scene, mode, weights):
    """Run each original screen at the actual input and settings of that pass."""
    # Import diagnostic probes outside the traced search worker.
    from . import alt_diagnostics as checks, alt_order_knots

    if design.locations is None and set(design.order) <= model.PARTS.keys():
        original = model.Design(order=design.order)
        return checks.measure(theta, original, scene, mode, None, weights, None)["screens"]
    if mode not in ("xyz", "aces"):
        raise ValueError(f"Invalid replay mode {mode}")
    theta = jnp.asarray(theta)
    points = checks._ENTER(theta, scene)
    knots = None if design.locations is None else alt_order_knots.knots(design.locations)
    if knots is not None:
        theta = alt_order_knots.settings(theta, knots)
    result = {}
    # With a learned transition inspect S and C separately at their real inputs.
    for part, share in steps(design, knots, inspect=True):
        operation, settings = _step(part, theta, share)
        stage = model.PARTS[operation]
        name = _NAMES.get(part, stage)
        if part in _HALVES:
            name += "_2" if name + "_1" in result else "_1"
        if knots is not None and operation == "T":
            record = alt_order_knots.check_tone(settings, points, knots)
            points = jax.jit(alt_order_knots.tone)(settings, points, knots)
        elif knots is not None and operation == "B":
            record = alt_order_knots.check_black(settings, points, knots)
            points = jax.jit(alt_order_knots.black)(settings, points, knots)
        elif knots is not None and operation == "N":
            record = alt_order_knots.check_toning(settings, points, knots, weights)
            points = jax.jit(alt_order_knots.advance, static_argnums=0)("N", settings, points, knots)
        else:
            if operation in model.SPLIT:
                law = inspector = model.split_module(operation)
                options = operation
            else:
                law, inspector = model.module(stage), checks._CHECKS[stage]
                options = ()
            kwargs = {"weights": weights} if operation in "NASC" else {}
            record = inspector.screen(options, settings, points, **kwargs)
            points = jax.jit(law.apply, static_argnums=0)(options, settings, points)
        if part in ("L", "U", "n") and "pair_labels" in record:
            # Express sensitivities in the original shared slider units.
            indices = slice(3) if part == "L" else slice(3, None) if part == "U" else slice(None)
            record["pair_labels"] = record["pair_labels"][indices]
            for key in ("mean_pair_sensitivity", "peak_pair_sensitivity"):
                if record.get(key) is not None:
                    record[key] = [v * (.5 if part == "n" else 1.) for v in record[key][indices]]
        result[name] = checks._safe(record, {})[0]
        if operation == "T":
            points, follow, _ = checks._check_follow(settings, *points)
            result["follow"] = checks._safe(follow, {})[0]
    if mode == "aces":
        record = checks._CHECKS["output"].screen((), theta, points)
        result["output"] = checks._safe(record, {})[0]
    return result
