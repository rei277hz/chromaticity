"""Composable, opt-in Grade experiments with the same matched starts as the hue study."""
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np

from . import control_appearance as response, control_compact, control_density, control_hue as prior
from . import control_landmarks, control_model, control_toning


STARTS = prior.STARTS
FULL_FIT = prior.FULL_FIT
PARENT = prior.PARENT
STAGES = ("warp", "tone", "black", "toning", "appearance", "output")
EXTENSIONS = {"warp_controls": "warp", "tone_sources": "tone", "output_controls": "output"}
DEFAULT_ORDER = "WTBNA"
WHOLE = dict(zip(DEFAULT_ORDER, STAGES[:-1], strict=True))
SPLIT = {"H": "hue", "D": "density", "E": "exposure", "X": "hue_density",
         "S": "saturation", "C": "compression"}
PARTS = {**WHOLE, **SPLIT}
REFINE = {"max_iterations": 750, "solver": "scaled"}
REFINE_STARTS = 32
SHARED = {"tone-peak-shared": (-3, 500., 2500., "shared_peak"),
          "black-endpoint-shared": (-2, 35., 80., "shared_endpoint"),
          "black-fraction-shared": (-1, .25, .75, "shared_fraction")}
FIXED_SHOULDERS = ("power-half", "power-one", "power-two", "shoulder-poly")
REDUCED = ("share-threshold", "share-limit", "limit-only", "threshold-only", "cmy-amount")


def module(stage, options=()):
    # Each independent Buck search depends only on the module it exercises.
    if stage not in STAGES and stage not in EXTENSIONS:
        raise ValueError(f"Unknown stage {stage}")
    law = import_module(".alt_" + stage, __package__)
    if not set(options) <= law.OPTIONS.keys():
        for extra, owner in EXTENSIONS.items():
            if owner == stage:
                return module(extra)
    return law


def compatible(stage, options):
    law = module(stage, options)
    if not set(options) <= law.OPTIONS.keys():
        return False
    factors = [law.OPTIONS[k][0] for k in options]
    return len(set(factors)) == len(options) and law.compatible(options)


@dataclass(frozen=True)
class Design:
    edits: tuple = ()
    constants: tuple = ()
    order: str = DEFAULT_ORDER

    def __post_init__(self):
        if sorted(self.order.replace("W", "HDE").replace("X", "HD").replace("A", "SC")) != sorted("HDETBNSC"):
            raise ValueError("Each operation between Linear and Output must occur exactly once")
        edits = dict(self.edits)
        if ("W" not in self.order and any(not k.startswith("drop-") for k in edits.get("warp", ()))
                or "A" not in self.order and "appearance" in edits):
            raise ValueError("Split stages require their original curves")
        if tuple(k for k in STAGES if k in dict(self.edits)) != tuple(k for k, _ in self.edits):
            raise ValueError("Stages must be unique and in processing order")
        for stage, options in self.edits:
            if not options or tuple(sorted(options)) != options or not compatible(stage, options):
                raise ValueError(f"Incompatible {stage} edits {options}")
        if tuple(k for k, _ in self.constants) != tuple(sorted(set(self.ids) & SHARED.keys())):
            raise ValueError("Missing or duplicate shared constants")
        for name, value in self.constants:
            _, low, high, _ = SHARED[name]
            if not low <= value <= high:
                raise ValueError(f"Invalid {name} value")

    @cached_property
    def ids(self):
        return tuple(k for _, options in self.edits for k in options)

    @cached_property
    def key(self):
        prefix = () if self.order == DEFAULT_ORDER else ("order-" + self.order,)
        name = "_".join((*prefix, *self.ids)) or "reference"
        if self.constants or len(name) > 110:
            return name[:90] + "-" + sha256(repr((self.edits, self.constants)).encode()).hexdigest()[:16]
        return name

    @classmethod
    def make(cls, groups, constants=None, order=DEFAULT_ORDER):
        if set(groups) - set(STAGES):
            raise ValueError("Unknown model stage")
        return cls(tuple((s, tuple(sorted(groups[s]))) for s in STAGES if groups.get(s)),
                   tuple(sorted((constants or {}).items())), order)

    def fields(self):
        return {"groups": {stage: list(keys) for stage, keys in self.edits}, "constants": dict(self.constants),
                "order": self.order}

    @classmethod
    def read(cls, fields):
        return cls.make(**fields)

    @cached_property
    def laws(self):
        return {k: (module(k, options), options) for k, options in self.edits}

    def _config(self, mode):
        names = list(prior.BASELINE.names())
        reset = prior.BASELINE.reset.copy()
        active = prior.BASELINE.mask(mode)
        for law, options in self.laws.values():
            law.configure(options, names, reset, active)
        if mode == "xyz":
            active[control_density.OUTPUT] = False
        for name, value in self.constants:
            reset[SHARED[name][0]] = value
            if name == "tone-peak-shared":
                reset[11] = value
        return tuple(names), reset, active

    @cached_property
    def _display(self):
        return self._config("aces")

    def names(self):
        return self._display[0]

    @property
    def reset(self):
        return self._display[1]

    def mask(self, mode):
        return (self._display if mode == "aces" else self._config(mode))[2].copy()

    def _remap(self, z, origin):
        values = dict(self.constants)
        for law, options in self.laws.values():
            kwargs = {SHARED[k][3]: values[k] for k in options if k in values}
            law.start(options, z, origin, **kwargs)
        return z

    @cached_property
    def origin(self):
        return self._remap(prior.BASELINE.origin.copy(), True)

    def start(self, mode, point):
        z = self._remap(prior.BASELINE.start(mode, point), False)
        return np.where(self.mask(mode), z, self.origin)


BASELINE = Design()


def initial(stage):
    if stage == "reference":
        return [BASELINE]
    if stage in EXTENSIONS:
        return [Design.make({EXTENSIONS[stage]: keys}) for keys in module(stage).INITIAL]
    groups = [(k,) for k in module(stage).OPTIONS if k not in SHARED]
    if stage == "output":
        groups = [g for g in groups if g[0] not in REDUCED[2:]]
        groups.extend(("power-half", k) for k in REDUCED)
    if stage == "black":
        groups.append(("black-endpoint-free", "black-fraction-free"))
    return [Design.make({stage: keys}) for keys in groups]


def decode(z, active, design, *, locations=None):
    z = jnp.where(active, z, design.origin)
    theta = response.decode(z, active, prior.RESPONSE)
    theta = jnp.where(active, theta, design.reset)
    if locations is not None:
        for (key, _), value in zip(design.constants, locations, strict=True):
            theta = theta.at[SHARED[key][0]].set(value)
    for law, options in design.laws.values():
        theta = law.decode(options, z, theta)
    return theta


def apply(stage, design, theta, points):
    if stage in design.laws:
        law, options = design.laws[stage]
        return law.apply(options, theta, points)
    if stage == "warp":
        return control_toning.warp_opened(theta, points, angles=jnp.asarray(prior.BASELINE.angles, dtype=float))
    if stage == "tone":
        return response.map_tone(theta, points)
    if stage == "black":
        return control_compact.lift(points, 0., 0., theta[control_toning.BASE - 4], 0.)
    if stage == "toning":
        return control_landmarks.tint(points, theta, response.FIXED.landmarks)
    if stage == "appearance":
        return response.appearance(points, theta, prior.RESPONSE)
    raise ValueError(f"Invalid stage {stage}")


def follow(theta, toned, elasticity):
    return response.follow(toned, elasticity, theta, prior.RESPONSE.follow)


def output(theta, moved, mode, design):
    if mode == "aces" and "output" in design.laws:
        return control_model.score_rgb(apply("output", design, theta, moved), mode)
    return control_model.finish(moved, theta[control_density.OUTPUT], mode)


def split_module(token):
    return import_module(".alt_split_" + ("warp" if token in "XHDE" else "appearance"), __package__)


def advance(token, theta, points, design):
    if token in SPLIT:
        return split_module(token).apply(token, theta, points)
    moved = apply(WHOLE[token], design, theta, points)
    return follow(theta, *moved) if token == "T" else moved


def pipeline(order, theta, points, mode, design):
    for token in order:
        points = advance(token, theta, points, design)
    return output(theta, points, mode, design)


def from_warp(theta, warped, mode, design):
    if not design.order.startswith("W"):
        raise ValueError("Precomputed Warp requires Warp first after Linear")
    return pipeline(design.order[1:], theta, warped, mode, design)


def predict(theta, scene, *, mode, design):
    return pipeline(design.order, theta, control_model.enter(theta, scene), mode, design)


render = jax.jit(predict, static_argnames=("mode", "design"))
