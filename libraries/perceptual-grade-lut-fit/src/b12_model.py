"""B12. Reversible open Grades and an independent forward-only node Output."""
from dataclasses import asdict, dataclass
import math
import sys

import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, b06_appearance, b06_model, b10_model, chart, control_appearance as app
from . import b12_capacity, control_density, stages
from .b10_model import backend, controls, decode, grade, physical, predict, render, settings


COMPRESSION = (app.STRENGTH, app.KNEE, app.SLOPE)


@dataclass(frozen=True)
class Design(b10_model.Design):
    node_output = True
    response_reserve = True
    order = "XTFBNSE"
    density_limit = b06_model.density_limit

    @property
    def key(self):
        return f"B12-{self.seed:03d}"

    def mask(self, mode):
        # Keep vector indices for paired Sobol draws only. No RGB limiter
        # coefficient belongs to either the open Grade or this node's Output.
        active = super().mask(mode)
        active[control_density.OUTPUT] = False
        active[list(COMPRESSION)] = mode == "aces"
        return active

    def appearance_stage(self, token, theta, points, knots, prepared, *, inverse):
        if token == "C":
            raise ValueError("B12 compression belongs to forward Output only")
        return super().appearance_stage(token, theta, points, knots, prepared, inverse=inverse)

    def finish_chart(self, theta, points, knots):
        # The fitting path supplies dynamic locations while placing landmarks.
        return b06_appearance.compress(theta, points, knots, self)


@dataclass(frozen=True)
class OutputSettings:
    sqrt_chroma_compression_strength: float = 0.
    saturation_knee: float = .65
    compression_density: float = 0.
    clip_negative: bool = False

    def __post_init__(self):
        if (not 0. <= self.sqrt_chroma_compression_strength <= math.sqrt(8.)
                or not 0. <= self.saturation_knee <= .95 or not -1. <= self.compression_density <= 1.
                or type(self.clip_negative) is not bool):
            raise ValueError("Invalid B12 Output controls")

    def apply(self, rgb, design):
        """Apply the historical three-parameter shoulder for archived B12 fits."""
        if self.sqrt_chroma_compression_strength:
            slope = self.compression_density * design.density_limit(self.saturation_knee)
            theta = jnp.asarray(design.reset).at[jnp.array(COMPRESSION)].set(jnp.array([
                self.sqrt_chroma_compression_strength, self.saturation_knee, slope]))
            points = chart.enter(rgb)
            mapped = design.finish_chart(theta, points, alt_order_knots.knots(design.locations))
            rgb = _decode_changed(rgb, points, mapped)
        return jnp.maximum(rgb, 0.) if self.clip_negative else rgb


def _decode_changed(rgb, points, mapped):
    # Invert chart.enter directly. Closing a very bright cone first can
    # round its response to 400 and lose the entire open highlight tail.
    response = chart.response_from_chart(mapped)
    magnitude = jnp.abs(response)
    low = jnp.minimum(magnitude, 200.)
    power = 27.13 * low / (400. - low) + .2713 * (magnitude - low)
    cones = jnp.sign(response) * power**(1. / .42) / chart.FL
    gray = cones[..., 1:2]
    decoded = gray + (cones - gray) @ chart.CONES_TO_AP1.T
    # Preserve bypassed samples exactly, including signed neutrals.
    changed = jnp.any(mapped != points, axis=-1, keepdims=True)
    return jnp.where(changed, decoded, rgb)


def capacity_density_limit(design, knee):
    """Use B12's density bound at the raw equal-saturation knee for every Transition."""
    position = knee / math.hypot(knee, stages.chroma_slope.SATURATION_AXIS_SCALE)
    return design.density_limit(position)


@dataclass(frozen=True)
class CapacityOutputSettings:
    """Node controls for the capacity shoulder. The open Grade has no Output settings."""
    compression_strength: float = 0.
    compression_knee: float = .65
    compression_limit: float = 1.
    compression_transition: float = 1.
    compression_density: float = 0.
    clip_negative: bool = False

    def __post_init__(self):
        if (not 0. <= self.compression_strength <= 1.
                or not 0. <= self.compression_knee < self.compression_limit <= 2.
                or not 0. <= self.compression_transition <= 1.
                or not -1. <= self.compression_density <= 1. or type(self.clip_negative) is not bool):
            raise ValueError("Invalid capacity Output controls")

    def apply_chart(self, points, design):
        knee = self.compression_knee
        slope = self.compression_density * capacity_density_limit(design, knee)
        return b12_capacity.compress(points, self.compression_strength, knee, self.compression_limit,
                                     self.compression_transition, slope, design.locations[5])

    def apply(self, rgb, design):
        """Apply once to the final open AP1 pixels, with optional negative clipping last."""
        if self.compression_strength:
            points = chart.enter(rgb)
            rgb = _decode_changed(rgb, points, self.apply_chart(points, design))
        return jnp.maximum(rgb, 0.) if self.clip_negative else rgb


def split_settings(design, mode, unit):
    """Publish physical sliders by owner. The optimizer's inactive slots stay private."""
    values = physical(decode(np.asarray(unit), design.mask(mode), design), design)
    active = design.mask("xyz")
    opened = {name: float(values[i]) for i, name in enumerate(design.names()) if active[i]}
    output = OutputSettings(*(float(values[i]) for i in COMPRESSION)) if mode == "aces" else None
    return dict(grade=opened, output=asdict(output) if output is not None else None)


def evaluate_stack(rgb, design, entries, *, output=None, inverse=False):
    """Each entry contains (unit coordinates, inverse direction). Output belongs to the stack."""
    if inverse and output is not None:
        raise ValueError("Only the open Stack can be inverted")
    values = jnp.asarray(rgb, dtype=jnp.float64)
    active = design.mask("xyz")
    sequence = tuple(entries)
    for unit, reverse in reversed(sequence) if inverse else sequence:
        theta = decode(np.asarray(unit), active, design)
        values = grade(theta, values, design=design, inverse=reverse != inverse)
    return values if output is None else output.apply(values, design)


def entry(selection, index):
    item = selection["next"][index]
    if index == 0:
        return b10_model.entry(selection, index)
    d = Design.read(item["design"])
    if d.key != item["code"] or d.seed != index - 1:
        raise ValueError("Unexpected B12 model")
    return d.key, d, sys.modules[__name__]
