"""DCTL-matching Stage 3B chart-space Warp.

This module intentionally does not use the legacy TonalWeb radial controls.
Stage 3B acts on signed (J_A, a, b), with H-K repair outside this map.
"""
from dataclasses import dataclass

import numpy as np

from ..perceptual_grade_core.model.tonal_web import (
    TonalWeb, WebSettings, angular_map, radial_map, smoother,
)
from .appearance import encode_cones
from .responses import State, signed_hk


_ZERO46 = ((0.,) * 6,) * 4
_ZERO45 = ((1.,) * 5,) * 4
_ZERO42 = ((0., 0.),) * 4
_TWO_PI = 2. * np.pi


def _validated_array(value, shape, name, lower=None, upper=None):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'{name} must be finite with shape {shape}')
    if lower is not None and np.any(result < lower):
        raise ValueError(f'{name} is below its supported range')
    if upper is not None and np.any(result > upper):
        raise ValueError(f'{name} is above its supported range')
    return result


@dataclass(frozen=True)
class Stage3BSettings:
    """Controls with the same meanings and bounds as the Stage 3B DCTL."""

    chroma_stops: tuple = _ZERO46
    hue_rotation: tuple = (0., 0., 0., 0.)
    hue_gap_ratios: tuple = _ZERO45
    scale_stops: tuple = _ZERO46
    adaptance: tuple = _ZERO42
    half_saturation: float = .25

    def __post_init__(self):
        fields = (
            ('chroma_stops', self.chroma_stops, (4, 6), -16., 16.),
            ('hue_gap_ratios', self.hue_gap_ratios, (4, 5), .1, 10.),
            ('scale_stops', self.scale_stops, (4, 6), -8., 8.),
            ('adaptance', self.adaptance, (4, 2), -100., 100.),
        )
        for name, value, shape, lower, upper in fields:
            array = _validated_array(value, shape, name, lower, upper)
            object.__setattr__(self, name, tuple(tuple(map(float, row)) for row in array))
        rotation = _validated_array(self.hue_rotation, (4,), 'hue_rotation', -180., 180.)
        object.__setattr__(self, 'hue_rotation', tuple(map(float, rotation)))
        half = float(self.half_saturation)
        if not np.isfinite(half) or not .05 <= half <= 1.:
            raise ValueError('half_saturation must be finite in [0.05, 1]')
        object.__setattr__(self, 'half_saturation', half)

    @property
    def active(self):
        return self.web_active or self.adaptance_active or self.scale_active

    @property
    def web_active(self):
        return self.chroma_active or self.hue_active

    @property
    def chroma_active(self):
        return bool(np.any(self.chroma_stops))

    @property
    def hue_active(self):
        return bool(np.any(self.hue_rotation) or
                    np.any(np.asarray(self.hue_gap_ratios) != 1.))

    @property
    def adaptance_active(self):
        return bool(np.any(self.adaptance))

    @property
    def scale_active(self):
        return bool(np.any(self.scale_stops))


def _target_ring(source, rotation, ratios):
    source = np.asarray(source, dtype=np.float64)
    ratios = np.asarray(ratios, dtype=np.float64)
    if np.all(ratios == 1.):
        return source + np.deg2rad(rotation)
    gaps = np.diff(np.r_[source, source[0] + _TWO_PI])
    weighted = gaps * np.r_[ratios, 1.]
    target = np.empty(6, dtype=np.float64)
    target[0] = source[0] + np.deg2rad(rotation)
    target[1:] = target[0] + np.cumsum(_TWO_PI * weighted[:5] / np.sum(weighted))
    return target


def _target_rings(geometry, settings):
    return np.asarray([
        _target_ring(geometry.angles[row], settings.hue_rotation[row], settings.hue_gap_ratios[row])
        for row in range(4)
    ])


def _toe(radii):
    values = .1 * np.asarray(radii, dtype=np.float64)
    smallest = np.minimum(2., np.min(values, axis=-1))
    powers = (smallest[..., None] / values) ** 8
    total = (smallest / 2.) ** 8 + np.sum(powers, axis=-1)
    return smallest / total ** .125


def _sector(angle, knots):
    angle = np.asarray(angle, dtype=np.float64)
    knots = np.asarray(knots, dtype=np.float64)
    if knots.ndim == 1:
        local = np.remainder(angle - knots[0], _TWO_PI) + knots[0]
        extended = np.r_[knots, knots[0] + _TWO_PI]
        index = np.minimum(np.searchsorted(extended, local, side='right') - 1, 5)
        left = extended[index]
        right = extended[index + 1]
        return index, (local - left) / (right - left), local
    local = np.remainder(angle - knots[..., 0], _TWO_PI) + knots[..., 0]
    extended = np.concatenate((knots, knots[..., :1] + _TWO_PI), axis=-1)
    index = np.minimum(np.sum(local[..., None] >= extended[..., 1:], axis=-1), 5)
    left = np.take_along_axis(extended, index[..., None], axis=-1)[..., 0]
    right = np.take_along_axis(extended, (index + 1)[..., None], axis=-1)[..., 0]
    return index, (local - left) / (right - left), local


def _field(angle, knots, values):
    angle = np.asarray(angle, dtype=np.float64)
    knots = np.asarray(knots, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if knots.ndim == 1:
        index, fraction, _ = _sector(angle, knots)
        extended = np.r_[values, values[0]]
        left = extended[index]
        right = extended[index + 1]
        return left + (right - left) * smoother(fraction)
    index, fraction, _ = _sector(angle, knots)
    extended = np.concatenate((values, values[..., :1]), axis=-1)
    left = np.take_along_axis(extended, index[..., None], axis=-1)[..., 0]
    right = np.take_along_axis(extended, (index + 1)[..., None], axis=-1)[..., 0]
    return left + (right - left) * smoother(fraction)


def _radial_inverse(value, coefficient, toe):
    value = np.asarray(value, dtype=np.float64)
    coefficient = np.asarray(coefficient, dtype=np.float64)
    low = value / np.maximum(1., coefficient)
    high = value / np.minimum(1., coefficient)
    for _ in range(64):
        middle = (low + high) / 2.
        mapped = radial_map(middle, coefficient, toe)
        below = mapped < value
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    return (low + high) / 2.


def _inverse_angle(output, weight, source, target):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    first = source[..., 0]
    first_edit = target[..., 0] - first
    wanted = np.remainder(output - first - weight * first_edit, _TWO_PI)
    low = np.zeros_like(wanted)
    high = np.full_like(wanted, _TWO_PI)
    for _ in range(64):
        middle = (low + high) / 2.
        angle = first + middle
        edit = angular_map(angle, source, target) - angle
        value = middle + weight * (edit - first_edit)
        below = value < wanted
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    return first + (low + high) / 2.


def _adaptance_delta(u, v, k, length, inverse):
    """Solve the DCTL's positive quartic travel equation in normalized units."""
    normalizer = np.maximum.reduce((np.abs(u), np.abs(v), length, k))
    normalizer = np.maximum(normalizer, 1.)
    along = u / normalizer
    across = v / normalizer
    step = np.divide(length, normalizer, out=np.zeros_like(length), where=normalizer > 0.)
    step = np.where(inverse, -step, step)
    limit = np.divide(k, normalizer, out=np.zeros_like(k), where=normalizer > 0.)
    center_travel = limit ** 4 + step ** 4 * .2
    across_squared = across ** 2
    speed_radius = along ** 2 + across_squared
    low = np.zeros_like(length)
    high = np.full_like(length, 2.)
    local = np.abs(step) <= .25 * np.sqrt(speed_radius)
    bound = np.divide(16. * center_travel,
                      limit ** 4 + speed_radius ** 2,
                      out=np.full_like(length, 2.),
                      where=(limit ** 4 + speed_radius ** 2) > 0.)
    high = np.where(local, np.minimum(high, bound), high)
    for _ in range(64):
        multiplier = (low + high) / 2.
        half_step = .5 * step * multiplier
        middle = along + half_step
        half_squared = half_step ** 2
        middle_squared = middle ** 2
        joint = middle_squared + across_squared
        mean = (limit ** 4 + joint ** 2 +
                2. * half_squared * (middle_squared + across_squared / 3.) +
                .2 * half_squared ** 2)
        integral = multiplier * mean
        below = integral < center_travel
        low, high = np.where(below, multiplier, low), np.where(below, high, multiplier)
    return (low + high) / 2. * length


def _stretch_segment_area(u, left_slope, right_slope):
    blend_area = u ** 3 * (1. - .5 * u)
    return left_slope * (u - blend_area) + right_slope * blend_area


def _stretch_integral(value, knots, slopes):
    result = np.zeros_like(value)
    for index in range(4):
        width = knots[..., index + 1] - knots[..., index]
        width_safe = np.where(width > 0., width, 1.)
        u = np.clip((value - knots[..., index]) / width_safe, 0., 1.)
        result += width * _stretch_segment_area(
            u, slopes[..., index], slopes[..., index + 1])
    return result + np.maximum(value - knots[..., -1], 0.) * slopes[..., -1]


def _stretch_inverse(value, knots, slopes):
    boundaries = np.zeros(value.shape + (5,), dtype=np.float64)
    for index in range(4):
        width = knots[..., index + 1] - knots[..., index]
        boundaries[..., index + 1] = boundaries[..., index] + .5 * width * (
            slopes[..., index] + slopes[..., index + 1])
    result = np.zeros_like(value)
    assigned = np.zeros(value.shape, dtype=bool)
    for index in range(4):
        active = (~assigned) & (value <= boundaries[..., index + 1])
        low = np.broadcast_to(knots[..., index], value.shape).copy()
        high = np.broadcast_to(knots[..., index + 1], value.shape).copy()
        base = boundaries[..., index]
        width = knots[..., index + 1] - knots[..., index]
        target = np.divide(value - base, width,
                           out=np.zeros_like(value), where=width > 0.)
        for _ in range(64):
            middle = (low + high) / 2.
            fraction = np.divide(middle - knots[..., index], width,
                                 out=np.zeros_like(value), where=width > 0.)
            area = _stretch_segment_area(
                fraction, slopes[..., index], slopes[..., index + 1])
            below = area < target
            low, high = np.where(below, middle, low), np.where(below, high, middle)
        result = np.where(active, (low + high) / 2., result)
        assigned |= active
    tail = knots[..., -1] + (value - boundaries[..., -1]) / slopes[..., -1]
    return np.where(assigned, result, tail)


class ChartWarp:
    """Float64 Stage 3B map matching the DCTL chart-space implementation."""

    def __init__(self, settings, tone):
        if not isinstance(settings, Stage3BSettings):
            raise ValueError('ChartWarp requires Stage3BSettings')
        self.settings = settings
        self.tone = tone
        self.geometry = TonalWeb(WebSettings(), tone, encoder=encode_cones).geometry
        self.target_rings = _target_rings(self.geometry, settings)

    def _web_parameters(self, ja):
        height = np.abs(ja)
        anchors = self.geometry.anchors
        row = np.clip(np.searchsorted(anchors, height, side='right') - 1, 0, 2)
        fraction = smoother((height - anchors[row]) / (anchors[row + 1] - anchors[row]))
        source = (self.geometry.angles[row] +
                  (self.geometry.angles[row + 1] - self.geometry.angles[row]) * fraction[..., None])
        target = (self.target_rings[row] +
                  (self.target_rings[row + 1] - self.target_rings[row]) * fraction[..., None])
        radii = np.exp(np.log(self.geometry.radii[row]) +
                       (np.log(self.geometry.radii[row + 1]) -
                        np.log(self.geometry.radii[row])) * fraction[..., None])
        chroma_stops = np.asarray(self.settings.chroma_stops)
        chroma = (chroma_stops[row] +
                  (chroma_stops[row + 1] - chroma_stops[row]) * fraction[..., None])
        return source, target, chroma, _toe(radii)

    def _web(self, chart, inverse):
        chart = np.asarray(chart, dtype=np.float64)
        if not self.settings.web_active:
            return chart.copy()
        ja, ab = chart[..., 0], chart[..., 1:]
        chroma = np.hypot(ab[..., 0], ab[..., 1])
        if not np.any(chroma):
            return chart.copy()
        source, target, chroma_stops, toe = self._web_parameters(ja)
        angle = np.arctan2(ab[..., 1], ab[..., 0])
        if inverse:
            if self.settings.chroma_active:
                coefficient = _field(angle, target, chroma_stops)
                source_chroma = _radial_inverse(chroma, np.exp2(coefficient), toe)
            else:
                source_chroma = chroma
            source_angle = (_inverse_angle(angle, smoother(source_chroma / toe), source, target)
                            if self.settings.hue_active else angle)
            return np.concatenate((ja[..., None], np.stack((source_chroma * np.cos(source_angle),
                                                             source_chroma * np.sin(source_angle)), axis=-1)), axis=-1)
        if self.settings.hue_active:
            mapped = angular_map(angle, source, target)
            output_angle = angle + smoother(chroma / toe) * (mapped - angle)
        else:
            output_angle = angle
        if self.settings.chroma_active:
            coefficient = _field(output_angle, target, chroma_stops)
            output_chroma = radial_map(chroma, np.exp2(coefficient), toe)
        else:
            output_chroma = chroma
        return np.concatenate((ja[..., None], np.stack((output_chroma * np.cos(output_angle),
                                                         output_chroma * np.sin(output_angle)), axis=-1)), axis=-1)

    def _adaptance(self, chart, inverse):
        chart = np.asarray(chart, dtype=np.float64)
        if not self.settings.adaptance_active:
            return chart.copy()
        ja, ab = chart[..., 0], chart[..., 1:]
        height = np.abs(ja)
        anchors = self.geometry.anchors
        index = np.clip(np.searchsorted(anchors, height, side='right') - 1, 0, 2)
        fraction = smoother((height - anchors[index]) / (anchors[index + 1] - anchors[index]))
        adaptance = np.asarray(self.settings.adaptance)
        targets = (adaptance[index] +
                   (adaptance[index + 1] - adaptance[index]) * fraction[..., None])
        targets *= smoother(height / anchors[0])[..., None]
        length = np.hypot(targets[..., 0], targets[..., 1])
        direction = np.divide(targets, length[..., None], out=np.zeros_like(targets), where=length[..., None] > 0.)
        active = (length > 0.) & (height > 0.)
        neutral = np.all(ab == 0., axis=-1) & active
        target_neutral = np.all(ab == (targets if inverse else -targets), axis=-1) & active
        k = self.settings.half_saturation * height
        u = np.sum(ab * direction, axis=-1)
        v = ab[..., 1] * direction[..., 0] - ab[..., 0] * direction[..., 1]
        delta = _adaptance_delta(u, v, k, length, inverse)
        signed = -delta if inverse else delta
        moved = ab + signed[..., None] * direction
        moved = np.where(neutral[..., None], np.where(inverse, -targets, targets), moved)
        moved = np.where(target_neutral[..., None], 0., moved)
        return np.where(active[..., None], np.concatenate((ja[..., None], moved), axis=-1), chart)

    def _scale(self, chart, inverse):
        chart = np.asarray(chart, dtype=np.float64)
        if not self.settings.scale_active:
            return chart.copy()
        ja, ab = chart[..., 0], chart[..., 1:]
        chroma = np.hypot(ab[..., 0], ab[..., 1])
        radius = np.hypot(ja, chroma)
        active = (chroma > 0.) & (radius > 0.)
        if not np.any(active):
            return chart.copy()
        lightness_fraction = np.divide(np.abs(ja), radius, out=np.ones_like(radius), where=radius > 0.)
        chroma_fraction = np.divide(chroma, radius, out=np.zeros_like(radius), where=radius > 0.)
        fade_t = np.minimum(10. * chroma_fraction, 1.)
        fade = fade_t * fade_t * (3. - 2. * fade_t)
        angle = np.arctan2(ab[..., 1], ab[..., 0])
        scale_controls = np.asarray(self.settings.scale_stops)
        slopes = []
        for row in range(4):
            stops = _field(angle, self.target_rings[row], scale_controls[row])
            slopes.append(np.exp2(fade * stops))
        slopes = np.stack(slopes, axis=-1)
        knots = []
        for anchor in self.geometry.anchors:
            denominator = (np.hypot(66. * chroma_fraction, 2. * anchor * lightness_fraction) +
                           66. * chroma_fraction)
            knots.append(np.divide(2. * anchor ** 2, denominator,
                                   out=np.zeros_like(radius), where=denominator > 0.))
        knots = np.stack([np.zeros_like(radius), *knots], axis=-1)
        ray_slopes = np.concatenate((slopes[..., :1], slopes), axis=-1)
        mapped = (_stretch_inverse(radius, knots, ray_slopes) if inverse else
                  _stretch_integral(radius, knots, ray_slopes))
        gain = np.divide(mapped, radius, out=np.ones_like(radius), where=radius > 0.)
        result = chart * gain[..., None]
        return np.where(active[..., None], result, chart)

    def apply_chart(self, chart, inverse=False):
        chart = np.asarray(chart, dtype=np.float64)
        if chart.shape[-1:] != (3,) or not np.isfinite(chart).all():
            raise ValueError('Chart Warp requires finite triples')
        if not self.settings.active:
            return chart.copy()
        result = chart
        if inverse:
            result = self._scale(result, True)
            result = self._adaptance(result, True)
            return self._web(result, True)
        result = self._web(result, False)
        result = self._adaptance(result, False)
        return self._scale(result, False)

    def _state(self, chart):
        ja, ab = chart[..., 0], chart[..., 1:]
        energy = ja * np.abs(ja)
        q = np.concatenate((signed_hk(ja, np.hypot(ab[..., 0], ab[..., 1]))[..., None], ab), axis=-1)
        return State(q, energy)

    def forward_state(self, state):
        if not self.settings.active:
            return State(np.array(state.q, copy=True), np.array(state.energy, copy=True))
        ja = state.ja
        chart = np.concatenate((ja[..., None], state.q[..., 1:]), axis=-1)
        return self._state(self.apply_chart(chart))

    def inverse_state(self, state):
        if not self.settings.active:
            return State(np.array(state.q, copy=True), np.array(state.energy, copy=True))
        ja = state.ja
        chart = np.concatenate((ja[..., None], state.q[..., 1:]), axis=-1)
        return self._state(self.apply_chart(chart, inverse=True))
