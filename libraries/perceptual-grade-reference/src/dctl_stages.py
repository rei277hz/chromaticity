"""Reference equations for the current DCTL Tone, Adaptance and Appearance stages."""

from dataclasses import dataclass
import math

import numpy as np

from .appearance import Appearance
from .responses import HK, State, signed_hk
from .unified_chroma import _UnifiedTone
from ..color_core import chroma_slope
from ..color_core.scaled import Scalar as S, norm


LOW_Y = 0.015507796089266005
INPUT_WHITE_NITS = 203.
# Inward-rounded 0.1-nit endpoints preserve 0.001 in J/100 around White.
TONE_MIN_NITS = (.01, .1, 203.6)
TONE_MAX_NITS = (50., 202.4, 10000.)


@dataclass(frozen=True)
class ToneStageSettings:
    input_nits: tuple = (3.148082606120999, 36.54, 1000.0)
    fit: int = 0
    reference_nits: float = 203.0
    peak_nits: int = 1000
    black_compression_nits: float = 0.0

    def __post_init__(self):
        levels = np.asarray(self.input_nits, dtype=np.float64)
        if (levels.shape != (3,) or not np.isfinite(levels).all()
                or np.any(levels < TONE_MIN_NITS)
                or np.any(levels > TONE_MAX_NITS)
                or np.any(np.diff(levels) <= 0.0)):
            raise ValueError("Tone input levels must be strictly increasing and within their slider ranges")
        if self.reference_nits != 203.0:
            raise ValueError("Tone reference must be 203 nits")
        if self.peak_nits not in (500, 1000, 2000, 4000):
            raise ValueError("Tone peak must be 500, 1000, 2000, or 4000 nits")
        if self.fit not in (-2, -1, 0, 1, 2) or isinstance(self.fit, bool):
            raise ValueError("Tone fit must be an integer from -2 through 2")
        if not math.isfinite(self.black_compression_nits) or not 0.0 <= self.black_compression_nits <= 10.0:
            raise ValueError("Black Compression must be between 0 and 10 nits")
        object.__setattr__(self, "input_nits", tuple(float(value) for value in levels))


@dataclass(frozen=True)
class AdaptanceSettings:
    targets: tuple = ((0.0, 0.0),) * 4
    half_influence_saturation: float = 0.25

    def __post_init__(self):
        targets = np.asarray(self.targets, dtype=np.float64)
        if targets.shape != (4, 2) or not np.isfinite(targets).all():
            raise ValueError("Adaptance targets must be four finite a/b pairs")
        if np.any(np.abs(targets) > 100.0):
            raise ValueError("Adaptance targets must be between -100 and 100")
        if not math.isfinite(self.half_influence_saturation) or not 0.05 <= self.half_influence_saturation <= 1.0:
            raise ValueError("Adaptance half-influence saturation must be between 0.05 and 1")
        object.__setattr__(self, "targets", tuple(tuple(float(v) for v in row) for row in targets))


@dataclass(frozen=True)
class AppearanceSettings:
    saturation_contrast: float = 1.0
    saturation_pivot: float = 0.5
    shadow_chroma: float = 0.0
    highlight_chroma: float = 0.0
    tone_crossover: float = 0.45
    tone_crossover_width: float = 1.0
    chroma_compression_strength: float = 0.0
    saturation_knee: float = 0.65
    compression_slope: float = 0.0
    shadow_slope_transition: float = 10.0
    highlight_slope_transition: float = 985.0

    def __post_init__(self):
        ranges = (
            ("saturation_contrast", 0.1, 4.0),
            ("saturation_pivot", 0.01, 0.99),
            ("shadow_chroma", -4.0, 4.0),
            ("highlight_chroma", -4.0, 4.0),
            ("tone_crossover", 0.1, 1.4),
            ("tone_crossover_width", 0.25, 2.0),
            *((name, *limits) for name, limits in chroma_slope.LIMITS.items()),
        )
        for name, low, high in ranges:
            value = float(getattr(self, name))
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
            object.__setattr__(self, name, value)
        chroma_slope.validate_path(self)


class ToneStage(_UnifiedTone):
    """The latest DCTL Tone stage, including Black Compression up to 10 nits."""

    def __init__(self, settings=ToneStageSettings()):
        if not isinstance(settings, ToneStageSettings):
            raise TypeError("settings must be ToneStageSettings")
        self.dctl_settings = settings
        shadows, midtones, highlights = settings.input_nits
        super().__init__(settings, (shadows, midtones, INPUT_WHITE_NITS, highlights))

    def apply_state(self, state):
        result = self.apply(Appearance(state.q, state.ja))
        energy = result.ja * np.abs(result.ja) if self.active else state.energy
        return State(result.q, energy)

    def inverse_state(self, state):
        if not self.active:
            return state
        ja, ab = state.ja, state.q[..., 1:]
        chroma = np.hypot(ab[..., 0], ab[..., 1])
        mapped_height = np.hypot(ja, np.sqrt(HK * chroma))
        source_height = self.inverse(mapped_height)
        denominator = np.hypot(HK * chroma, 2.0 * ja * source_height) + HK * chroma
        gain = np.divide(2.0 * source_height**2, denominator,
                         out=np.ones_like(source_height), where=denominator > 0.0)
        source_ja, source_ab = ja * gain, ab * gain[..., None]
        source_chroma = np.hypot(source_ab[..., 0], source_ab[..., 1])
        q = np.concatenate((signed_hk(source_ja, source_chroma)[..., None], source_ab), axis=-1)
        energy = source_ja * np.abs(source_ja)
        return State(q, energy)


def _adaptance_targets_at(anchors, targets, height):
    shape = np.shape(height)
    values = np.asarray(height, dtype=np.float64).reshape(-1)
    result = np.empty((len(values), 2), dtype=np.float64)
    low = values < anchors[0]
    result[low] = targets[0] * (values[low] / anchors[0])[:, None]
    assigned = low.copy()
    for index in range(3):
        left, right = anchors[index:index + 2]
        active = (~assigned) & (values < right)
        fraction = np.divide(values - left, right - left,
                             out=np.zeros_like(values), where=right > left)
        result[active] = (targets[index] + (targets[index + 1] - targets[index])
                          * fraction[active, None])
        assigned |= active
    result[~assigned] = targets[-1]
    return result.reshape(shape + (2,))


def _bisect_multiplier(low, high, below_root):
    """Bisect a dimensionless inverse scale, independently for each sample."""
    for _ in range(60):
        middle = low + 0.5 * (high - low)
        below = below_root(middle)
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    return low + 0.5 * (high - low)


def _adaptance_step(a, b, target_a, target_b, reach, inverse):
    """Signed multiple of the tint using normalized opponent coordinates."""
    target_squared = target_a * target_a + target_b * target_b
    reach_squared = reach * reach
    base = reach_squared + target_squared
    strength = reach_squared + 1.25 * target_squared

    def weight(multiplier):
        # For inverse, the source is the destination minus multiplier * target.
        middle_a = a + target_a * (0.5 - multiplier)
        middle_b = b + target_b * (0.5 - multiplier)
        return strength / (base + middle_a * middle_a + middle_b * middle_b)

    if inverse:
        multiplier = _bisect_multiplier(0.0, 1.25, lambda m: weight(m) > m)
        # Evaluate at the recovered source. This also resolves very small
        # displacements accurately when a radius dwarfs the tint and reach.
        return -weight(multiplier)
    return weight(0.0)


def _displace_chroma(ab, targets, reach, inverse=False):
    """Direct rational Adaptance, with scalar bisection only in the inverse."""
    scale = np.maximum.reduce((np.max(np.abs(ab), axis=-1),
                               np.max(np.abs(targets), axis=-1), reach))
    scale = np.where(scale > 0.0, scale, 1.0)
    a, b = np.moveaxis(ab / scale[..., None], -1, 0)
    target_a, target_b = np.moveaxis(targets / scale[..., None], -1, 0)
    active = np.any(targets != 0.0, axis=-1)
    # Supply a nonzero denominator at black. A zero target is identity.
    normalized_reach = np.where(active, reach / scale, 1.0)
    step = _adaptance_step(a, b, target_a, target_b, normalized_reach, inverse)
    result = ab + targets * step[..., None]
    destination = -targets if inverse else targets
    result = np.where(np.all(ab == 0.0, axis=-1)[..., None], destination, result)
    return np.where(np.all(ab == -destination, axis=-1)[..., None], 0.0, result)


class AdaptanceStage:
    """Four DCTL neutral destinations with piecewise-linear tone targeting."""

    def __init__(self, settings=AdaptanceSettings(), tone=None):
        if not isinstance(settings, AdaptanceSettings):
            raise TypeError("settings must be AdaptanceSettings")
        if tone is None:
            raise ValueError("Adaptance requires the prepared Tone stage")
        self.settings = settings
        self.anchors = np.asarray(tone.target[1:], dtype=np.float64) * 100.0
        if self.anchors.shape != (4,) or np.any(self.anchors <= 0.0) or np.any(np.diff(self.anchors) <= 0.0):
            raise ValueError("Tone output anchors must be positive and increasing")
        self.active = bool(np.any(settings.targets))

    def apply_state(self, state, inverse=False):
        if not self.active:
            return state
        height = np.abs(state.ja)
        targets = _adaptance_targets_at(self.anchors, np.asarray(self.settings.targets), height)
        reach = self.settings.half_influence_saturation * height
        ab = _displace_chroma(state.q[..., 1:], targets, reach, inverse)
        chroma = np.hypot(ab[..., 0], ab[..., 1])
        q = np.concatenate((signed_hk(state.ja, chroma)[..., None], ab), axis=-1)
        return State(q, state.energy)

    def _scaled_target(self, height):
        if height < self.anchors[0]:
            fraction = height / S(self.anchors[0])
            return [S(value) * fraction for value in self.settings.targets[0]]
        for index in range(3):
            left, right = map(S, self.anchors[index:index + 2])
            if height < right:
                fraction = (height - left) / (right - left)
                return [S(a) + (S(b) - S(a)) * fraction
                        for a, b in zip(self.settings.targets[index],
                                        self.settings.targets[index + 1])]
        return list(map(S, self.settings.targets[-1]))

    def scaled_apply(self, q, ja, energy, inverse=False):
        q, ja, energy = list(map(S, q)), S(ja), S(energy)
        if not self.active:
            return q, ja, energy
        target = self._scaled_target(abs(ja))
        a, b = q[1], q[2]
        if not any(target):
            return q, ja, energy
        destination = [-value for value in target] if inverse else target
        if a == 0 and b == 0:
            return [signed_hk(ja, norm(destination)), *destination], ja, energy
        if a == -destination[0] and b == -destination[1]:
            return [signed_hk(ja, S()), S(), S()], ja, energy

        reach = S(self.settings.half_influence_saturation) * abs(ja)
        scale = max(abs(a), abs(b), abs(target[0]), abs(target[1]), reach)
        step = _adaptance_step(a / scale, b / scale, target[0] / scale,
                               target[1] / scale, reach / scale, inverse)
        out_a, out_b = a + target[0] * step, b + target[1] * step
        return [signed_hk(ja, norm((out_a, out_b))), out_a, out_b], ja, energy


def _contrast_gain(chroma, pivot, contrast):
    largest = np.maximum(chroma, pivot)
    ratio = np.divide(np.minimum(chroma, pivot), largest,
                      out=np.zeros_like(chroma), where=largest > 0.0)
    blend = contrast * (1.0 - ratio) + ratio
    return np.where(chroma < pivot, 1.0 / blend, blend)


def _tonal_gain(chroma, knee, amount, inverse):
    """Weight tonal stops by saturation, solving for the source radius on inverse."""
    if not np.any(amount):
        return 1.0
    scale = np.maximum(chroma, knee)
    scale = np.where(scale > 0.0, scale, 1.0)
    radius, knee = chroma / scale, knee / scale

    def forward_gain(multiplier):
        source = radius * multiplier
        weight = np.divide(source, source + knee, out=np.ones_like(source), where=knee > 0.0)
        return np.exp2(amount * weight)

    if inverse:
        full = np.exp2(-amount)
        return _bisect_multiplier(np.minimum(1.0, full), np.maximum(1.0, full),
                                  lambda m: m * forward_gain(m) < 1.0)
    return forward_gain(1.0)


def _appearance_radius_array(chroma, height, settings, inverse=False):
    pivot = height * chroma_slope.raw_saturation(settings.saturation_pivot)
    crossover = 100.0 * settings.tone_crossover
    offset = (height / crossover - 1.0) / settings.tone_crossover_width
    weight = np.clip(np.abs(offset), 0.0, 1.0)
    weight = weight * weight * (3.0 - 2.0 * weight)
    amount = np.where(offset < 0.0, settings.shadow_chroma, settings.highlight_chroma) * weight
    knee = (35.0 / (75.0 * 9.0)) * height
    if inverse:
        after_tone = chroma * _tonal_gain(chroma, knee, amount, True)
        return after_tone * _contrast_gain(after_tone, pivot, 1.0 / settings.saturation_contrast)

    total_gain = _contrast_gain(chroma, pivot, settings.saturation_contrast)
    after_gain = chroma * total_gain
    return after_gain * _tonal_gain(after_gain, knee, amount, False)


class AppearanceStage:
    """Saturation contrast, tonal chroma, then rational chroma compression."""

    def __init__(self, settings=AppearanceSettings()):
        if not isinstance(settings, AppearanceSettings):
            raise TypeError("settings must be AppearanceSettings")
        self.settings = settings
        self.active = any((settings.saturation_contrast != 1.0,
                           settings.shadow_chroma != 0.0,
                           settings.highlight_chroma != 0.0,
                           settings.chroma_compression_strength != 0.0))

    def apply_state(self, state):
        return self._map_state(state, False)

    def inverse_state(self, state):
        return self._map_state(state, True)

    def _map_state(self, state, inverse):
        if not self.active:
            return state
        ja = state.ja
        ab = state.q[..., 1:]
        chroma = np.hypot(ab[..., 0], ab[..., 1])
        if inverse:
            ja, expanded = chroma_slope.map_chroma(ja, chroma, self.settings, inverse=True)
            mapped = _appearance_radius_array(expanded, np.abs(ja), self.settings, inverse=True)
        else:
            shaped = _appearance_radius_array(chroma, np.abs(ja), self.settings)
            ja, mapped = chroma_slope.map_chroma(ja, shaped, self.settings)
        scale = np.divide(mapped, chroma, out=np.ones_like(mapped), where=chroma > 0.0)
        output_ab = ab * scale[..., None]
        output_chroma = np.hypot(output_ab[..., 0], output_ab[..., 1])
        q = np.concatenate((signed_hk(ja, output_chroma)[..., None], output_ab), axis=-1)
        energy = np.where(ja == state.ja, state.energy, ja * np.abs(ja))
        return State(q, energy)

    def scaled_apply(self, q, ja):
        return self._map_scaled(q, ja, False)

    def scaled_inverse(self, q, ja):
        return self._map_scaled(q, ja, True)

    def _map_scaled(self, q, ja, inverse):
        if not self.active:
            return q, ja
        chroma = norm(q[1:])
        if inverse:
            ja, expanded = _scaled_shoulder(ja, chroma, self.settings, True)
            mapped = _scaled_appearance_radius(expanded, abs(S(ja)), self.settings, inverse=True)
        else:
            shaped = _scaled_appearance_radius(chroma, abs(S(ja)), self.settings)
            ja, mapped = _scaled_shoulder(ja, shaped, self.settings, False)
        scale = mapped / chroma if chroma else S(1.0)
        ab = [value * scale for value in q[1:]]
        return [signed_hk(ja, norm(ab)), *ab], ja


def _scaled_shoulder(ja, chroma, settings, inverse):
    """Scalar counterpart using extended exponents throughout the reciprocal tails."""
    strength = settings.chroma_compression_strength
    knee = chroma_slope.raw_saturation(settings.saturation_knee)
    height = abs(S(ja))
    start = knee * height
    if not strength or chroma <= start:
        return ja, chroma
    white = chroma_slope.WHITE_J
    slope = settings.compression_slope if 0 < height < white else 0.
    shadow = settings.shadow_slope_transition
    highlight = settings.highlight_slope_transition

    def intersection(position, rate):
        gain = 1. - rate
        if gain * shadow <= position <= gain * highlight:
            return position / gain
        upper = position > gain * highlight
        width = white - highlight if upper else shadow
        p = gain * white - position if upper else position
        b = 2. - p / width
        distance = (2. * width / b) / (1. + (1. - 4. * rate / b / b)**.5)
        return white - distance if upper else distance

    if slope:
        axis = height
        if height < shadow:
            axis = shadow + shadow * (height - shadow) / height
        elif height > highlight:
            axis = highlight + (white - highlight) * (height - highlight) / (white - height)
        start = knee * intersection(axis - slope * chroma, slope * knee)
    excess = chroma - start
    denominator = 1. + (-strength if inverse else strength) * excess / 100.
    if denominator <= 0:
        raise ValueError("Chroma lies outside the inverse rational shoulder")
    mapped = start + excess / denominator
    if slope and mapped != chroma:
        level = intersection(axis + slope * (mapped - chroma), 0.)
        ja = -level if ja < 0 else level
    return ja, mapped


def _scaled_appearance_radius(chroma, height, settings, inverse=False):
    chroma, height = S(chroma), S(height)
    pivot = height * chroma_slope.raw_saturation(settings.saturation_pivot)
    crossover = S(100.0 * settings.tone_crossover)
    offset = (height / crossover - 1) / settings.tone_crossover_width
    weight = min(S(1.), abs(offset))
    weight = weight * weight * (3 - 2 * weight)
    amount = S(settings.shadow_chroma if offset < 0 else settings.highlight_chroma) * weight
    knee = (35.0 / (75.0 * 9.0)) * height

    def tonal_gain(radius):
        # The gain is bounded and depends only on the ratio of radius to knee.
        # Normalize the extended exponents before evaluating it in float64.
        scale = max(radius, knee)
        if not scale:
            return 1.0
        return _tonal_gain(float(radius / scale), float(knee / scale), float(amount), inverse)

    if inverse:
        after_gain = chroma * tonal_gain(chroma)
        return after_gain * _contrast_multiplier(after_gain, pivot, 1.0 / settings.saturation_contrast)

    contrast = _contrast_multiplier(chroma, pivot, S(settings.saturation_contrast))
    after_gain = chroma * contrast
    return after_gain * tonal_gain(after_gain)


def _contrast_multiplier(chroma, pivot, gain):
    chroma, pivot = S(chroma), S(pivot)
    if not pivot:
        return S(gain)
    if chroma < pivot:
        ratio = chroma / pivot
        return 1.0 / (gain * (1.0 - ratio) + ratio)
    if not chroma:
        return S(gain)
    ratio = pivot / chroma
    return gain * (1.0 - ratio) + ratio

