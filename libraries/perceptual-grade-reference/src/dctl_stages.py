"""Reference equations for the current DCTL Tone, Adaptance and Appearance stages."""

from dataclasses import dataclass
import math

import numpy as np

from .appearance import Appearance
from .responses import HK, State, signed_hk
from .unified_chroma import _UnifiedTone, radial_gain, _scaled_radial_gain
from ..color_core.scaled import Scalar as S, norm


LOW_Y = 0.015507796089266005


@dataclass(frozen=True)
class ToneStageSettings:
    input_nits: tuple = (3.148082606120999, 36.54, 203.0, 1000.0)
    fit: int = 0
    reference_nits: float = 203.0
    peak_nits: int = 1000
    black_compression_nits: float = 0.0

    def __post_init__(self):
        levels = np.asarray(self.input_nits, dtype=np.float64)
        if (levels.shape != (4,) or not np.isfinite(levels).all()
                or np.any(levels <= 0.0) or np.any(np.diff(levels) <= 0.0)):
            raise ValueError("Tone input levels must be four increasing positive values")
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
    half_saturation: float = 0.25

    def __post_init__(self):
        targets = np.asarray(self.targets, dtype=np.float64)
        if targets.shape != (4, 2) or not np.isfinite(targets).all():
            raise ValueError("Adaptance targets must be four finite a/b pairs")
        if np.any(np.abs(targets) > 100.0):
            raise ValueError("Adaptance targets must be between -100 and 100")
        if not math.isfinite(self.half_saturation) or not 0.05 <= self.half_saturation <= 1.0:
            raise ValueError("Adaptance half saturation must be between 0.05 and 1")
        object.__setattr__(self, "targets", tuple(tuple(float(v) for v in row) for row in targets))


@dataclass(frozen=True)
class AppearanceSettings:
    chroma_gain: float = 1.0
    chroma_contrast: float = 1.0
    saturation_pivot: float = 0.5
    shadow_chroma: float = 0.0
    highlight_chroma: float = 0.0
    tone_crossover: float = 0.45
    tone_crossover_width: float = 1.0

    def __post_init__(self):
        ranges = (
            ("chroma_gain", 0.1, 4.0),
            ("chroma_contrast", 0.1, 4.0),
            ("saturation_pivot", 0.01, 0.99),
            ("shadow_chroma", -4.0, 4.0),
            ("highlight_chroma", -4.0, 4.0),
            ("tone_crossover", 0.1, 1.4),
            ("tone_crossover_width", 0.25, 2.0),
        )
        for name, low, high in ranges:
            value = float(getattr(self, name))
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
            object.__setattr__(self, name, value)


class ToneStage(_UnifiedTone):
    """The latest DCTL Tone stage, including Black Compression up to 10 nits."""

    def __init__(self, settings=ToneStageSettings()):
        if not isinstance(settings, ToneStageSettings):
            raise TypeError("settings must be ToneStageSettings")
        self.dctl_settings = settings
        super().__init__(settings)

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


def _displace_chroma(ab, targets, reach, inverse=False):
    """Float64 form of the DCTL constant-speed displacement solver."""
    length = np.linalg.norm(targets, axis=-1)
    direction = np.divide(targets, length[..., None], out=np.zeros_like(targets),
                          where=length[..., None] > 0.0)
    exact = np.all(ab == targets, axis=-1) if inverse else np.all(ab == 0.0, axis=-1)
    normalizer = np.maximum.reduce((np.max(np.abs(ab), axis=-1), length, reach))
    normalizer = np.where(normalizer == 0.0, 1.0, normalizer)
    normalized = ab / normalizer[..., None]
    along = np.sum(normalized * direction, axis=-1)
    across = normalized[..., 1] * direction[..., 0] - normalized[..., 0] * direction[..., 1]
    sign = -1.0 if inverse else 1.0
    step = sign * length / normalizer
    reach_fourth = (reach / normalizer) ** 4
    center_travel = reach_fourth + 0.2 * step ** 4
    low = np.zeros_like(length)
    high = np.full_like(length, 2.0)
    for _ in range(64):
        multiplier = 0.5 * (low + high)
        half_step = 0.5 * step * multiplier
        half_squared = half_step * half_step
        middle = along + half_step
        middle_squared = middle * middle
        joint = middle_squared + across * across
        mean = (reach_fourth + joint * joint
                + 2.0 * half_squared * (middle_squared + across * across / 3.0)
                + 0.2 * half_squared * half_squared)
        below = multiplier * mean < center_travel
        low = np.where(below, multiplier, low)
        high = np.where(below, high, multiplier)
    shift = sign * length * (0.5 * (low + high))
    result = ab + shift[..., None] * direction
    result = np.where(exact[..., None], 0.0 if inverse else targets, result)
    result = np.where((length == 0.0)[..., None], ab, result)
    return result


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
        reach = self.settings.half_saturation * height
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
        length = norm(target)
        a, b = q[1], q[2]
        if not length:
            return q, ja, energy
        if inverse and a == target[0] and b == target[1]:
            return [signed_hk(ja, S()), S(), S()], ja, energy
        if not inverse and a == 0 and b == 0:
            return [signed_hk(ja, length), *target], ja, energy

        reach = S(self.settings.half_saturation) * abs(ja)
        normalizer = max(abs(a), abs(b), length, reach)
        if not normalizer:
            return q, ja, energy
        direction = [value / length for value in target]
        normalized_a, normalized_b = a / normalizer, b / normalizer
        along = normalized_a * direction[0] + normalized_b * direction[1]
        across = normalized_b * direction[0] - normalized_a * direction[1]
        sign = -1 if inverse else 1
        step = sign * length / normalizer
        reach_fourth = (reach / normalizer) ** 4
        center_travel = reach_fourth + S(.2) * step ** 4
        low, high = S(), S(2.)
        for _ in range(60):
            multiplier = low + (high - low) / 2
            half_step = step * multiplier / 2
            half_squared = half_step * half_step
            middle = along + half_step
            middle_squared = middle * middle
            joint = middle_squared + across * across
            mean = (reach_fourth + joint * joint
                    + 2 * half_squared * (middle_squared + across * across / 3)
                    + S(.2) * half_squared * half_squared)
            integral = multiplier * mean
            if integral == center_travel or multiplier == low or multiplier == high:
                break
            if integral < center_travel:
                low = multiplier
            else:
                high = multiplier
        shift = sign * length * (low + high) / 2
        out_a, out_b = a + shift * direction[0], b + shift * direction[1]
        return [signed_hk(ja, norm((out_a, out_b))), out_a, out_b], ja, energy


_SATURATION_AXIS_SCALE = 34.09902169100728 / 75.0


def _picker_saturation(position):
    return (_SATURATION_AXIS_SCALE * position
            / math.sqrt((1.0 - position) * (1.0 + position)))


def _contrast_gain(chroma, pivot, contrast):
    largest = np.maximum(chroma, pivot)
    ratio = np.divide(np.minimum(chroma, pivot), largest,
                      out=np.zeros_like(chroma), where=largest > 0.0)
    blend = contrast * (1.0 - ratio) + ratio
    return np.where(chroma < pivot, 1.0 / blend, blend)


def _appearance_radius_array(chroma, height, settings, inverse=False):
    pivot = height * _picker_saturation(settings.saturation_pivot)
    crossover = 100.0 * settings.tone_crossover
    offset = (height / crossover - 1.0) / settings.tone_crossover_width
    weight = np.clip(np.abs(offset), 0.0, 1.0)
    weight = weight * weight * (3.0 - 2.0 * weight)
    amount = np.where(offset < 0.0, settings.shadow_chroma, settings.highlight_chroma) * weight
    if inverse:
        knee = (35.0 / (75.0 * 9.0)) * height
        tonal = radial_gain(chroma, knee, 1.0, np.exp2(amount), invert=True)
        after_tone = chroma * tonal
        after_gain = after_tone / settings.chroma_gain
        return after_gain * _contrast_gain(after_gain, pivot, 1.0 / settings.chroma_contrast)

    total_gain = _contrast_gain(chroma, pivot, settings.chroma_contrast) * settings.chroma_gain
    knee = (35.0 / (75.0 * 9.0)) * height
    after_gain = chroma * total_gain
    weight = np.divide(after_gain, after_gain + knee, out=np.ones_like(chroma),
                       where=knee > 0.0)
    return after_gain * (1.0 + (np.exp2(amount) - 1.0) * weight)


class AppearanceStage:
    """DCTL Chroma Gain, Chroma Contrast and tonal Chroma controls."""

    def __init__(self, settings=AppearanceSettings()):
        if not isinstance(settings, AppearanceSettings):
            raise TypeError("settings must be AppearanceSettings")
        self.settings = settings
        self.active = any((settings.chroma_gain != 1.0,
                           settings.chroma_contrast != 1.0,
                           settings.shadow_chroma != 0.0,
                           settings.highlight_chroma != 0.0))

    def apply_state(self, state):
        if not self.active:
            return state
        height = np.abs(state.ja)
        ab = state.q[..., 1:]
        chroma = np.hypot(ab[..., 0], ab[..., 1])
        mapped = _appearance_radius_array(chroma, height, self.settings)
        scale = np.divide(mapped, chroma, out=np.ones_like(mapped), where=chroma > 0.0)
        output_ab = ab * scale[..., None]
        output_chroma = np.hypot(output_ab[..., 0], output_ab[..., 1])
        q = np.concatenate((signed_hk(state.ja, output_chroma)[..., None], output_ab), axis=-1)
        return State(q, state.energy)

    def inverse_state(self, state):
        if not self.active:
            return state
        height = np.abs(state.ja)
        ab = state.q[..., 1:]
        chroma = np.hypot(ab[..., 0], ab[..., 1])
        mapped = _appearance_radius_array(chroma, height, self.settings, inverse=True)
        scale = np.divide(mapped, chroma, out=np.ones_like(mapped), where=chroma > 0.0)
        source_ab = ab * scale[..., None]
        source_chroma = np.hypot(source_ab[..., 0], source_ab[..., 1])
        q = np.concatenate((signed_hk(state.ja, source_chroma)[..., None], source_ab), axis=-1)
        return State(q, state.energy)

    def scaled_apply(self, q, ja):
        if not self.active:
            return q, ja
        chroma = norm(q[1:])
        mapped = _scaled_appearance_radius(chroma, abs(S(ja)), self.settings)
        scale = mapped / chroma if chroma else S(1.0)
        ab = [value * scale for value in q[1:]]
        return [signed_hk(ja, norm(ab)), *ab], ja

    def scaled_inverse(self, q, ja):
        if not self.active:
            return q, ja
        chroma = norm(q[1:])
        mapped = _scaled_appearance_radius(chroma, abs(S(ja)), self.settings, inverse=True)
        scale = mapped / chroma if chroma else S(1.0)
        ab = [value * scale for value in q[1:]]
        return [signed_hk(ja, norm(ab)), *ab], ja


def _scaled_appearance_radius(chroma, height, settings, inverse=False):
    chroma, height = S(chroma), S(height)
    pivot = height * _picker_saturation(settings.saturation_pivot)
    crossover = S(100.0 * settings.tone_crossover)
    offset = (height / crossover - 1) / settings.tone_crossover_width
    weight = min(S(1.), abs(offset))
    weight = weight * weight * (3 - 2 * weight)
    amount = S(settings.shadow_chroma if offset < 0 else settings.highlight_chroma) * weight
    gain = amount.exp2()
    knee = (35.0 / (75.0 * 9.0)) * height

    if inverse:
        gain = _scaled_radial_gain(chroma, knee, 1., gain, True) if amount else S(1.)
        after_tone = chroma * gain
        after_gain = after_tone / settings.chroma_gain
        contrast_gain = 1.0 / settings.chroma_contrast
        mapped = after_gain * _contrast_multiplier(after_gain, pivot, contrast_gain)
        return mapped

    contrast = S(settings.chroma_contrast)
    total_gain = settings.chroma_gain * _contrast_multiplier(chroma, pivot, contrast)
    after_gain = chroma * total_gain
    if knee:
        total_gain *= 1.0 + (gain - 1.0) * after_gain / (after_gain + knee)
    else:
        total_gain *= gain
    return chroma * total_gain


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

