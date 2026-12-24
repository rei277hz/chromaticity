"""NumPy replay of integrated logistic Tone before the exact spline study."""
from dataclasses import dataclass

import numpy as np

from color_tools.color_core.scaled import Scalar as S, smooth_floor, smooth_cap
from ..appearance import Appearance, response_constants
from ..responses import GAMMA, HK, signed_hk


LOW_Y = 0.015507796089266005


@dataclass(frozen=True)
class ToneSettings:
    input_nits: tuple = (0., LOW_Y*203, .18*203, 203., 1000.)
    fit: float = 0.
    reference_nits: float = 203.
    peak_nits: float = 1000.


def kernel(t, left, right, width):
    """Integral from 0 to t of sigmoid((v-l)/w)-sigmoid((v-r)/w).

For t>=0, K/w=log(1+(B-A)(U-1)/((A+1)(B+U))), where
A=exp(l/w), B=exp(r/w), U=exp(t/w). Evaluate the positive quotient in logs.
This remains accurate for narrow intervals and tiny t without quadrature.
"""
    if not (0 <= left < right and width > 0):
        raise ValueError('Kernel requires 0 <= left < right and width > 0')
    t = np.asarray(t, dtype=np.float64)
    gap = np.log(-np.expm1(-(right-left)/width))
    base = np.log1p(np.exp(-left/width))
    with np.errstate(divide='ignore', invalid='ignore'):
        positive = ((t-left)/width-base-np.logaddexp(0, (t-right)/width)
                    +gap+np.log(-np.expm1(-np.maximum(t, 0)/width)))
        negative = (-left/width-base-np.logaddexp(0, (t-right)/width)
                    +gap+np.log(-np.expm1(np.minimum(t, 0)/width)))
        out = np.where(t >= 0, width*np.logaddexp(0, positive),
                       width*np.log1p(-np.exp(negative)))
    return np.where(t == 0, 0., out)


def normalized_kernel(t, left, right, width):
    """K(t)/K(1) without overflowing or underflowing the width/normalizer.

    When the width is below the input spacing, retain its endpoint log(2)
    terms; exponentially small tails round to zero. At the opposite limit,
    the quotient is t up to O((max(1,|t|)/w)^2), below float64 rounding.
    """
    t = np.asarray(t, dtype=np.float64)
    width = S(width)
    if width > S(max(1., float(np.max(np.abs(t), initial=0))))*2.**27:
        return t.copy()
    if width < S(2.**-500):
        w = float(width)
        result = np.maximum(0., np.minimum(t, right)-left)
        result = np.where(t == left, w*np.log(2), result)
        result = np.where(t == right, right-left-w*np.log(2), result)
        base = right-left-(w*np.log(2) if left == 0 else 0.)
        return result/base
    w = float(width)
    return kernel(t, left, right, w)/kernel(1., left, right, w)


def fit_width(fit):
    return .05*(-S(fit)).exp2()


class Tone:
    def __init__(self, settings):
        self.settings = settings
        self.reference = float(smooth_cap(smooth_floor(settings.reference_nits, 48.), 1000.))
        self.peak = float(smooth_cap(smooth_floor(settings.peak_nits, 2*self.reference), 10000.))
        self.target = self.nits_to_j([0., LOW_Y*self.reference, .18*self.reference, self.reference, self.peak])
        self.target[0], self.target[3] = 0., 1.
        self.source = self.nits_to_j(settings.input_nits)
        for i in range(1, 5):
            self.source[i] = max(self.source[i], self.source[i-1]+.001)
        self.width = fit_width(settings.fit)
        self.active = not np.array_equal(self.source, self.target)
        self.high = 100*self.target[-1]

    def nits_to_j(self, nits):
        fl, _ = response_constants(self.reference)
        white_p = S(fl)**.42
        white_response = white_p/(27.13+white_p)
        result = []
        for value in np.asarray(nits, dtype=np.float64).flat:
            p = (fl*max(S(), S(value))/self.reference)**.42
            result.append(float(((p/(27.13+p))/white_response)**GAMMA))
        return np.asarray(result).reshape(np.shape(nits))

    def apply(self, appearance):
        if not self.active:
            return appearance
        q, j = appearance.q, appearance.ja
        c = np.hypot(q[..., 1], q[..., 2])
        h = self.remap(np.hypot(j, np.sqrt(HK*c)))
        denominator = np.hypot(HK*c, 2*j*h)+HK*c
        gain = np.divide(2*h*h, denominator, out=np.zeros_like(h), where=denominator > 0)
        ja, ab = gain*j, q[..., 1:]*gain[..., None]
        out = np.concatenate((signed_hk(ja, np.hypot(ab[..., 0], ab[..., 1]))[..., None], ab), axis=-1)
        return Appearance(out, ja)


class _UnifiedTone(Tone):
    def __init__(self, settings, landmarks):
        super().__init__(ToneSettings(input_nits=(0., *landmarks),
                                      fit=settings.fit, peak_nits=settings.peak_nits))
        self.black = float(self.nits_to_j(settings.black_compression_nits))
        compressed = self._compress(self.source)
        self.span = float(compressed[-1])
        self.knots = compressed / self.span
        dx, dy = np.diff(self.knots), np.diff(self.target)
        self.slope = float(np.min(dy / dx))
        self.residual = np.maximum(0., dy - self.slope * dx)
        self.active = self.active or self.black != 0.
        self._intervals = tuple(zip(self.knots[:-1], self.knots[1:]))

    def _compress(self, value):
        denominator = value + 2 * self.black
        weight = np.divide(value, denominator, out=np.ones_like(value), where=denominator > 0.)
        return value * (.5 + .5 * weight)

    def _curve(self, t):
        # Beyond 32 each softplus transition has reached its limit to f64 accuracy.
        transitions = np.stack([normalized_kernel(np.minimum(t, 32.), l, r, self.width)
                                for l, r in self._intervals], axis=-1)
        return np.where(t == 1., self.high / 100, self.slope * t + transitions @ self.residual)

    def remap(self, height):
        height = np.asarray(height, dtype=np.float64)
        if not self.active:
            return height.copy()
        normalized = height / 100
        compressed = self._compress(normalized)
        return 100 * self._curve(compressed / self.span)
