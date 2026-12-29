"""Fixed B26 Precision with an optional second Tone anchor above White."""
from dataclasses import asdict, dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_knots, b02_color, b02_model, b02_tone, b13_model, b26_model, b26_opendrt
from . import b26_view, control_landmarks, control_model, control_toning, f9_model, linear, metric, tone
from .b26_model import decode
from .b26_view import VIEW


# Precision leaves the Taper slot unused. Keep the original open and Output
# controls at their existing indices, including for single-anchor fits.
PEAK = b02_model._BASE
_MIN, _MAX = b13_model.LOW[2], b13_model.HIGH[2]
_GAP = control_landmarks.GAP
_HIGH_MAX = control_toning.nits(control_landmarks.neutral(_MAX) - _GAP)
_PEAK_MIN = control_toning.nits(control_landmarks.neutral(_MIN) + _GAP)


@dataclass(frozen=True)
class Design(b26_model.Design):
    peak_nits: float = 1000.

    def __post_init__(self):
        super().__post_init__()
        if (self.law != "precision" or self.peak_nits != 1000.
                or not _MIN <= control_toning.nits(self.locations[7]) < self.peak_nits
                or self.locations[7] + _GAP > control_landmarks.neutral(self.peak_nits)):
            raise ValueError("Expected distinct B26 Precision Highlights and Peak destinations")

    @property
    def key(self):
        return super().key + "-dual"

    def fields(self):
        return dict(super().fields(), peak_nits=self.peak_nits)

    def mask(self, mode):
        active = super().mask(mode)
        active[PEAK] = True
        return active

    def names(self):
        names = list(super().names())
        names[PEAK] = "input_peak_ev"
        return tuple(names)

    @cached_property
    def reset(self):
        theta = super().reset.copy()
        theta[PEAK] = self.peak_nits
        return theta

    def input_bounds(self):
        low, high = super().input_bounds()
        high[2] = _HIGH_MAX
        return low, high

    @property
    def peak_ev_limits(self):
        return np.log2(np.array([_PEAK_MIN, _MAX]) / self.peak_nits)

    def input_units(self, ev):
        """Encode physical EV edits, reserving room for both ordered pairs."""
        ev = np.asarray(ev)
        units = super().input_units(ev[:3])
        if ev.shape == (3,):
            return units
        if ev.shape != (4,):
            raise ValueError("Expected three or four source EV offsets")
        high = np.clip(self.reset[11] * np.exp2(ev[2]), _MIN, _HIGH_MAX)
        floor = control_toning.nits(control_landmarks.neutral(high) + _GAP)
        span = np.log2(_MAX / floor)
        peak = (ev[3] + np.log2(self.peak_nits / floor)) / span if span > 1.e-12 else .5
        return np.r_[units, np.clip(peak, 0., 1.)]

    @cached_property
    def origin(self):
        z = super().origin.copy()
        z[PEAK] = self.input_units(np.zeros(4))[-1]
        return z

    def decode_controls(self, theta, z, active):
        theta = super().decode_controls(theta, z, active)
        high = _MIN * jnp.exp(z[11] * np.log(_HIGH_MAX / _MIN))
        floor = jnp.minimum(_MAX, tone._nits_from_j(tone._neutral_j(high) + _GAP / 100.))
        peak = floor * jnp.exp(z[PEAK] * jnp.log(_MAX / floor))
        return theta.at[11].set(high).at[PEAK].set(peak)

    def travel(self, theta):
        room = super().travel(theta)
        high = control_toning.nits(control_landmarks.neutral(theta[PEAK]) - _GAP)
        room[2, 1] = max(0., np.log(high / theta[11]) / np.log(_HIGH_MAX / _MIN))
        return room


def dual_design(base):
    return Design(**asdict(base))


def peak_travel(d, theta):
    """Fraction of the full Peak EV range left on each side with Highlights fixed."""
    floor = control_toning.nits(control_landmarks.neutral(theta[11]) + _GAP)
    span = np.diff(d.peak_ev_limits)[0]
    return np.maximum(0., np.log2([theta[PEAK] / floor, _MAX / theta[PEAK]]) / span)


def controls(d, theta, mode):
    result = b26_model.controls(d, theta, mode)
    if isinstance(d, Design):
        result["grade"]["input_peak_ev"] = float(np.log2(theta[PEAK] / d.peak_nits))
    return result


def prepare(theta, target, d):
    """Keep T17 through White and make the former terminal slope a PCHIP tangent."""
    curve = b26_model.prepare(theta, target, d)
    if not isinstance(d, Design):
        return curve
    x, y, rates, slopes = curve
    peak = 100. * tone._neutral_j(theta[PEAK])
    dest = control_landmarks.neutral(d.peak_nits)
    a, b = x[-1] - x[-2], peak - x[-1]
    rate = (dest - y[-1]) / b
    tangent = 3. * (a + b) / ((a + 2. * b) / rates[-1] + (2. * a + b) / rate)
    return jnp.r_[x, peak], jnp.r_[y, dest], jnp.r_[rates, rate], jnp.r_[slopes[:-1], tangent, rate]


def grade(theta, scene, *, design, display=False, inverse=False):
    if not isinstance(design, Design):
        return b26_model.grade(theta, scene, design=design, display=display, inverse=inverse)
    knots = alt_order_knots.knots(design.locations)
    curve = prepare(theta, knots[0], design)
    regional = b02_color.prepare(theta, curve, design.family, design.color, levels=design.saturation)
    regional = regional._replace(target=regional.target.at[-1].set(design.regional_peak))

    def stage(token, theta, points, knots, design, *, inverse):
        if token == "T":
            return b02_tone.apply(theta, points, curve, design.family, inverse=inverse)
        if token == "S":
            return b26_model.saturation(theta, points, knots, design, inverse=inverse)
        return b02_model.advance(token, theta, points, knots, design, prepared=(curve, regional), inverse=inverse)

    return f9_model.grade(theta, scene, design=design, display=display, inverse=inverse, knots=knots, stage=stage)


def output(theta, scene, *, design):
    return grade(theta, scene, design=design, display=True)


def predict(theta, scene, *, mode, design):
    if not isinstance(design, Design):
        return b26_view.predict(theta, scene, mode=mode, design=design)
    if mode == "xyz":
        return control_model.score_rgb(grade(theta, scene, design=design), mode)
    if mode != "aces":
        raise ValueError("Unknown chart mode")
    display = b26_opendrt.display_linear(output(theta, scene, design=design))
    return display @ linear.REC709_TO_XYZ_D65.T, metric.ucs(display)


render = jax.jit(predict, static_argnames=("mode", "design"))
render_ap1 = jax.jit(output, static_argnames=("design",))


@dataclass(frozen=True)
class Backend:
    PARENT: b26_model.Design
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)
