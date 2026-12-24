"""Colour's Hellwig2022 conversion, with our H,a,b coordinates and decoder domain.

XYZ and white XYZ use Y=1 normalization. Colour's XYZ domain is explicitly 100.
Signed energy is J_A*abs(J_A); it is carried rather than reconstructed at decode.
"""
from dataclasses import dataclass
import colour
import numpy as np
from colour.appearance.hellwig2022 import viewing_conditions_dependent_parameters
from ..color_core.scaled import signed_power
from .responses import (OPPONENT, INVERSE, GAMMA, eccentricity, State, signed_hk)

CAT16 = np.array([[.401288, .650173, -.051461], [-.250268, 1.204414, .045854],
                  [-.002079, .048952, .953127]], dtype=np.float64)


@dataclass(frozen=True)
class Appearance:
    q: np.ndarray
    ja: np.ndarray


def viewing(white, reference):
    return dict(XYZ_w=100*np.asarray(white, dtype=np.float64), L_A=.1*reference,
                Y_b=10., surround=colour.VIEWING_CONDITIONS_HELLWIG2022['Dark'],
                discount_illuminant=True)


def response_constants(reference):
    if not np.isfinite(reference) or not 48 <= reference <= 1000:
        raise ValueError('Effective viewing reference must be between 48 and 1000 nits')
    fl, _ = viewing_conditions_dependent_parameters(10., 100., .1*reference)
    p = fl**.42
    return fl, 3.05*400*p/(27.13+p)


def encode(xyz, white, reference=203.):
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.shape[-1:] != (3,):
        raise ValueError('XYZ must have a final dimension of three')
    appearance = encode_cones(xyz @ CAT16.T/(CAT16 @ white), reference)
    neutral = np.all(xyz == xyz[..., 1, None]*np.asarray(white), axis=-1)
    q = appearance.q.copy()
    q[..., 0] = np.where(neutral, appearance.ja, q[..., 0])
    q[..., 1:] = np.where(neutral[..., None], 0., q[..., 1:])
    return Appearance(q, appearance.ja)


def state_from_response(response, aw):
    """Signed physical or opened cone responses to H-K coordinates and energy."""
    r, g, b = np.moveaxis(np.asarray(response, dtype=np.float64), -1, 0)
    ac = 2. * r + g + .05 * b
    a = (r - g) + (b - g) / 11.
    b = ((r - b) + (g - b)) / 9.
    factor = 1204. * eccentricity(np.arctan2(b, a)) / aw
    a, b = a * factor, b * factor
    ja = 100. * signed_power(ac / aw, GAMMA)
    return State(np.stack((signed_hk(ja, np.hypot(a, b)), a, b), axis=-1), ja * abs(ja))


def response_from_state(state, aw):
    return response_from_ja_ab(state.ja, state.q[..., 1:], aw)


def response_from_ja_ab(ja, ab, aw):
    a, b = ab[..., 0], ab[..., 1]
    neutral = (aw / 3.05) * signed_power(ja / 100., 1. / GAMMA)
    gain = aw / (1204. * eccentricity(np.arctan2(b, a)))
    axes = np.stack((gain * a, gain * b), axis=-1)
    return neutral[..., None] + axes @ INVERSE[:, 1:].T


def cone_wire(cones, fl):
    power = (fl * abs(cones)) ** .42
    magnitude = np.where(power <= 27.13, 400. * power / (27.13 + power),
                         400. - 10852. / (27.13 + power))
    return np.copysign(magnitude, cones)


def expand_wire(wire, fl):
    magnitude = abs(wire)
    if not np.isfinite(wire).all() or np.any(magnitude >= 400.):
        raise ValueError('Export exceeds the open physical cone-response interval')
    return np.copysign((27.13 * magnitude / (400. - magnitude)) ** (1. / .42) / fl, wire)


def open_wire(wire):
    magnitude = abs(wire)
    if np.any(magnitude >= 400.):
        raise ValueError('Grade input exceeds the open physical cone-response interval')
    return np.where(magnitude <= 200., wire, np.copysign(40000. / (400. - magnitude), wire))


def close_chart(response):
    magnitude = abs(response)
    tail = 400. - 40000. / np.maximum(magnitude, 200.)
    return np.where(magnitude <= 200., response, np.copysign(tail, response))


def encode_cones(cones, reference=203., constants=None):
    """Offset-free algebraic form of Colour's adapted-cone appearance components.

    Signed coordinates avoid an XYZ round trip and retain achromatic sign.
    The external XYZ_to_Hellwig2022 equations are unchanged; removing the .1
    offset keeps subnormal responses distinct from camera black.
    """
    cones = np.asarray(cones, dtype=np.float64)
    if cones.shape[-1:] != (3,) or not np.isfinite(cones).all():
        raise ValueError('Cones must be finite triples')
    fl, aw = response_constants(reference) if constants is None else constants
    p = fl**.42*np.abs(cones)**.42
    responses = np.sign(cones)*400*p/(27.13+p)
    margins = 400*27.13/(27.13+p)
    ac = responses @ np.array([2., 1., .05])
    ab = responses @ OPPONENT.T
    same_sign = np.all(cones >= 0, axis=-1) | np.all(cones <= 0, axis=-1)
    near_pole = same_sign & (np.max(np.abs(responses), axis=-1, initial=0) > 200)
    sign = np.where(ac >= 0, 1., -1.)
    ab = np.where(near_pole[..., None], -sign[..., None]*(margins @ OPPONENT.T), ab)
    angle = np.arctan2(ab[..., 1], ab[..., 0])
    ab *= (1204*eccentricity(angle)/aw)[..., None]
    neutral = np.all(cones == cones[..., :1], axis=-1)
    ab = np.where(neutral[..., None], 0., ab)
    ja = 100*signed_power(ac/aw, GAMMA)
    c = np.hypot(ab[..., 0], ab[..., 1])
    return Appearance(np.concatenate((signed_hk(ja, c)[..., None], ab), axis=-1), ja)


def cones_to_ap1():
    """Bradford-adapt D65 cone responses to the fitter's native ACEScg."""
    white = colour.xy_to_XYZ(np.array([.3127, .329]))
    aces = colour.RGB_COLOURSPACES["ACEScg"]
    ap1_to_xyz = colour.normalised_primary_matrix(aces.primaries, aces.whitepoint)
    adaptation = colour.adaptation.matrix_chromatic_adaptation_VonKries(
        white, colour.xy_to_XYZ(aces.whitepoint), transform="Bradford")
    cones_to_xyz = np.linalg.inv(CAT16) @ np.diag(CAT16 @ white)
    return np.linalg.inv(ap1_to_xyz) @ adaptation @ cones_to_xyz
