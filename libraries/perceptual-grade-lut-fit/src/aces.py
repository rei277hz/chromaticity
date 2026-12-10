"""Differentiable ACES 2 SDR 100-nit Rec.709 view, through display-linear RGB.

The fixed functions and cusp interpolation follow the repository's OCIO 2.5
profile in modcam16-color-core/aces_output.rs. The outer range operations
belong to the full OCIO ACEScg-to-display processor. Working in display light
avoids differentiating a gamma encode/decode pair at black.
"""
from functools import lru_cache
from importlib.resources import files
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from color_tools.color_core.aces2 import (
    AAB_FROM_RGB_A,
    AAB_TO_RGB_A,
    ACESCG_TO_AP0,
    AP0_TO_LMS,
)


@lru_cache(maxsize=1)
def _profile():
    packed = files(__package__).joinpath("sdr_profile.bin").read_bytes()
    data = np.frombuffer(packed, dtype="<f4").astype(np.float64)
    if data.size != 56 + 5 * 363:
        raise ValueError("Incorrect ACES SDR profile size")
    return SimpleNamespace(
        lms_to_rec709=data[27:36].reshape(3, 3),
        j_max=data[36], display_peak=data[37], input_peak=data[38],
        focus_j=data[39], slope_gain=data[40], gamma_bottom=data[41],
        y_scale=data[43], y_ref=data[44],
        cosines=data[45:48], sines=data[48:51], chroma_offset=data[51],
        first_gain=data[52], second_gain=data[53], second_k2=data[54],
        reach=data[56:419], cusp=data[419:1508].reshape(363, 3), hues=data[1508:],
    )


def _clip(value, lower, upper):
    # At exact range endpoints use the derivative of the clipped plateau.
    return jnp.where(value <= lower, lower, jnp.where(value >= upper, upper, value))


def _reach(hue, profile):
    integer = jnp.floor(hue)
    lower = integer.astype(jnp.int32) + 1
    reach = jnp.asarray(profile.reach)
    return reach[lower] + (hue - integer) * (reach[lower + 1] - reach[lower])


def _cusp(hue, profile):
    # OCIO's nonuniform hue table has wrap sentinels. Its interval search
    # starts from the nominal integer hue and needs at most two comparisons.
    index = jnp.floor(hue).astype(jnp.int32) + 1
    lower, upper = index - 1, jnp.minimum(index + 2, 361)
    hues = jnp.asarray(profile.hues)
    for _ in range(2):
        active = lower + 1 < upper
        above = hue > hues[index]
        lower = jnp.where(active & above, index, lower)
        upper = jnp.where(active & ~above, index, upper)
        index = (lower + upper) // 2
    lower = upper - 1
    weight = jnp.clip((hue - hues[lower]) / (hues[upper] - hues[lower]), 0, 1)
    table = jnp.asarray(profile.cusp)
    cusp = table[lower] + weight[..., None] * (table[upper] - table[lower])
    return jnp.moveaxis(cusp, -1, 0)


def _tone(j, profile):
    a = 0.0323680267 * (j * 0.00999999978) ** 0.879464149
    y = (27.1299992 * a / (1 - a)) ** (1 / 0.42)
    f = profile.y_ref * (y / (y + profile.y_scale)) ** 1.14999998
    y_toned = f * f / (f + 0.0399999991)
    response = (0.79370057210326195 * y_toned) ** 0.42
    return 100 * (response / (27.1299992 + response) * 30.8946857) ** 1.13705599


def _toe(x, limit, k1, k2):
    k2 = jnp.maximum(k2, 0.001)
    k1 = jnp.sqrt(k1 * k1 + k2 * k2)
    k3 = (limit + k1) / (limit + k2)
    scaled = k3 * x
    value = scaled - k1
    toe = 0.5 * (value + jnp.sqrt(value * value + 4 * k2 * scaled))
    return jnp.where(x > limit, x, toe)


def _chroma(j, magnitude, cos_h, sin_h, toned_j, reach, profile):
    c1, c2, c3 = profile.cosines
    s1, s2, s3 = profile.sines
    norm = (profile.chroma_offset + c1 * cos_h + c2 * (2 * cos_h**2 - 1)
            + c3 * cos_h * (4 * cos_h**2 - 3) + s1 * sin_h
            + s2 * 2 * cos_h * sin_h + s3 * sin_h * (3 - 4 * sin_h**2))
    relative_j = toned_j / profile.j_max
    shoulder = jnp.maximum(1 - relative_j, 0)
    limit = relative_j ** 0.879464149 * reach / norm
    m = magnitude * (toned_j / j) ** 0.879464149 / norm
    m = limit - _toe(limit - m, limit - 0.001, shoulder * profile.second_gain,
                     jnp.sqrt(relative_j**2 + profile.second_k2))
    return _toe(m, limit, relative_j * profile.first_gain, shoulder) * norm


def _j_intersection(j, m, focus, gain, peak):
    scaled = m / gain
    a = scaled / focus
    below = j < focus
    b = jnp.where(below, 1 - scaled, -(1 + scaled + peak * a))
    c = jnp.where(below, -j, peak * scaled + j)
    discriminant = jnp.sqrt(b * b - 4 * a * c)
    return -2 * c / jnp.where(below, b + discriminant, b - discriminant)


def _gamut(toned_j, m, hue, reach_m, profile):
    # Only interior chromatic colors enter the gamut equations. Evaluate
    # dormant lanes at a regular interior point so their adjoints stay finite.
    peak = profile.j_max
    interior = (m > 0) & (toned_j > 0) & (toned_j < peak)
    j = jnp.where(interior, toned_j, peak / 2)
    m = jnp.where(interior, m, 1)
    cusp_j, cusp_m, gamma_top = _cusp(hue, profile)
    weight = jnp.minimum(1.3 - cusp_j / peak, 1)
    focus = cusp_j * (1 - weight) + profile.focus_j * weight
    threshold_j = cusp_j * 0.7 + peak * 0.3
    log_gain = jnp.log10((peak - threshold_j) / jnp.maximum(0.0001, peak - j))
    gain = profile.slope_gain * jnp.where(j > threshold_j, 1 + log_gain**2, 1)
    source_j = _j_intersection(j, m, focus, gain, peak)
    base = jnp.where(source_j < focus, source_j, peak - source_j)
    slope = base * (source_j - focus) / (focus * gain)
    cusp_axis = _j_intersection(cusp_j, cusp_m, focus, gain, peak)
    lower = cusp_axis * (source_j / cusp_axis) ** profile.gamma_bottom / (cusp_j / cusp_m - slope)
    upper = (cusp_m * (peak - cusp_axis) * ((peak - source_j) / (peak - cusp_axis)) ** gamma_top
             / (slope * cusp_m + peak - cusp_j))
    smoothing = 0.12 * cusp_m
    blend = jnp.maximum(smoothing - jnp.abs(lower - upper), 0) / smoothing
    boundary = jnp.minimum(lower, upper) - blend**3 * smoothing / 6
    reach = peak * (source_j / peak) ** 0.879464149 / (peak / reach_m - slope)
    proportion = jnp.maximum(boundary / reach, 0.75)
    threshold = proportion * boundary
    compress = (boundary > 0) & (proportion < 1) & (m > threshold)

    # OCIO's scale*nd/(1+nd), expressed without its two removable divisions
    # by the offsets at the onset of compression.
    reach_offset = reach - threshold
    gamut_offset = boundary - threshold
    delta = m - threshold
    product = reach_offset * gamut_offset
    denominator = jnp.where(compress, product + delta * (reach_offset - gamut_offset), 1)
    mapped = jnp.where(compress, threshold + delta * product / denominator, m)
    valid = interior & (boundary > 0)
    return jnp.where(valid, source_j + mapped * slope, toned_j), jnp.where(valid, mapped, 0)


def display_linear(acescg):
    """Return display-linear Rec.709 from scene-linear ACEScg (..., 3)."""
    p = _profile()
    ap1 = _clip(jnp.asarray(acescg), 0, p.input_peak)
    black = jnp.all(ap1 == 0, axis=-1)
    # Black has exactly zero output. A regular dormant input avoids the
    # singular hue and fractional powers at black when reverse-differentiating.
    ap1 = jnp.where(black[..., None], 0.18, ap1)
    lms = ap1 @ (AP0_TO_LMS @ ACESCG_TO_AP0).T
    power = jnp.abs(lms) ** 0.42
    aab = (jnp.sign(lms) * power / (27.1299992 + power)) @ AAB_FROM_RGB_A.T
    lightness, a, b = jnp.moveaxis(aab, -1, 0)
    j = 100 * lightness ** 1.13705599
    chromatic = (a != 0) | (b != 0)
    # At zero chroma retain the neutral lightness derivative and set the
    # undefined hue derivative to zero.
    magnitude = jnp.sqrt(jnp.where(chromatic, a * a + b * b, 1))
    cos_h, sin_h = jnp.where(chromatic, a / magnitude, 1), b / magnitude
    hue = jnp.mod(jnp.degrees(jnp.arctan2(sin_h, cos_h)), 360)
    reach = _reach(hue, p)
    toned_j = _tone(j, p)
    chroma = _chroma(j, jnp.where(chromatic, magnitude, 0), cos_h, sin_h, toned_j, reach, p)
    j_out, m_out = _gamut(toned_j, jnp.where(chromatic, chroma, 0), hue, reach, p)
    opponent = jnp.stack(((j_out * 0.00999999978) ** 0.879464149,
                          m_out * cos_h, m_out * sin_h), axis=-1)
    response = opponent @ AAB_TO_RGB_A.T
    limited = jnp.minimum(jnp.abs(response), 0.99000001)
    display_lms = jnp.sign(response) * (27.1299992 * limited / (1 - limited)) ** 2.38095236
    rgb = _clip(display_lms @ p.lms_to_rec709.T, 0, p.display_peak)
    return jnp.where(black[..., None], 0, rgb)
