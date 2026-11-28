"""Independent float64 forward maps for the two Resolve Stage 3 nodes."""
import numpy as np

from color_tools.perceptual_grade_core.model.tonal_web import cardinal_values, radial_map, smoother
from color_tools.perceptual_grade_reference.grading import Color, ColorSettings

from . import cone_reference as cone, jc_surface


def integrate_stretch(value, knots, slopes, *, quadratic_scale=False):
    result = np.zeros_like(value)
    for i in range(4):
        width = knots[..., i + 1] - knots[..., i]
        length = np.clip(value - knots[..., i], 0., width)
        middle = length / (2. * width)
        if quadratic_scale:
            blend = middle
        else:
            # Two-point Gauss quadrature integrates the cubic slope exactly.
            offset = middle / np.sqrt(3.)
            blend = (jc_surface.smoothstep(middle - offset) + jc_surface.smoothstep(middle + offset)) / 2.
        result += length * ((1. - blend) * slopes[..., i] + blend * slopes[..., i + 1])
    return result + np.maximum(value - knots[..., -1], 0.) * slopes[..., -1]


def jc(wire, tone, settings, *, anchor_centers=False):
    point = cone.enter(wire)
    ja, ab = point.ja, point.q[:, 1:]
    chroma = np.linalg.norm(ab, axis=-1)
    anchors = 100. * tone.target[1:]
    amounts = np.array([settings.get(f"tone{row}CContrast", 0.) for row in "SMWH"])
    contrast = jc_surface.anchor(abs(ja), anchors, amounts)
    if anchor_centers:
        centers = np.array([settings.get(f"tone{row}CCenter", .5) for row in "SMWH"])
        log_pivots = np.log(centers / (1. - centers))
        log_pivot = jc_surface.anchor(abs(ja), anchors, log_pivots)
        c_center = 1. / (1. + np.exp(-log_pivot))
    else:
        c_center = settings.get("cSaturationCenter", .5)
    stops = jc_surface.c_response(chroma, ja, c_center, settings.get("cSaturationWidth", .5), contrast)
    ab = ab * np.exp2(settings.get("globalChromaGain", 0.) + stops)[:, None]

    chroma = np.linalg.norm(ab, axis=-1)
    slopes = [np.ones_like(ja)]
    for row, anchor in zip("SMWH", anchors):
        j_center = settings.get(f"tone{row}JCenter", .5) if anchor_centers else settings.get("jSaturationCenter", .5)
        response = jc_surface.j_response(chroma, np.full_like(ja, anchor),
                                         j_center, settings.get("jSaturationWidth", .5))
        slopes.append(np.exp2(settings.get(f"tone{row}JContrast", 0.) * response))
    ja = np.sign(ja) * integrate_stretch(abs(ja), np.r_[0., anchors], np.stack(slopes, axis=-1))
    return cone.pack(ja, ab[:, 0], ab[:, 1])


def adaptance(ab, targets, reach):
    length = np.linalg.norm(targets, axis=-1)
    direction = np.divide(targets, length[:, None], out=np.zeros_like(ab), where=length[:, None] > 0.)
    u = np.sum(ab * direction, axis=-1)
    v = ab[:, 1] * direction[:, 0] - ab[:, 0] * direction[:, 1]
    travel = reach ** 4 * length + length ** 5 / 5.
    # Three-point quadrature integrates the quartic inverse speed exactly.
    low, high = np.zeros_like(length), 2. * length
    for _ in range(56):
        step = (low + high) / 2.
        mid = u + step / 2.
        offset = np.sqrt(3. / 5.) * step / 2.
        left = ((mid - offset) ** 2 + v ** 2) ** 2
        right = ((mid + offset) ** 2 + v ** 2) ** 2
        center = (mid ** 2 + v ** 2) ** 2
        below = step * (reach ** 4 + (5. * (left + right) + 8. * center) / 18.) < travel
        low, high = np.where(below, step, low), np.where(below, high, step)
    return ab + ((low + high) / 2.)[:, None] * direction


def hue_field(angle, knots, values):
    if np.ndim(knots) > 1:
        local = np.remainder(angle - knots[:, 0], 2. * np.pi) + knots[:, 0]
        extended_knots = np.concatenate((knots, knots[:, :1] + 2. * np.pi), axis=-1)
        i = np.minimum(np.sum(local[:, None] >= extended_knots[:, 1:], axis=-1), 5)
        left = np.take_along_axis(extended_knots, i[:, None], axis=-1)[:, 0]
        right = np.take_along_axis(extended_knots, (i + 1)[:, None], axis=-1)[:, 0]
        extended_values = np.concatenate((values, values[:, :1]), axis=-1)
        a = np.take_along_axis(extended_values, i[:, None], axis=-1)[:, 0]
        b = np.take_along_axis(extended_values, (i + 1)[:, None], axis=-1)[:, 0]
        return a + (b - a) * smoother((local - left) / (right - left))
    extended_knots = np.r_[knots, knots[0] + 2. * np.pi]
    wrapped = (angle - knots[0]) % (2. * np.pi) + knots[0]
    i = np.clip(np.searchsorted(extended_knots, wrapped, side="right") - 1, 0, 5)
    u = smoother((wrapped - extended_knots[i]) / (extended_knots[i + 1] - extended_knots[i]))
    return (1. - u) * values[i] + u * values[(i + 1) % 6]


def target_hue_angles(source_angles, rotation, gap_ratios):
    source_angles = np.asarray(source_angles, dtype=float)
    gap_ratios = np.asarray(gap_ratios, dtype=float)
    if np.all(gap_ratios == 1.):
        return source_angles + np.deg2rad(rotation)
    gaps = np.diff(np.r_[source_angles, source_angles[0] + 2. * np.pi])
    weighted = gaps * np.r_[gap_ratios, 1.]
    target = np.empty(6)
    target[0] = source_angles[0] + np.deg2rad(rotation)
    target[1:] = target[0] + np.cumsum(2. * np.pi * weighted[:5] / np.sum(weighted))
    return target


def hue_offsets(geometry, settings):
    return np.array([
        np.rad2deg(target_hue_angles(
            geometry.angles[row],
            settings.get(f"webhueRotation{row}", 0),
            [settings.get(f"webhueGap{row}{gap}", 10) / 10. for gap in range(5)],
        ) - geometry.angles[row])
        for row in range(4)
    ])


def warp_toe(radii):
    values = .1 * np.asarray(radii, dtype=float)
    smallest = np.minimum(2., np.min(values, axis=-1))
    powers = (smallest[..., None] / values) ** 8
    total = (smallest / 2.) ** 8 + np.sum(powers, axis=-1)
    return smallest / total ** .125


def warp(wire, tone, settings, *, quadratic_scale=False):
    point = cone.enter(wire)
    ja, ab = point.ja, point.q[:, 1:]
    geometry = Color(ColorSettings(), tone).web.geometry
    offsets = hue_offsets(geometry, settings)
    controls = {family: np.array([[settings.get(f"web{family}{i}{j}", 0.) for j in range(6)]
                                  for i in range(4)]) for family in ("chroma", "scale")}
    web = Color(ColorSettings(web=dict(hue_degrees=offsets)), tone).web
    q, _ = web.apply(point.q, ja * abs(ja), abs(ja))
    anchors = geometry.anchors
    height = abs(ja)
    row = np.clip(np.searchsorted(anchors, height, side="right") - 1, 0, 2)
    fraction = smoother((height - anchors[row]) / (anchors[row + 1] - anchors[row]))
    angles = geometry.angles[row] + (geometry.angles[row + 1] - geometry.angles[row]) * fraction[:, None]
    target_angles = angles + np.deg2rad(offsets[row] + (offsets[row + 1] - offsets[row]) * fraction[:, None])
    radii = np.exp(np.log(geometry.radii[row]) +
                   (np.log(geometry.radii[row + 1]) - np.log(geometry.radii[row])) * fraction[:, None])
    chroma_stops = controls["chroma"][row] + (controls["chroma"][row + 1] - controls["chroma"][row]) * fraction[:, None]
    source_chroma = np.linalg.norm(q[:, 1:], axis=-1)
    output_angle = np.arctan2(q[:, 2], q[:, 1])
    coefficient = np.exp2(hue_field(output_angle, target_angles, chroma_stops))
    output_chroma = radial_map(source_chroma, coefficient, warp_toe(radii))
    radial_gain = np.divide(output_chroma, source_chroma, out=np.ones_like(output_chroma), where=source_chroma > 0.)
    ab = q[:, 1:] * radial_gain[:, None]

    tints = np.array([[settings.get(f"tone{row}Adaptance{axis}", 0.) for axis in "AB"] for row in "SMWH"])
    tint = cardinal_values(abs(ja), anchors, tints) * smoother(abs(ja) / anchors[0])[:, None]
    ab = adaptance(ab, tint, settings.get("adaptanceHalfSaturation", .25) * abs(ja))

    c = np.linalg.norm(ab, axis=-1)
    radius = np.hypot(ja, c)
    c_fraction = np.divide(c, radius, out=np.zeros_like(c), where=radius > 0.)
    j_fraction = np.divide(abs(ja), radius, out=np.ones_like(c), where=radius > 0.)
    hue = np.arctan2(ab[:, 1], ab[:, 0])
    knots, slopes = [], []
    for i, height in enumerate(anchors):
        # Solve height**2 = (r * j_fraction)**2 + 66 * r * c_fraction.
        knots.append(2. * height ** 2 / (np.hypot(66. * c_fraction, 2. * height * j_fraction) + 66. * c_fraction))
        angles = geometry.angles[i] + np.deg2rad(offsets[i])
        stops = hue_field(hue, angles, controls["scale"][i])
        slopes.append(np.exp2(stops * jc_surface.smoothstep(10. * c_fraction)))
    stretch = integrate_stretch(radius, np.stack([np.zeros_like(radius), *knots], axis=-1),
                               np.stack([slopes[0], *slopes], axis=-1), quadratic_scale=quadratic_scale)
    gain = np.divide(stretch, radius, out=np.ones_like(radius), where=radius > 0.)
    return cone.pack(ja * gain, ab[:, 0] * gain, ab[:, 1] * gain)
