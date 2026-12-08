"""Float64 reference stages at the DCTL XYZ and cone-response boundaries."""
import numpy as np

from color_tools.perceptual_grade_reference.appearance import encode, decode
from color_tools.perceptual_grade_reference.export import OutputCompressionSettings
from color_tools.perceptual_grade_reference.grading import Tone, ToneSettings, kernel, normalized_kernel
from color_tools.perceptual_grade_reference.model import LinearSettings, WHITES, linear_matrix

from . import cone_color, cone_reference, jc_gain, jc_global_shape, jc_prototype, jc_surface
from .dctl import (
    ANCHOR_CENTER_PROTOTYPES, GAIN_PROTOTYPES, GLOBAL_SHAPE_PROTOTYPES,
    OVERLAP_PROTOTYPES, PROTOTYPES, SURFACE_PROTOTYPES,
    TONE_FIT_LINEAR_GAIN_PROTOTYPES, TONE_FIT_PROTOTYPES, UNIFIED_CHROMA_STAGES,
    WARP_QUADRATIC_SCALE_PROTOTYPES,
)

WHITE = cone_reference.WHITE
WHITE_NAMES = ("D65", "D60", "ACES", "D50", "D55", "D75", "DCI", "E")
PEAKS = (500, 1000, 2000, 4000)


def linear_settings(controls):
    index = controls.get("srcWhite", 8)
    xy = WHITES[WHITE_NAMES[index]] if index < 8 else (
        controls.get("srcX", WHITES["D65"][0]), controls.get("srcY", WHITES["D65"][1]))
    return LinearSettings(exposure=controls.get("globalExposure", 0), source_xy=xy,
                          balance=(controls.get("le", 0), controls.get("be", 0)),
                          spread=(controls.get("ls", 0), controls.get("bs", 0)),
                          heading=(controls.get("la", 0), controls.get("ba", 0)))


def tone_settings(controls):
    defaults = ToneSettings()
    nits = tuple(controls.get("input" + name, default) for name, default in
                 zip(("Black", "Shadows", "Midtones", "White", "Highlights"), defaults.input_nits))
    return ToneSettings(input_nits=nits, peak_nits=PEAKS[controls.get("peakNits", 1)],
                        fit=controls.get("remapFit", 0))


def overlap_settings(stage, controls):
    distance = np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
    if stage == "jc_adjacent_overlap":
        weights = np.maximum(0., 1. - distance / 2.) ** 2
    else:
        weights = np.exp2(-(distance ** 2))
    weights /= weights.sum(axis=1, keepdims=True)
    blended = dict(controls)
    c_field = "CGain" if stage in GAIN_PROTOTYPES else "CContrast"
    for field in ("JContrast", c_field):
        names = [f"tone{row}{field}" for row in "SMWH"]
        blended.update(zip(names, weights @ [controls.get(name, 0.) for name in names]))
    return blended


def apply_tone_fit(stage, wire, tone, controls):
    compression = float(tone.nits_to_j(controls.get("blackCompression", 0.)))
    tone_active = tone.active or compression != 0.
    invert = controls.get("direction", 0)

    def compress(value):
        if compression == 0.:
            return value
        return value * (value + compression) / (value + 2. * compression)

    source = compress(tone.source)
    knots = source / source[-1]
    dx, dy = np.diff(knots), np.diff(tone.target)
    slope = min(dy / dx)
    residual = dy - slope * dx
    spans = tuple(zip(knots, knots[1:]))

    def remap(height):
        position = compress(height / 100.) / source[-1]
        transitions = np.stack([normalized_kernel(position, left, right, tone.width)
                                for left, right in spans], axis=-1)
        return 100. * (slope * position + transitions @ residual)

    point = cone_reference.enter(wire)
    ja, ab = point.ja, point.q[:, 1:]

    # The limit of remap(J)/J defines the J-only gain on the chromatic J=0 axis.
    width = float(tone.width)
    sigmoid = np.exp(-knots / width)
    sigmoid /= 1. + sigmoid
    integrals = np.array([kernel(1., left, right, width) for left, right in spans])
    transition_slopes = -np.diff(sigmoid) / integrals
    origin_gain = (slope + transition_slopes @ residual) / source[-1]
    if compression > 0.:
        origin_gain *= .5

    unified = stage in UNIFIED_CHROMA_STAGES or stage == "tone_stage"
    influence = 1. if unified else controls.get("hkInfluence", 1.)

    def tone_ray(scale, ja, hk_chroma):
        if not tone_active:
            return scale
        hs = ja * scale
        if influence == 0. or np.all(hk_chroma == 0.):
            return np.divide(remap(hs), ja, out=scale * np.full_like(ja, origin_gain), where=ja > 0.)
        h = np.hypot(hs, np.sqrt(hk_chroma * scale))
        mapped = remap(h)
        denominator = np.hypot(hk_chroma * scale, 2. * hs * mapped) + hk_chroma * scale
        hk_gain = np.divide(scale * 2. * mapped ** 2, denominator,
                            out=scale * np.full_like(ja, origin_gain), where=denominator > 0.)
        if influence == 1.:
            return hk_gain
        j_gain = np.divide(remap(hs), ja, out=scale * np.full_like(ja, origin_gain), where=ja > 0.)
        return (1. - influence) * j_gain + influence * hk_gain

    def map_chroma(height, chroma):
        if unified:
            return jc_global_shape.unified_chroma_map(height, chroma, controls)
        return jc_global_shape.chroma_map(height, chroma, controls, linear_gain=stage in TONE_FIT_LINEAR_GAIN_PROTOTYPES)

    def tone_gain(height, chroma):
        output_hk_chroma = 66. * chroma
        if not invert:
            return tone_ray(np.ones_like(height), height, output_hk_chroma)
        low, high = np.zeros_like(height), np.ones_like(height)
        for _ in range(64):
            mapped = tone_ray(high, height, output_hk_chroma)
            done = mapped >= 1.
            if np.all(done):
                break
            high = np.where(done, high, high * 2.)
        for _ in range(80):
            middle = (low + high) / 2.
            below = tone_ray(middle, height, output_hk_chroma) < 1.
            low, high = np.where(below, middle, low), np.where(below, high, middle)
        return (low + high) / 2.

    def chroma_gain(height, chroma):
        if not invert:
            adjusted = map_chroma(height, chroma)
            return np.divide(adjusted, chroma, out=np.ones_like(chroma), where=chroma > 0.)
        low, high = np.zeros_like(chroma), np.maximum(chroma, 1.)
        for _ in range(64):
            mapped = map_chroma(height, high)
            done = mapped >= chroma
            if np.all(done):
                break
            high = np.where(done, high, high * 2.)
        for _ in range(80):
            middle = (low + high) / 2.
            below = map_chroma(height, middle) < chroma
            low, high = np.where(below, middle, low), np.where(below, high, middle)
        source_chroma = (low + high) / 2.
        return np.divide(source_chroma, chroma, out=np.ones_like(chroma), where=chroma > 0.)

    height = abs(ja)
    chroma = np.hypot(ab[:, 0], ab[:, 1])
    if stage == "tone_stage":
        gain = tone_gain(height, chroma)
        return cone_reference.pack(ja * gain, ab[:, 0] * gain, ab[:, 1] * gain)
    if unified != bool(invert):
        gain = tone_gain(height, chroma)
        c_gain = chroma_gain(height * gain, chroma * gain)
    else:
        c_gain = chroma_gain(height, chroma)
        gain = tone_gain(height, chroma * c_gain)
    mapped_ab = ab * (c_gain * gain)[:, None]
    return cone_reference.pack(ja * gain, mapped_ab[:, 0], mapped_ab[:, 1])


def warp6(wire, controls):
    angles = np.arange(30, 360, 60)

    def sliders(name):
        return np.array([controls.get(f"{name}{angle}", 0.) for angle in angles])

    def rays(degrees):
        radians = np.deg2rad(degrees)
        return np.stack((np.cos(radians), np.sin(radians)), axis=-1)

    exposure = sliders("exposureStops")
    radial_spread, tangent_spread = sliders("radialSpread"), sliders("perpendicularSpread")
    radial_offset, tangent_offset = sliders("radialHueOffset"), sliders("perpendicularHueOffset")
    marker = np.tile([400., 0., 400.], (len(wire), 1))
    half_saturation = controls.get("exposureHalfSaturation", .25)
    for values, low, high in ((exposure, -.5, .5), (radial_spread, -100., 150.), (tangent_spread, -90., 90.),
                              (radial_offset, -180., 180.), (tangent_offset, -90., 90.),
                              (half_saturation, .05, 1.)):
        if not np.all((low <= values) & (values <= high)):
            return marker
    radial_output = (1. + radial_spread / 100.)[:, None] * rays(angles + radial_offset)
    tangent_output = (1. + tangent_spread / 100.)[:, None] * rays(angles + 90. + tangent_offset)
    matrices = (radial_output[:, :, None] * rays(angles)[:, None, :]
                + tangent_output[:, :, None] * rays(angles + 90.)[:, None, :])

    def matrix_at(degrees):
        sector, fraction = np.divmod((degrees - angles[0]) / 60., 1.)
        left = sector.astype(int) % 6
        return matrices[left] + fraction[:, None, None] * (matrices[(left + 1) % 6] - matrices[left])

    def mapped_degrees(degrees, transforms):
        mapped = np.einsum("nij,nj->ni", transforms, rays(degrees))
        return np.rad2deg(np.arctan2(mapped[:, 1], mapped[:, 0]))

    # Sample the entire circle independently of the DCTL's analytic certificate.
    # This also brackets the inverse when one sector spans over half the output circle.
    grid = np.linspace(angles[0], angles[0] + 360., 6 * 256 + 1)
    grid_matrices = matrix_at(grid)
    grid_output = np.unwrap(mapped_degrees(grid, grid_matrices), period=360.)
    if (np.any(np.linalg.det(grid_matrices) <= 1.e-12) or np.any(np.diff(grid_output) <= 0.)
            or not np.isclose(grid_output[-1] - grid_output[0], 360.)):
        return marker

    point = cone_reference.enter(wire)
    ab = point.q[:, 1:]
    angle = np.rad2deg(np.arctan2(ab[:, 1], ab[:, 0]))
    invert = controls.get("direction", 0)
    if invert:
        target = grid_output[0] + np.mod(angle - grid_output[0], 360.)
        right = np.clip(np.searchsorted(grid_output, target), 1, len(grid) - 1)
        low, high = grid[right - 1], grid[right]
        output_low = grid_output[right - 1]
        for _ in range(45):
            middle = (low + high) / 2.
            output = mapped_degrees(middle, matrix_at(middle))
            output += 360. * np.ceil((output_low - output) / 360.)
            below = output < target
            low, high = np.where(below, middle, low), np.where(below, high, middle)
        angle = (low + high) / 2.
        transformed = np.linalg.solve(matrix_at(angle), ab[..., None])[..., 0]
    else:
        transformed = np.einsum("nij,nj->ni", matrix_at(angle), ab)

    # After undoing the chroma matrix, the common exposure gain cancels in saturation.
    chroma_fourth = np.linalg.norm(transformed if invert else ab, axis=-1) ** 4
    total = chroma_fourth + (half_saturation * abs(point.ja)) ** 4
    weight = np.divide(chroma_fourth, total, out=np.zeros_like(total), where=total > 0.)
    hue_stops = np.interp(angle, angles, exposure, period=360.)
    stops = weight * hue_stops
    gain = np.exp2(-stops if invert else stops)
    return cone_reference.pack(gain * point.ja, gain * transformed[:, 0], gain * transformed[:, 1])


def adaptation(wire, tone, controls):
    point = cone_reference.enter(wire)
    height = abs(point.ja)
    anchors = np.r_[0., 100. * tone.target[1:]]
    targets = np.column_stack([
        np.interp(height, anchors, [0.] + [controls.get(f"tone{row}Adaptance{axis}", 0.) for row in "SMWH"])
        for axis in "AB"
    ])
    ab = adaptation_map(point.q[:, 1:], targets,
                        controls.get("adaptanceHalfSaturation", .25) * height,
                        bool(controls.get("direction", 0)))
    return cone_reference.pack(point.ja, ab[:, 0], ab[:, 1])


def adaptation_map(ab, targets, reach, invert):
    """Float64 form of the DCTL's signed, constant-speed chromatic displacement."""
    length = np.linalg.norm(targets, axis=-1)
    direction = np.divide(targets, length[:, None], out=np.zeros_like(targets),
                          where=length[:, None] > 0.)
    exact = np.zeros_like(length, dtype=bool)
    if invert:
        exact = np.all(ab == targets, axis=-1)
    else:
        exact = np.all(ab == 0., axis=-1)
    normalizer = np.maximum.reduce((np.max(np.abs(ab), axis=-1), length, reach))
    normalizer = np.where(normalizer == 0., 1., normalizer)
    a, b = ab[:, 0] / normalizer, ab[:, 1] / normalizer
    along = a * direction[:, 0] + b * direction[:, 1]
    across = b * direction[:, 0] - a * direction[:, 1]
    sign = -1. if invert else 1.
    step = sign * length / normalizer
    reach_fourth = (reach / normalizer) ** 4
    center_travel = reach_fourth + step ** 4 * .2
    low, high = np.zeros_like(length), np.full_like(length, 2.)
    for _ in range(64):
        multiplier = (low + high) / 2.
        half_step = .5 * step * multiplier
        half_squared = half_step * half_step
        middle = along + half_step
        middle_squared = middle * middle
        joint = middle_squared + across * across
        mean = (reach_fourth + joint * joint
                + 2. * half_squared * (middle_squared + across * across / 3.)
                + .2 * half_squared * half_squared)
        below = multiplier * mean < center_travel
        low, high = np.where(below, multiplier, low), np.where(below, high, multiplier)
    shift = sign * length * ((low + high) / 2.)
    result = ab + shift[:, None] * direction
    result[exact | (length == 0.)] = np.where(invert, 0., targets)[exact | (length == 0.)]
    return result


def staged_appearance(wire, controls):
    point = cone_reference.enter(wire)
    height = abs(point.ja)
    chroma = np.hypot(point.q[:, 1], point.q[:, 2])
    pivot = height * jc_global_shape.saturation_at_position(controls.get("saturationPivot", .5))
    contrast = controls.get("saturationContrast", 1.)
    muted = controls.get("mutedGain", 1.)
    crossover = 100. * controls.get("cToneCrossover", .45)
    span = crossover * controls.get("cToneWidth", 1.)
    tone = 1. + (height - crossover) / span

    def map_radius(radius):
        below = radius < pivot
        weight = np.divide(radius, pivot, out=np.zeros_like(radius), where=below)
        mapped = np.where(below, radius / (contrast + (1. - contrast) * weight),
                          pivot + contrast * (radius - pivot))
        return jc_global_shape.tonal_chroma_gain(tone, height * (35. / 75.), muted * mapped,
                                                 controls, linear_gain=True)

    if controls.get("direction", 0):
        # Bound the inverse with the minimum possible total gain, then solve the
        # forward equation independently of the DCTL's analytic inverse.
        min_tonal_gain = np.exp2(min(0., controls.get("shadowChroma", 0.), controls.get("highlightChroma", 0.)))
        high = chroma / (muted * min(contrast, 1. / contrast) * min_tonal_gain)
        low = np.zeros_like(chroma)
        for _ in range(60):
            middle = (low + high) / 2.
            below = map_radius(middle) < chroma
            low, high = np.where(below, middle, low), np.where(below, high, middle)
        radius = (low + high) / 2.
    else:
        radius = map_radius(chroma)
    scale = np.divide(radius, chroma, out=np.ones_like(chroma), where=chroma > 0.)
    return cone_reference.pack(point.ja, point.q[:, 1] * scale, point.q[:, 2] * scale)


def apply(stage, values, controls):
    """Evaluate one node using only its own input for all selectors and repair."""
    values = np.asarray(values, dtype=np.float64)
    if stage in ("linear", "linear_new", "linear_legacy"):
        return values @ linear_matrix(linear_settings(controls), WHITE).T
    if stage in ("input", "input_new", "input_legacy"):
        return cone_reference.from_xyz(values)
    if stage in ("output", "output_new", "output_legacy"):
        latest = stage == "output_new"
        compression = OutputCompressionSettings(
            enabled=bool(controls.get("saturationCompression", False)),
            knee=controls.get("saturationKnee", .7 if latest else .5),
            ceiling=controls.get("saturationCeiling", .9 if latest else 1.),
        )
        return cone_reference.output(values, compression,
                                     density=controls.get("subtractiveDensity", .05 if latest else 0.),
                                     pivot=controls.get("densityPivot", .7 if latest else .5))
    if stage in GLOBAL_SHAPE_PROTOTYPES:
        return jc_global_shape.apply(values, controls)
    if stage == "warp6":
        return warp6(values, controls)
    if stage == "appearance":
        return staged_appearance(values, controls)
    if stage in OVERLAP_PROTOTYPES:
        controls = overlap_settings(stage, controls)
        stage = "jc"
    tone = Tone(tone_settings(controls))
    if stage == "adaptation":
        return adaptation(values, tone, controls)
    if stage in ("tone_stage", *TONE_FIT_PROTOTYPES, *TONE_FIT_LINEAR_GAIN_PROTOTYPES, *UNIFIED_CHROMA_STAGES):
        return apply_tone_fit(stage, values, tone, controls)
    if stage in GAIN_PROTOTYPES:
        return jc_gain.apply(stage, values, tone, overlap_settings(stage, controls))
    if stage in ("jc", "warp") or stage in ANCHOR_CENTER_PROTOTYPES or stage in WARP_QUADRATIC_SCALE_PROTOTYPES:
        if controls.get("direction", 0):
            raise ValueError("The independent Stage 3 reference evaluates the forward direction")
        if stage == "jc_anchor_centers":
            controls = overlap_settings("jc_broad_overlap", controls)
            return cone_color.jc(values, tone, controls, anchor_centers=True)
        if stage == "jc":
            return cone_color.jc(values, tone, controls)
        return cone_color.warp(values, tone, controls, quadratic_scale=stage in WARP_QUADRATIC_SCALE_PROTOTYPES)
    if stage == "tone":
        if not tone.active:
            return values.copy()
        result = tone.apply(cone_reference.enter(values))
        return cone_reference.pack(result.ja, result.q[..., 1], result.q[..., 2])
    appearance = encode(values, WHITE)
    if stage in PROTOTYPES:
        result = jc_prototype.apply(stage, appearance, tone, controls)
    elif stage in SURFACE_PROTOTYPES:
        result = jc_surface.apply(appearance, tone, controls)
    else:
        raise ValueError(f"Unknown stage {stage}")
    graded = values.copy()
    if np.any(result.changed):
        graded[result.changed] = decode(result.q[result.changed], result.energy[result.changed], WHITE)
    return graded


def tolerance(expected):
    """Per-pixel peak-relative tolerance for float32 output in linear XYZ."""
    return np.maximum(.001 * np.max(abs(expected), axis=-1), 1e-7)
