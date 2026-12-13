"""Float64 reference stages at the DCTL XYZ and cone-response boundaries."""
import numpy as np

from color_tools.perceptual_grade_reference.dctl_stages import (
    AdaptanceSettings, AdaptanceStage, AppearanceSettings, AppearanceStage, ToneStage, ToneStageSettings,
)
from color_tools.perceptual_grade_reference.responses import State
from color_tools.perceptual_grade_reference.export import OutputCompressionSettings
from color_tools.perceptual_grade_reference.model import LinearSettings, WHITES, linear_matrix

from . import cone_reference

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
    levels = tuple(controls.get("input" + name, default) for name, default in
                   zip(("Shadows", "Midtones", "Highlights"), ToneStageSettings().input_nits))
    return ToneStageSettings(input_nits=levels, peak_nits=PEAKS[controls.get("peakNits", 1)],
                             fit=controls.get("remapFit", 0),
                             black_compression_nits=controls.get("blackCompression", 0.))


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
    half_saturation = controls.get("halfInfluenceSaturation", .25)
    for values, low, high in ((exposure, -.5, .5), (radial_spread, -100., 150.), (tangent_spread, -95., 150.),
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
    chroma_squared = np.linalg.norm(transformed if invert else ab, axis=-1) ** 2
    total = chroma_squared + (half_saturation * abs(point.ja)) ** 2
    weight = np.divide(chroma_squared, total, out=np.zeros_like(total), where=total > 0.)
    hue_stops = np.interp(angle, angles, exposure, period=360.)
    stops = weight * hue_stops
    gain = np.exp2(-stops if invert else stops)
    return cone_reference.pack(gain * point.ja, gain * transformed[:, 0], gain * transformed[:, 1])


def apply(stage, values, controls):
    """Evaluate one node using only its own input for all selectors and repair."""
    values = np.asarray(values, dtype=np.float64)
    if stage == "linear_new":
        return values @ linear_matrix(linear_settings(controls), WHITE).T
    if stage == "input_new":
        return cone_reference.from_xyz(values)
    if stage == "output_new":
        compression = OutputCompressionSettings(
            enabled=bool(controls.get("saturationCompression", False)),
            knee=controls.get("saturationKnee", .4),
            ceiling=controls.get("saturationCeiling", .9),
        )
        return cone_reference.output(values, compression,
                                     limit=bool(controls.get("limitToGamut", True)),
                                     gamut=controls.get("outputGamut", 0),
                                     hk_repair=controls.get("hkRepair", 0))
    if stage == "warp6":
        return warp6(values, controls)

    appearance = cone_reference.enter(values)
    state = State(appearance.q, appearance.ja * abs(appearance.ja))
    inverse = bool(controls.get("direction", 0))
    if stage in ("appearance_density_before", "appearance_density_after",
                 "appearance_density_before_gradual"):
        settings = AppearanceSettings(
            saturation_contrast=controls.get("saturationContrast", 1.),
            saturation_pivot=controls.get("saturationPivot", .5),
            shadow_chroma=controls.get("shadowChroma", 0.),
            highlight_chroma=controls.get("highlightChroma", 0.),
            tone_crossover=controls.get("toneCrossover", .45),
            tone_crossover_width=controls.get("toneCrossoverWidth", 1.),
        )
        grade = AppearanceStage(settings)
        before = stage != "appearance_density_after"
        gradual = stage == "appearance_density_before_gradual"
        density_first = before != inverse

        def density_step(source):
            if controls.get("subtractiveDensity", 0.) == 0.:
                return source
            chart = cone_reference.enter(source)
            ja = chart.ja
            chroma = np.hypot(chart.q[:, 1], chart.q[:, 2])
            knee = controls.get("densityKnee", .4)
            saturation = np.divide(chroma, np.abs(ja), out=np.full_like(chroma, np.inf),
                                   where=np.abs(ja) > 0.)
            weight = np.zeros_like(chroma)
            active = (chroma > 0.) & (saturation > knee)
            ramp = (saturation[active] - knee) / .4
            if gradual:
                values = np.empty_like(ramp)
                near = ramp <= 1.
                square = ramp[near] * ramp[near]
                values[near] = square / (1. + square)
                inverse_ramp = 1. / ramp[~near]
                values[~near] = 1. / (1. + inverse_ramp * inverse_ramp)
                weight[active] = values
            else:
                weight[active] = 1. - np.exp(-(ramp * ramp))
            weight[(chroma > 0.) & (ja == 0.)] = 1.
            amount = controls.get("subtractiveDensity", 0.)
            gain = 10. ** ((amount if inverse else -amount) * weight)
            return cone_reference.pack(ja * gain, chart.q[:, 1] * gain, chart.q[:, 2] * gain)

        if density_first:
            values = density_step(values)
            appearance = cone_reference.enter(values)
            state = State(appearance.q, appearance.ja * abs(appearance.ja))
        result = grade.inverse_state(state) if inverse else grade.apply_state(state)
        values = cone_reference.pack(result.ja, result.q[:, 1], result.q[:, 2])
        if not density_first:
            values = density_step(values)
        return values
    elif stage in ("tone_stage", "adaptation"):
        tone = ToneStage(tone_settings(controls))
        if stage == "tone_stage":
            result = tone.inverse_state(state) if inverse else tone.apply_state(state)
        else:
            settings = AdaptanceSettings(
                targets=tuple(tuple(controls.get(f"tone{row}Adaptance{axis}", 0.) for axis in "AB")
                              for row in "SMWH"),
                half_influence_saturation=controls.get("halfInfluenceSaturation", .25),
            )
            result = AdaptanceStage(settings, tone).apply_state(state, inverse=inverse)
    else:
        raise ValueError(f"Unknown DCTL stage {stage}")
    return cone_reference.pack(result.ja, result.q[:, 1], result.q[:, 2])


def tolerance(expected):
    """Per-pixel peak-relative tolerance for float32 output in linear XYZ."""
    return np.maximum(.001 * np.max(abs(expected), axis=-1), 1e-7)
