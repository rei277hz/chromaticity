"""Bake a display fit's forward, scene-linear Grade into one Resolve DCTL."""
import argparse
import json
from pathlib import Path

import numpy as np

from color_tools.perceptual_grade_lut_fit import full, linear, stages, warp
from pg_dctl_tools.generate_dctl import ANCHOR_DEGREES, TRANSFORM_DECLARATION, number, numerical_source


def vector(values):
    return "make_float3(" + ", ".join(map(number, values)) + ")"


def export_warp(controls):
    """Round a certified fit for the float32 Warp used by Resolve."""
    rounded = controls.astype(np.float32)
    if warp.certified(rounded):
        return rounded, 1.
    # A constrained optimum can lie within a rounding error of a sector
    # boundary. Leave room for float32 matrix arithmetic by moving only
    # spreads and hue offsets a few parts per million toward identity.
    scale = 1. - 32 * float(np.finfo(np.float32).eps)
    adjusted = controls.copy()
    anchors = adjusted[:-1].reshape(len(ANCHOR_DEGREES), -1)
    anchors[:, 1:] *= scale
    rounded = adjusted.astype(np.float32)
    if not warp.certified(rounded):
        raise ValueError("Fitted Warp no longer passes its certificate at float32 precision")
    return rounded, scale


def transform(settings):
    if set(settings) != set(full.NAMES):
        raise ValueError(f"Expected all {len(full.NAMES)} native Grade controls")
    theta = np.array([settings[key] for key in full.NAMES], dtype=np.float64)
    full.to_unit(theta)
    exported, scale = export_warp(theta[full.WARP])
    settings = {**settings, **dict(zip(warp.NAMES, exported, strict=True))}
    matrix = linear.reference_matrix(theta[:len(linear.NAMES)])
    rows = ",\n        ".join(vector(row) for row in matrix)

    def values(*keys):
        return ", ".join(number(settings[k]) for k in keys)

    def anchors(field):
        return "{" + values(*(f"warp_{field}_{a}" for a in ANCHOR_DEGREES)) + "}"

    targets = ",\n        ".join(
        f"make_float3({values(f'adaptance_{level}_a', f'adaptance_{level}_b')}, 0.0f)"
        for level in ("shadows", "midtones", "white", "highlights"))
    return f"""{TRANSFORM_DECLARATION}
    // Linear, including source-white adaptation and exposure.
    ColorMat grade = color_mat(
        {rows});
    float3 xyz = color_mv(grade, make_float3(p_R, p_G, p_B));
    PGValue result = pg_cone_input(xyz);
    // Warp spreads and hue offsets use a float32 export scale of {scale:.12g}.
    PGWarp6Settings warp = {{
        {anchors("exposure_stops")},
        {anchors("radial_spread")},
        {anchors("radial_hue_offset")},
        {anchors("perpendicular_spread")},
        {anchors("perpendicular_hue_offset")},
        {values("warp_neutral_protection")}
    }};
    if (result.valid) result = pg_cone_warp6(result.v, warp, 0);

    // Preserve fractional Remap Fit. Peak index 1 is 1000 nits.
    if (result.valid) result = pg_cone_tone_stage(result.v, {values("black_compression_nits")},
        make_float3({values("input_shadows_nits", "input_midtones_nits", "input_highlights_nits")}),
        {values("remap_fit")}, 1, 0);
    PGAdaptationSettings adapt = {{{{
        {targets}
    }}}};
    if (result.valid) result = pg_cone_adaptation(result.v, adapt, 1, 0);
    PGChromaSlope shoulder = {{{values(*stages.SHOULDER_NAMES)}}};
    if (result.valid) result = pg_cone_appearance(result.v,
        {values("saturation_contrast", "saturation_pivot", "shadow_chroma", "highlight_chroma")},
        {values("tone_crossover", "tone_crossover_width")}, shoulder, 0);

    // Apply the fitted CMY shoulder in AP1 and return scene-linear XYZ D65.
    if (result.valid) result = pg_cone_output(result.v, 1, 0,
        make_float3({values("output_cyan_threshold", "output_magenta_threshold", "output_yellow_threshold")}),
        make_float3({values("output_cyan_limit", "output_magenta_limit", "output_yellow_limit")}),
        {values("output_roll_off")});
    float3 output = result.valid ? result.v : pg_diagnostic(p_Width, p_Height, p_X, p_Y);
    return make_float3(output.x, output.y, output.z);
}}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-dir", "color-source", "report", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if (report["mode"] != "aces" or report["output"]["limit_to_gamut"] is not True
            or report["output"]["gamut"] != "ap1"
            or report["fixed_settings"] != {**full.FIXED_SETTINGS, "peak_nits": 1000, "direction": "forward"}):
        raise ValueError("Expected a forward display fit with AP1 Output and a 1000-nit peak")
    kernels = numerical_source(args.source_dir, args.color_source,
                               ("input", "warp6", "tone_stage", "adaptation", "appearance", "output"))
    args.output.write_text(
        f"// Perceptual Grade | {report['target']} | {report['search']['start_count']} starts\n"
        "// Linear XYZ D65 in and out, reference white Y = 1 (203 nits).\n"
        "// Apply the ACES 2.0 display view in a separate node after this grade.\n"
        "/* PG_NUMERICAL_BEGIN */\n" + kernels + "/* PG_NUMERICAL_END */\n"
        + transform(report["best"]["settings"]), encoding="utf-8")


if __name__ == "__main__":
    main()
