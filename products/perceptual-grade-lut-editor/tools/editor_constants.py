"""Compile the fitter's LUT Editor contract for the browser without shipping Python."""
import argparse
import json
import math
from pathlib import Path

from color_tools.perceptual_grade_lut_fit.editor_contract import FIXTURE_MODEL, linear, spec


# The editor's slider pages and packed Warp rows have a fixed local order.
# Bind by ID so changing the Resolve layout cannot change their meaning.
def sliders():
    controls = {c["name"]: c for c in spec.controls() if c["stage"] != "Output"}
    names = [
        *linear.PARAM_NAMES, "input_shadows_ev", "input_midtones_ev", "input_highlights_ev",
        "tone_tangent_stops", "shadow_contrast", "color_follows_contrast",
        *(spec.warp_name(field, i) for i in range(6)
          for field in ("exposure_stops", "radial_density", "radial_hue_offset", "midpoint_density", "midpoint_hue")),
        "warp_neutral_protection", "merged_black_level",
        *(f"toning_{level}_{axis}" for level in spec.TONING_NAMES for axis in "ab"),
        "saturation_contrast", "saturation_stops", "sqrt_chroma_compression_strength",
        "saturation_knee", "compression_slope",
    ]
    if len(names) != 62 or set(names) != controls.keys():
        raise ValueError("LUT Editor control IDs changed. Update the editor's open grade layout.")
    return [controls[name] for name in names]


def rust():
    def values(items):
        return json.dumps(items, allow_nan=False)

    destinations = list(spec.DESTINATIONS.values())
    lines = [
        f"const CAT: Matrix = {values(linear.CAT16)};",
        f"const WHITE: [f64; 2] = {values(linear.D65)};",
        f"const WHITE_PLANES: &[Triple] = &{values(linear.WHITE_PLANES)};",
        f"const WHITE_POLYGON: &[[f64; 2]] = &{values(linear.WHITE_POLYGON)};",
        f"const ANCHORS: [[f64; 2]; 2] = {values(linear.references())};",
        f"const REFERENCE: f64 = {spec.REFERENCE};",
        f"const FL: f64 = {spec.FL};",
        f"const WHITE_RESPONSE: f64 = {spec.AW / 3.05};",
        f"const GAMMA: f64 = {spec.GAMMA};",
        f"const HK: f64 = {spec.HK};",
        f"const MIN_HUE_GAP: f64 = {spec.MIN_HUE_GAP};",
        f"const MAX_SLOPE_KNEE: f64 = {spec.MAX_SLOPE_KNEE};",
        f"const TONE_NITS: Triple = {values(destinations)};",
        f"const TONE_J: Triple = {values(spec.TONE_J)};",
        f"const TONING_J: [f64; 6] = {values([0., *spec.TONING_J])};",
        f"const TRANSITION: f64 = {spec.TRANSITION};",
        f"const PIVOT: f64 = {spec.PIVOT};",
        f"const MIDTONE_GAP: f64 = {math.log2(destinations[1] / destinations[0])};",
        "const SLIDERS: [Control; CONTROL_COUNT] = [",
    ]
    for i, row in enumerate(sliders()):
        lines.append(f'    Control {{ index: {i}, name: "{row["name"]}", stage: "{row["stage"]}", '
                     f'value: {row["default"]}, min: {row["min"]}, max: {row["max"]}, step: {row["step"]} }},')
    return "\n".join([*lines, "];", ""])


def shader(body):
    def vec(row):
        return "vec3<f32>(" + ", ".join(map(str, row)) + ")"

    columns = ", ".join(vec(column) for column in zip(*linear.CAT16, strict=True))
    return f"""const CAT = mat3x3<f32>({columns});
const WHITE = {vec(linear.xyz(linear.D65))};
const FL = {spec.FL};
const GAMMA = {spec.GAMMA};
const HK = {spec.HK};
const WHITE_RESPONSE = {spec.AW / 3.05};

{body}"""


def fixtures(data):
    """Only Open Forward is part of this editor, including its fitting objective."""
    def triples(points):
        return json.dumps([list(map(float, row)) for row in points], allow_nan=False)

    if data["model"] != FIXTURE_MODEL:
        raise ValueError("Expected LUT Editor conformance data")
    cases = []
    ordered = sliders()
    for case in data["cases"]:
        if case["gamut"] is not None or case["inverse"]:
            continue
        settings = [float(case["controls"][c["name"]]) for c in ordered]
        xyz = case["xyz"]
        expected = case["expected_xyz"]
        if not xyz or len(xyz) != len(expected):
            raise ValueError(f"Missing samples for {case['name']}")
        cases.append(f'    ({json.dumps(case["name"], ensure_ascii=False)}, {settings}, '
                     f'&{triples(xyz)}, &{triples(expected)}),')
    if not cases:
        raise ValueError("No Open Forward fixtures")
    return "\n".join([
        "const CASES: &[(&str, [f64; 62], &[[f64; 3]], &[[f64; 3]])] = &[",
        *cases, "];", "",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--shader", type=Path)
    source.add_argument("--fixtures", type=Path)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    if args.fixtures:
        (out / "editor_grade_cases.rs").write_text(fixtures(json.loads(args.fixtures.read_text())))
        return
    (out / "editor_grade.rs").write_text(rust())
    (out / "editor_grade.wgsl").write_text(shader(args.shader.read_text()))
    levels = {k: math.log2(v / spec.REFERENCE) for k, v in spec.DESTINATIONS.items()}
    (out / "editor_grade.ts").write_text(
        f"export const TONE_EV = {json.dumps(levels)};\n"
        f"export const ANCHORS = {json.dumps(spec.HUES)};\n"
    )


if __name__ == "__main__":
    main()
