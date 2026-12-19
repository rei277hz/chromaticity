"""Generate the Resolve DCTL product stages."""
import argparse
import json
from pathlib import Path
import tomllib

from color_tools.color_core.chroma_slope import WHITE_J
from color_tools.perceptual_grade_core.model import linear
from color_tools.perceptual_grade_reference.appearance import response_constants
from color_tools.perceptual_grade_reference.responses import GAMMA
from .stages import DCTL_STAGES


# Resolve expects the complete entry-point declaration on one physical line.
TRANSFORM_DECLARATION = ("__DEVICE__ float3 transform(int p_Width,int p_Height,int p_X,int p_Y,"
                         "float p_R,float p_G,float p_B) {")

CONE_DOMAINS = {
    "input": "Linear XYZ D65 to modCAM16 cone responses",
    "warp6": "modCAM16 cone responses",
    "tone_stage": "modCAM16 cone responses",
    "adaptation": "modCAM16 cone responses",
    "appearance": "modCAM16 cone responses",
    "output": "modCAM16 cone responses to linear XYZ D65",
}
STAGE_HEADERS = {
    "linear": ("linear",),
    "input": ("cone_chart",),
    "warp6": ("cone_chart", "warp6"),
    "tone_stage": ("cone_chart", "jc_tone_compression", "tone_fit", "jc_tone_curve",
                   "cone_tone_stage", "jc_tone_overlay"),
    "adaptation": ("cone_chart", "adaptation_displacement", "adaptation"),
    "appearance": ("cone_chart", "jc_gain_common", "chroma_shape", "chroma_slope", "appearance"),
    "output": ("cone_output",),
}


def number(value):
    literal = format(value, ".12g")
    if "." not in literal and "e" not in literal:
        literal += ".0"
    return literal + "f"


ANCHOR_DEGREES = range(30, 360, 60)
WARP_FIELDS = {
    "exposureStops": (0, -0.5, 0.5, 0.01),
    "radialSpread": (0, -100, 150, 0.1),
    "radialHueOffset": (0, -180, 180, 0.1),
    "perpendicularSpread": (0, -95, 150, 0.1),
    "perpendicularHueOffset": (0, -90, 90, 0.1),
}


def warp6_controls():
    for angle in ANCHOR_DEGREES:
        for field, (default, minimum, maximum, step) in WARP_FIELDS.items():
            yield dict(name=f"{field}{angle}", type="DCTLUI_SLIDER_FLOAT",
                       default=default, min=minimum, max=maximum, step=step,
                       label_id=f"warp6.{field}.{angle}", tooltip_id=f"warp6.tooltip.{field}")


def ui_header(stage, slug, version, controls, messages):
    domain = CONE_DOMAINS.get(stage, "Linear XYZ D65")
    lines = [f"// Perceptual Grade {version} | {slug} | {domain}, reference white 203 nits."]
    names = set()
    labels = set()
    tooltips = []
    for control in controls:
        name = control["name"]
        label = messages[control["label_id"]]
        if "(" in label or ")" in label:
            raise ValueError(f"ASCII parentheses in Resolve control label for {stage}: {name} / {label}")
        if name in names or label in labels:
            raise ValueError(f"Duplicate Resolve control in {stage}: {name} / {label}")
        names.add(name)
        labels.add(label)
        kind = control["type"]
        if kind == "DCTLUI_COMBO_BOX":
            enums, options = control["options"]
            arguments = [str(control["default"]), "{" + ", ".join(enums) + "}",
                         "{" + ", ".join(messages[key] for key in options) + "}"]
        elif kind == "DCTLUI_CHECK_BOX":
            arguments = [str(control["default"])]
        else:
            encode = number if kind == "DCTLUI_SLIDER_FLOAT" else str
            arguments = [encode(control[key]) for key in ("default", "min", "max", "step")]
        lines.append(f"DEFINE_UI_PARAMS({name}, {label}, {kind}, {', '.join(arguments)})")
        # Resolve reads DEFINE_UI_TOOLTIP strings as UTF-8 source text. C-style
        # ``\\uXXXX`` escapes are not decoded by the DCTL UI parser, so keep
        # localized characters as UTF-8 in the generated source.
        tooltip = json.dumps(messages[control["tooltip_id"]], ensure_ascii=False)
        tooltips.append(f"DEFINE_UI_TOOLTIP({label}, {tooltip})")
    for kind in ("DCTLUI_SLIDER_INT", "DCTLUI_SLIDER_FLOAT"):
        if sum(c["type"] == kind for c in controls) > 64:
            raise ValueError(f"{stage} exceeds Resolve's 64-control limit for {kind}")
    return "\n".join(lines + tooltips) + "\n"


def white_guard_source():
    """Project a custom white point onto the shared admissible CAT16 polygon."""
    vertices = linear.WHITE_POLYGON
    lines = ["__DEVICE__ float3 pg_source_vertex(int index) {"]
    for i, (x, y) in enumerate(vertices):
        lines.append(f"    if (index == {i}) return make_float3({number(x)}, {number(y)}, 0.0f);")
    lines.extend(["    return make_float3(0.3127f, 0.329f, 0.0f);", "}"])
    conditions = [f"({number(a)}*x + {number(b)}*y + {number(c)} >= 0.0f)"
                  for a, b, c in linear.WHITE_PLANES]
    return "\n".join(lines) + f"""
__DEVICE__ float3 pg_safe_source_xy(float x, float y) {{
    x = _fminf(0.9f, _fmaxf(0.0f, x));
    y = _fminf(0.9f, _fmaxf(0.0f, y));
    float3 point = make_float3(x, y, 0.0f);
    if ({" && ".join(conditions)}) return point;
    float distance = 1e20f;
    float3 nearest = point;
    for (int i = 0; i < {len(vertices)}; ++i) {{
        float3 start = pg_source_vertex(i);
        float3 edge = pg_source_vertex((i + 1) % {len(vertices)}) - start;
        float t = _fminf(1.0f, _fmaxf(0.0f, color_dot(point - start, edge) / color_dot(edge, edge)));
        float3 candidate = make_float3(_fmaf(edge.x, t, start.x), _fmaf(edge.y, t, start.y), 0.0f);
        float error = color_dot(point - candidate, point - candidate);
        if (error < distance) {{ distance = error; nearest = candidate; }}
    }}
    return nearest;
}}
"""


def output_gamut_source():
    """Bake both directions of the adapted XYZ D65 to scene RGB transform."""
    def vector(values):
        return "make_float3(" + ", ".join(map(number, values)) + ")"

    def matrix_literal(matrix):
        return "color_mat(" + ", ".join(map(vector, matrix)) + ")"

    lines = ["typedef struct { ColorMat to_rgb; ColorMat to_xyz; } PGOutputGamut;",
             "__DEVICE__ PGOutputGamut pg_output_gamut(int gamut) {", "    PGOutputGamut result;"]
    # Match the order of the Output Gamut combo box.
    for index, space in enumerate(("ACEScg", "Linear Rec.2020", "Linear Rec.709")):
        to_white = linear.bradford(linear.D65, linear.white(space))
        to_rgb = linear.mm(linear.xyz_to_rgb(space), to_white)
        branch = ("if (gamut == 0)", "else if (gamut == 1)", "else")[index]
        lines.extend((f"    {branch} {{", f"        result.to_rgb = {matrix_literal(to_rgb)};",
                      f"        result.to_xyz = {matrix_literal(linear.inverse(to_rgb))};", "    }"))
    lines.extend(("    return result;", "}"))
    return "\n".join(lines) + "\n"


def stage_call(stage):
    if stage == "warp6":
        arrays = ["{" + ", ".join(f"{field}{angle}" for angle in ANCHOR_DEGREES) + "}"
                  for field in WARP_FIELDS]
        fields = ",\n        ".join([*arrays, "halfInfluenceSaturation"])
        setup = "    PGWarp6Settings settings = {\n        " + fields + "\n    };\n"
        return setup, "pg_cone_warp6(pixel, settings, direction)"
    if stage == "tone_stage":
        return "", ("pg_cone_tone_stage(pixel, blackCompression, make_float3(inputShadows, inputMidtones, "
                    "inputHighlights), remapFit, peakNits, direction)")
    if stage == "adaptation":
        centers = ", ".join(f"make_float3(tone{row}AdaptanceA, tone{row}AdaptanceB, 0.0f)" for row in "SMWH")
        setup = "    PGAdaptationSettings settings = {{" + centers + "}, halfInfluenceSaturation};\n"
        return setup, "pg_cone_adaptation(pixel, settings, peakNits, direction)"
    if stage == "appearance":
        setup = ("    PGChromaSlope shoulder = {chromaCompressionStrength, saturationKnee, compressionSlope, "
                 "shadowSlopeTransition, highlightSlopeTransition};\n")
        return setup, ("pg_cone_appearance(pixel, saturationContrast, saturationPivot, "
                       "shadowChroma, highlightChroma, toneCrossover, toneCrossoverWidth, shoulder, direction)")
    if stage == "linear":
        return "", "pg_linear_xyz(pixel, srcWhite, srcX, srcY, globalExposure, la, ls, le, ba, bs, be)"
    if stage == "input":
        return "", "pg_cone_input(pixel)"
    if stage == "output":
        return "", ("pg_cone_output(pixel, limitToGamut, outputGamut, "
                    "make_float3(cyanThreshold, magentaThreshold, yellowThreshold), "
                    "make_float3(cyanLimit, magentaLimit, yellowLimit), rollOff)")
    raise ValueError(f"Unknown DCTL stage {stage}")


def entry_point(stage):
    setup, call = stage_call(stage)
    overlay = ""
    if stage == "tone_stage":
        overlay = """    if (showToneCurve && result.valid) {
        output = pg_jc_tone_overlay_pixel(output, p_Width, p_Height, p_X, p_Y,
                    make_float3(inputShadows, inputMidtones, inputHighlights),
                    blackCompression, remapFit, peakNits, direction);
    }
"""
    diagnostic = ("make_float3(400.0f, 0.0f, 400.0f)" if stage in CONE_DOMAINS and
                  stage != "output" else
                  "pg_diagnostic(p_Width, p_Height, p_X, p_Y)")
    return f"""{TRANSFORM_DECLARATION}
    float3 pixel = make_float3(p_R, p_G, p_B);
{setup}    PGValue result = pg_value(color_zero3(), 0);
    if (color_finite3(pixel)) result = {call};
    float3 output = result.valid ? result.v : {diagnostic};
{overlay}    return make_float3(output.x,output.y,output.z);
}}
"""


def numerical_source(source_dir, color_source, stages, *, overlay=False):
    """Share the numeric kernels across Resolve nodes and single-file grades."""
    def header(name):
        return (source_dir / (name + ".dctlh")).read_text(encoding="utf-8")

    common = color_source.read_text() + header("common")
    if "linear" in stages:
        common += white_guard_source()
    if any(stage in CONE_DOMAINS for stage in stages):
        fl, aw = response_constants(203.0)
        common += f"#define PG_FL {number(fl)}\n#define PG_AW {number(aw)}\n#define PG_GAMMA {number(GAMMA)}\n"
        common += header("foundation") + header("core")
    if "appearance" in stages:
        common += f"#define PG_SLOPE_WHITE_J {number(WHITE_J)}\n"
    if "output" in stages:
        common += output_gamut_source()
    headers = dict.fromkeys(name for stage in stages for name in STAGE_HEADERS[stage])
    if not overlay:
        headers.pop("jc_tone_overlay", None)
    return common + "".join(header(name) for name in headers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("output-dir", "source-dir", "color-source", "metadata", "catalog-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    version = tomllib.loads(args.metadata.read_text())["version"]
    spec = json.loads((args.source_dir / "ui-spec.json").read_text())
    catalogs = {file.stem: json.loads(file.read_text(encoding="utf-8"))
                for file in sorted(args.catalog_dir.glob("*.json"))}
    cone_locales = json.loads((args.source_dir / "cone-locales.json").read_text(encoding="utf-8"))
    for locale, messages in catalogs.items():
        messages.update(cone_locales[locale])
        for angle in ANCHOR_DEGREES:
            for field in WARP_FIELDS:
                messages[f"warp6.{field}.{angle}"] = f"{angle}° {messages[f'warp6.{field}']}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for stage_id, slug in DCTL_STAGES.items():
        stage = stage_id.removesuffix("_new")
        controls = [control for control in spec if stage in control["stages"]]
        if stage == "warp6":
            controls = [*warp6_controls(), *controls]
        numerical = numerical_source(args.source_dir, args.color_source, [stage], overlay=True)
        body = "/* PG_NUMERICAL_BEGIN */\n" + numerical + "/* PG_NUMERICAL_END */\n" + entry_point(stage)
        for locale, messages in catalogs.items():
            suffix = "" if locale == "en" else "-" + locale.replace("_", "-")
            output = args.output_dir / f"Perceptual-Grade-{slug}{suffix}.dctl"
            output.write_text(ui_header(stage, slug, version, controls, messages) + body, encoding="utf-8")


if __name__ == "__main__":
    main()
