"""Emit one standalone A02 grade per Resolve interface language."""
import argparse
import json
from pathlib import Path
import tomllib

from color_tools.color_core import linear
from color_tools.perceptual_grade_lut_fit import a02_linear, a02_spec as spec


# Resolve expects the complete entry-point declaration on one physical line.
TRANSFORM_DECLARATION = ("__DEVICE__ float3 transform(int p_Width,int p_Height,int p_X,int p_Y,"
                         "float p_R,float p_G,float p_B) {")
HEADERS = ("common", "linear", "chart", "warp", "tone", "appearance", "output", "grade")
MODES = ("PG_OPEN_FORWARD", "PG_OPEN_INVERSE", "PG_FORWARD_AP1", "PG_FORWARD_REC2020", "PG_FORWARD_REC709")
BADGES = ("🟥", "🟨", "🟩", "🧊", "🟦", "🟪")
TONE_KEYS = {"shadows": "SHADOW", "midtones": "MID", "highlights": "HIGH"}


def number(value):
    literal = format(value, ".12g")
    if "." not in literal and "e" not in literal:
        literal += ".0"
    return literal + "f"


def constants():
    values = {k: getattr(spec, k) for k in (
        "FL", "AW", "GAMMA", "HK", "REFERENCE", "TRANSITION", "MAX_BLACK", "MAX_STRENGTH",
        "PIVOT", "MAX_SLOPE_KNEE", "MIN_HUE_GAP")}
    for (name, key), j in zip(TONE_KEYS.items(), spec.TONE_J, strict=True):
        values[key + "_J"] = j
        values[key + "_NITS"] = spec.DESTINATIONS[name]
        values["MIN_" + key + "_EV"], values["MAX_" + key + "_EV"] = spec.LIMITS[f"input_{name}_ev"]
    values["TINT1_J"], values["TINT2_J"] = spec.TONING_J[:2]
    return values


def controls(messages):
    """Resolve owns the presentation. Physical values come from the evaluator."""
    choices = ", ".join(messages[key] for key in MODES)
    yield "mode", "DCTLUI_COMBO_BOX", f"0, {{{', '.join(MODES)}}}, {{{choices}}}", *messages["mode"]
    text = dict(messages)
    for level, nits in zip(spec.TONING_NAMES, spec.TONING_NITS, strict=True):
        for axis in "ab":
            label = messages["toning_label"].format(level=messages["toning"][level], axis=axis)
            tip = messages["toning_tip"].format(nits=f"{nits:.6g}", axis=axis)
            text[f"toning_{level}_{axis}"] = (label, tip)
    colors = messages["colors"]
    for i, hue in enumerate(spec.HUES):
        for field in spec.WARP_FIELDS:
            pattern, tip = messages[field]
            label = BADGES[i] + " " + pattern.format(color=colors[hue], next=colors[spec.HUES[(i+1) % 6]])
            text[spec.warp_name(field, i)] = label, tip
    for control in spec.controls():
        name = control["name"]
        if control["stage"] == "Output":
            yield name, "DCTLUI_VALUE_BOX", number(control["default"]), *text[name]
        else:
            args = ", ".join(number(control[k]) for k in ("default", "min", "max", "step"))
            yield name, "DCTLUI_SLIDER_FLOAT", args, *text[name]


def ui_header(version, items):
    lines = [f"// Perceptual Grade {version} | A02 | Linear XYZ D65 in and out, reference white 203 nits."]
    names, labels, tooltips = set(), set(), []
    counts = {}
    for name, kind, args, label, tip in items:
        if name in names or label in labels or any(c in label for c in "(),\n"):
            raise ValueError(f"Duplicate or invalid Resolve control {name} / {label}")
        names.add(name)
        labels.add(label)
        counts[kind] = counts.get(kind, 0) + 1
        if counts[kind] > 64:
            raise ValueError(f"Resolve supports up to 64 controls of type {kind}")
        lines.append(f"DEFINE_UI_PARAMS(ui_{name}, {label}, {kind}, {args})")
        # Resolve reads UTF-8 directly, including the localized labels and Warp badges.
        tooltips.append(f"DEFINE_UI_TOOLTIP({label}, {json.dumps(tip, ensure_ascii=False)})")
    return "\n".join(lines + tooltips) + "\n"


def white_guard_source():
    """Project a custom white point onto the shared admissible CAT16 polygon."""
    vertices = a02_linear.WHITE_POLYGON
    lines = ["__DEVICE__ float3 pg_source_vertex(int index) {"]
    for i, (x, y) in enumerate(vertices):
        lines.append(f"    if (index == {i}) return make_float3({number(x)}, {number(y)}, 0.0f);")
    lines.extend(["    return make_float3(0.3127f, 0.329f, 0.0f);", "}"])
    conditions = [f"({number(a)}*x + {number(b)}*y + {number(c)} >= 0.0f)"
                  for a, b, c in a02_linear.WHITE_PLANES]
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


def matrix_literal(matrix):
    def vector(values):
        return "make_float3(" + ", ".join(map(number, values)) + ")"

    return "color_mat(" + ", ".join(map(vector, matrix)) + ")"


def output_gamut_source():
    """Bake both directions of the adapted XYZ D65 to scene RGB transform."""
    lines = ["typedef struct { ColorMat to_rgb; ColorMat to_xyz; } PGOutputGamut;",
             "__DEVICE__ PGOutputGamut pg_output_gamut(int gamut) {", "    PGOutputGamut result;"]
    # The three limited modes follow the two open modes in the picker.
    for index, space in enumerate(("ACEScg", "Linear Rec.2020", "Linear Rec.709")):
        to_white = linear.bradford(linear.D65, linear.SPACES[space][1])
        to_rgb = linear.mm(linear.xyz_to_rgb(space), to_white)
        branch = ("if (gamut == 0)", "else if (gamut == 1)", "else")[index]
        lines.extend((f"    {branch} {{", f"        result.to_rgb = {matrix_literal(to_rgb)};",
                      f"        result.to_xyz = {matrix_literal(linear.inverse(to_rgb))};", "    }"))
    lines.extend(("    return result;", "}"))
    return "\n".join(lines) + "\n"


def chart_power_source(name, exponent):
    """Interpolate the fractional power on fourth-power-spaced knots."""
    first, last, maximum = 16, 256, 4.
    # Evaluate the integer power directly and tabulate the smaller remainder.
    whole = round(exponent)
    knots = [maximum * (i / last)**4 for i in range(first, last + 1)]
    values = [number(x**(exponent - whole)) for x in knots]
    rows = ",\n    ".join(", ".join(values[i:i + 6]) for i in range(0, len(values), 6))
    table = "PG_POW_" + name.upper()
    return f"""__CONSTANT__ float {table}[{len(values)}] = {{
    {rows}
}};
__DEVICE__ float pg_pow_{name}(float x) {{
    if (!(x >= {number(knots[0])} && x <= {number(maximum)}))
        return x == 0.0f ? 0.0f : _powf(x, {number(exponent)});
    float t = _sqrtf(_sqrtf(x)) * {number(last / maximum**.25)} - {number(first)};
    int i = (int)_fminf(t, {number(len(values) - 2)});
    float a = {table}[i];
    return {"x * " * whole}_fmaf(t - (float)i, {table}[i + 1] - a, a);
}}
"""


def chart_source():
    """Normalize CAT16 to D65 once and bake both directions of the chart."""
    white = linear.mv(linear.CAT16, linear.xyz(linear.D65))
    cones = tuple(tuple(x / scale for x in row)
                  for row, scale in zip(linear.CAT16, white, strict=True))
    return "\n".join([
        f"__DEVICE__ ColorMat pg_xyz_to_cones() {{ return {matrix_literal(cones)}; }}",
        f"__DEVICE__ ColorMat pg_cones_to_xyz() {{ return {matrix_literal(linear.inverse(cones))}; }}",
        chart_power_source("response", .42),
        chart_power_source("lightness", spec.GAMMA),
        chart_power_source("expand", 50. / 21.),
        chart_power_source("neutral", 1. / spec.GAMMA),
    ])


def entry_point():
    tints = ",\n            ".join(
        f"make_float3(ui_toning_{level}_a, ui_toning_{level}_b, 0.0f)"
        for level in spec.TONING_NAMES)
    anchors = ",\n            ".join(
        "{" + ", ".join("ui_" + spec.warp_name(field, i) for field in spec.WARP_FIELDS) + "}"
        for i in range(len(spec.HUES)))
    return f"""{TRANSFORM_DECLARATION}
    PGSettings s = {{
        ui_mode,
        ui_exposure, ui_source_x, ui_source_y,
        ui_cr_balance, ui_yb_balance, ui_cr_spread, ui_yb_spread, ui_cr_heading, ui_yb_heading,
        make_float3(ui_input_shadows_ev, ui_input_midtones_ev, ui_input_highlights_ev),
        ui_tone_tangent_stops, ui_shadow_contrast, ui_color_follows_contrast, ui_merged_black_level,
        {{
            {tints}
        }},
        ui_saturation_contrast, ui_saturation_stops, ui_sqrt_chroma_compression_strength,
        ui_saturation_knee, ui_compression_slope,
        {{
            {anchors}
        }},
        ui_warp_neutral_protection,
        make_float3(ui_output_cyan_threshold, ui_output_magenta_threshold, ui_output_yellow_threshold),
        ui_output_shared_limit
    }};
    float3 output = pg_grade(make_float3(p_R, p_G, p_B), s, p_Width, p_Height, p_X, p_Y);
    return make_float3(output.x, output.y, output.z);
}}
"""


def numerical_source(source_dir, color_source, values):
    macros = "".join(f"#define PG_{name} {number(value)}\n" for name, value in values.items())
    headers = [(source_dir / (name + ".dctlh")).read_text(encoding="utf-8") for name in HEADERS]
    return "\n".join([color_source.read_text(encoding="utf-8"), white_guard_source(),
                      output_gamut_source(), macros, chart_source(), *headers])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("output-dir", "source-dir", "color-source", "metadata"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    version = tomllib.loads(args.metadata.read_text())["version"]
    locales = json.loads((args.source_dir / "cone-locales.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    values = constants()
    numerical = numerical_source(args.source_dir, args.color_source, values)
    body = "/* PG_NUMERICAL_BEGIN */\n" + numerical + "\n/* PG_NUMERICAL_END */\n" + entry_point()
    for locale, suffix in (("en", ""), ("zh_HANS", "-zh-HANS")):
        header = ui_header(version, controls(locales[locale]))
        output = args.output_dir / f"Perceptual-Grade{suffix}.dctl"
        output.write_text(header + body, encoding="utf-8")


if __name__ == "__main__":
    main()
