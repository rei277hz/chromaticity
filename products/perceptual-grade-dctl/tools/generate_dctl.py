"""Emit one standalone grade per Resolve interface language."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import tomllib

from color_tools.color_core import linear
from color_tools.perceptual_grade_lut_fit import pg01_linear, pg013_spec as spec


# Resolve expects the complete entry-point declaration on one physical line.
TRANSFORM_DECLARATION = ("__DEVICE__ float3 transform(int p_Width,int p_Height,int p_X,int p_Y,"
                         "float p_R,float p_G,float p_B) {")
MODES = ("PG_OPEN_FORWARD", "PG_OPEN_INVERSE", "PG_FORWARD_AP1", "PG_FORWARD_REC2020", "PG_FORWARD_REC709")
BADGES = ("🟥", "🟨", "🟩", "🧊", "🟦", "🟪")
TONE_INPUTS = ("toe_lift_ev", "input_midtones_ev", "input_highlights_ev")


def number(value, digits=12):
    literal = format(value, f".{digits}g")
    if "e" in literal:
        literal = format(Decimal(literal), "f")
    if "." not in literal:
        literal += ".0"
    return literal + "f"


def constants():
    values = {k: getattr(spec, k) for k in (
        "FL", "WHITE_RESPONSE", "GAMMA", "OPPONENT_GAIN", "REFERENCE", "MAX_BLACK", "SATURATION_PIVOT",
        "MIN_HUE_GAP", "MIN_TONE_GAP", "BLACK_START", "BLACK_ENDPOINT", "REGIONAL_PEAK",
        "DENSITY_MIN", "DENSITY_MAX", "WARP_HK")}
    values.update(MAX_COMPRESSION_KNEE=spec.KNEE_MAX, TINT3_J=spec.TONING_J[2], TINT5_J=spec.TONING_J[4])
    values["REGIONAL_MIN"], values["REGIONAL_MAX"] = spec.LIMITS["shadow_saturation"]
    values.update({f"SAT{i}": value for i, value in enumerate(spec.SATURATION[:-1], 1)})
    values["MIN_PROTECTION"], values["MAX_PROTECTION"] = spec.LIMITS["warp_neutral_protection"]
    values["WARP_EV"] = spec.WARP_FIELDS["exposure_stops"][1]
    keys = ("SHADOW", "MID", "HIGH")
    for name, key, j, nits in zip(TONE_INPUTS, keys, spec.TONE_J, spec.TONE_NITS, strict=True):
        values[key + "_J"] = j
        values[key + "_NITS"] = nits
        values["MIN_" + key + "_EV"], values["MAX_" + key + "_EV"] = spec.LIMITS[name]
    values["TINT1_J"], values["TINT2_J"] = spec.TONING_J[:2]
    return values


def picker(messages, name, options):
    labels = ", ".join(messages[key] for key in options)
    args = f"0, {{{', '.join(options)}}}, {{{labels}}}"
    return name, "DCTLUI_COMBO_BOX", args, *messages[name]


def controls(messages):
    """Resolve owns the presentation. Physical values come from the evaluator."""
    yield picker(messages, "mode", MODES)
    text = dict(messages)
    for key, nits in zip(TONE_INPUTS, spec.TONE_NITS, strict=True):
        label, tip = messages[key]
        text[key] = label, tip.format(nits=f"{nits:.6g}")
    for key, value in (("merged_black_level", spec.BLACK_ENDPOINT), ("saturation_contrast", spec.SATURATION_PIVOT)):
        label, tip = messages[key]
        text[key] = label, tip.format(value=value, start=spec.BLACK_START)
    for level, nits in zip(spec.TONING_NAMES, spec.TONING_NITS, strict=True):
        for axis in "ab":
            label = messages["toning_label"].format(level=messages["toning"][level], axis=axis)
            tip = messages["toning_tip"].format(nits=f"{nits:.6g}", axis=axis)
            text[f"toning_{level}_{axis}"] = (label, tip)
    colors = messages["colors"]
    for i, hue in enumerate(spec.HUES):
        for field in spec.WARP_FIELDS:
            pattern, tip = messages[field]
            label = pattern.format(color=colors[hue], next=colors[spec.HUES[(i+1) % 6]])
            if not field.startswith("midpoint_"):
                label = BADGES[i] + " " + label
            text[spec.warp_name(field, i)] = label, tip
    # Reorder only the UI declarations. The transform still packs controls by name.
    sliders = {c["name"]: c for c in spec.controls()}
    tone = iter(spec.TONE_SLIDER_ORDER)
    for key in sliders:
        name = next(tone) if key in spec.TONE_SLIDER_ORDER else key
        control = sliders[name]
        args = ", ".join(number(control[k]) for k in ("default", "min", "max", "step"))
        yield name, "DCTLUI_SLIDER_FLOAT", args, *text[name]
    for name in ("clip_negative", "tone_curve_overlay"):
        yield name, "DCTLUI_CHECK_BOX", "0", *text[name]


def ui_header(version, model, items):
    lines = [f"// Perceptual Grade {version} | {model} | Linear XYZ D65 in and out, reference white 203 nits."]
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
    vertices = pg01_linear.WHITE_POLYGON
    lines = ["__DEVICE__ float3 pg_source_vertex(int index) {"]
    for i, (x, y) in enumerate(vertices):
        lines.append(f"    if (index == {i}) return make_float3({number(x)}, {number(y)}, 0.0f);")
    lines.extend(["    return make_float3(0.3127f, 0.329f, 0.0f);", "}"])
    conditions = [f"({number(a)}*x + {number(b)}*y + {number(c)} >= 0.0f)"
                  for a, b, c in pg01_linear.WHITE_PLANES]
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


def vector_literal(values):
    return "make_float3(" + ", ".join(map(number, values)) + ")"


def matrix_literal(matrix):
    return "color_mat(" + ", ".join(map(vector_literal, matrix)) + ")"


def chart_source():
    """Bake the adapted signed JMh basis and the FP32 dot-product residuals."""
    import numpy as np

    matrix = np.asarray(spec.XYZ_D65_TO_CONES)
    residual = matrix - matrix.astype(np.float32)
    x, y = zip(*spec.AB_TO_RESPONSE, strict=True)
    return "\n".join((
        f"#define PG_XYZ_TO_CONES {matrix_literal(matrix)}",
        f"#define PG_CONE_RESIDUAL {matrix_literal(residual)}",
        f"#define PG_CONES_TO_XYZ {matrix_literal(spec.CONES_TO_XYZ_D65)}",
        f"#define PG_A_RESPONSE {vector_literal(x)}",
        f"#define PG_B_RESPONSE {vector_literal(y)}",
    )) + "\n"


def linear_axis_source():
    """Bake the two unit-Y references and their Cb/Cr quarter turns in XYZ."""
    lines = []
    for color, (axis, turn) in zip(("RED", "BLUE"), spec.linear_axes(linear), strict=True):
        lines.append(f"#define PG_{color}_AXIS {vector_literal(axis)}")
        lines.append(f"#define PG_{color}_TURN {vector_literal(turn)}")
    return "\n".join(lines) + "\n"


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
                      f"        result.to_xyz = {matrix_literal(linear.inverse(to_rgb))};"))
        lines.append("    }")
    lines.extend(("    return result;", "}"))
    return "\n".join(lines) + "\n"


def entry_point():
    tints = ",\n            ".join(
        f"make_float3(ui_toning_{level}_a, ui_toning_{level}_b, 0.0f)"
        for level in spec.TONING_NAMES)
    anchors = ",\n            ".join(
        "{" + ", ".join("ui_" + spec.warp_name(field, i) for field in spec.WARP_FIELDS) + "}"
        for i in range(len(spec.HUES)))
    # Resolve identifies RGB transforms by the final return expression.
    return f"""{TRANSFORM_DECLARATION}
    PGSettings s = {{
        ui_mode,
        ui_exposure, ui_source_x, ui_source_y,
        ui_cr_balance, ui_yb_balance, ui_cr_spread, ui_yb_spread, ui_cr_heading, ui_yb_heading,
        make_float3(ui_toe_lift_ev, ui_input_midtones_ev, ui_input_highlights_ev),
        ui_midtone_contrast, ui_white_contrast, ui_merged_black_level,
        {{
            {tints}
        }},
        ui_saturation_contrast, ui_saturation_stops, ui_shadow_saturation, ui_highlight_saturation,
        {{
            {anchors}
        }},
        ui_warp_neutral_protection,
        pg_shoulder(ui_compression_strength, ui_compression_knee),
        ui_compression_density, ui_clip_negative
    }};
    PGGradeResult result = pg_grade(make_float3(p_R, p_G, p_B), s);
    float3 output = result.xyz;
    if (!result.valid)
        output = pg_error_color();
    else if (ui_tone_curve_overlay)
        output = pg_tone_overlay(output, s, p_Width, p_Height, p_X, p_Y);
    return make_float3(output.x, output.y, output.z);
}}
"""


def cone_source(path):
    """Embed the same FP32 primary angles and inverse capacities used by LUT-fit."""
    import numpy as np

    table = np.load(path, allow_pickle=False)
    if (table.dtype != np.float32 or table.ndim != 3 or table.shape[0] != 3
            or table.shape[1] != 33 or table.shape[2] < 6 or table.shape[2] % 3
            or table.nbytes >= 48 * 1024 or not np.isfinite(table).all()):
        raise ValueError("Invalid PG cone table")
    _, rows, width = table.shape
    values = table.ravel()
    lines = []
    # Nine significant decimal digits round-trip every float32 coefficient.
    for start in range(0, len(values), 8):
        lines.append("    " + ", ".join(number(x, 9) for x in values[start:start+8]))
    return (f"#define PG_CONE_ROWS {rows}\n#define PG_CONE_WIDTH {width}\n"
            f"#define PG_CONE_SECTOR {width // 3 - 1}\n"
            f"__CONSTANT__ float pg_cone_table[{len(values)}] = {{\n"
            + ",\n".join(lines) + "\n};\n")


def numerical_source(source, color_source, cone_table):
    macros = "".join(f"#define PG_{name} {number(value)}\n" for name, value in constants().items())
    headers = [color_source.read_text(encoding="utf-8"), white_guard_source(),
               output_gamut_source(), macros, linear_axis_source(), chart_source(), cone_source(cone_table)]
    for name in ("common", "settings", "linear", "chart", "signed_cones", "chart_direct",
                 "warp", "tone", "appearance", "capacity", "output", "grade"):
        headers.append((source / (name + ".dctlh")).read_text(encoding="utf-8"))
    return "\n".join(headers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("output-dir", "source-dir", "color-source", "metadata", "cone-table"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    version = tomllib.loads(args.metadata.read_text())["version"]
    locales = json.loads((args.source_dir / "cone-locales.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    numerical = numerical_source(args.source_dir, args.color_source, args.cone_table)
    body = "/* PG_NUMERICAL_BEGIN */\n" + numerical + "\n/* PG_NUMERICAL_END */\n"
    body += f"#define PG_OVERLAY_MAX_J {number(spec.TONE_J[-1])}\n"
    body += (args.source_dir / "tone_overlay.dctlh").read_text(encoding="utf-8") + "\n"
    body += entry_point()
    for locale, suffix in (("en", ""), ("zh_HANS", "-zh-HANS")):
        header = ui_header(version, spec.MODEL, controls(locales[locale]))
        output = args.output_dir / f"Perceptual-Grade{suffix}.dctl"
        output.write_text(header + body, encoding="utf-8")


if __name__ == "__main__":
    main()
