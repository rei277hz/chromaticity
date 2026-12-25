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
HEADERS = ("common", "linear", "chart", "warp", "tone", "plot", "appearance", "output", "grade")
MODES = ("PG_OPEN_FORWARD", "PG_OPEN_INVERSE", "PG_FORWARD_AP1", "PG_FORWARD_REC2020", "PG_FORWARD_REC709")
PLOT_MODES = ("PG_PLOT_OFF", "PG_PLOT_TONE_CURVE", "PG_PLOT_WARP_DIAGRAM")
PLOT_PLACEMENTS = ("PG_PLOT_TOP_LEFT", "PG_PLOT_TOP_RIGHT", "PG_PLOT_BOTTOM_LEFT",
                   "PG_PLOT_BOTTOM_RIGHT", "PG_PLOT_FULL_SCREEN")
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
    for name, options, default in (("mode", MODES, 0), ("plot_mode", PLOT_MODES, 0),
                                   ("plot_placement", PLOT_PLACEMENTS, 1)):
        labels = ", ".join(messages[key] for key in options)
        args = f"{default}, {{{', '.join(options)}}}, {{{labels}}}"
        yield name, "DCTLUI_COMBO_BOX", args, *messages[name]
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


def chart_matrix_source():
    """Bake normalized CAT16 matrices for the fixed D65 chart conversion."""
    white = linear.xyz(linear.D65)
    cat = linear.CAT16
    scales = linear.mv(cat, white)
    to_cones = tuple(tuple(value / scale for value in row)
                     for row, scale in zip(cat, scales, strict=True))
    to_xyz = linear.mm(linear.inverse(cat), tuple(tuple(scales[i] if i == j else 0.
                                                         for j in range(3))
                                                  for i in range(3)))
    return "\n".join((
        f"__DEVICE__ ColorMat pg_fast_xyz_to_cones() {{ return {matrix_literal(to_cones)}; }}",
        f"__DEVICE__ ColorMat pg_fast_cones_to_xyz() {{ return {matrix_literal(to_xyz)}; }}",
    )) + "\n"


def entry_point():
    tints = ",\n            ".join(
        f"make_float3(ui_toning_{level}_a, ui_toning_{level}_b, 0.0f)"
        for level in spec.TONING_NAMES)
    anchors = ",\n            ".join(
        "{" + ", ".join("ui_" + spec.warp_name(field, i) for field in spec.WARP_FIELDS) + "}"
        for i in range(len(spec.HUES)))
    return f"""{TRANSFORM_DECLARATION}
    PGSettings s = {{
        ui_mode, ui_plot_mode, ui_plot_placement,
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


def plot_labels():
    """Pack the chart's static text for GPU backends without string support."""
    # Five columns per glyph, with the top pixel in bit zero.
    glyphs = {
        " ": "0000000000", ".": "0060600000", "+": "08083e0808", "-": "0808080808",
        "0": "3e5149453e", "1": "00427f4000", "2": "4261514946", "3": "2141454b31",
        "4": "1814127f10", "5": "2745454539", "6": "3c4a494930", "7": "0171090503",
        "8": "3649494936", "9": "064949291e",
        "A": "7e1111117e", "B": "7f49494936", "C": "3e41414122", "D": "7f4141221c",
        "E": "7f49494941", "F": "7f09090901", "G": "3e4141493a", "H": "7f0808087f",
        "I": "00417f4100", "J": "2040413f01", "K": "7f08142241", "L": "7f40404040",
        "M": "7f020c027f", "N": "7f0408107f", "O": "3e4141413e", "P": "7f09090906",
        "Q": "3e4151215e", "R": "7f09192946", "S": "4649494931", "T": "01017f0101",
        "U": "3f4040403f", "V": "1f2040201f", "W": "7f2018207f", "X": "6314081463",
        "Y": "0304780403", "Z": "6151494543",
    }
    labels = {
        "TITLE": "TONE CURVE", "WARP_TITLE": "WARP DIAGRAM",
        "INPUT": "INPUT LIGHTNESS", "OUTPUT": "OUTPUT LIGHTNESS",
        "SDR": "SDR", "HDR": "HDR", "ZERO": "0", "ONE": "1", "PEAK": f"{spec.TONE_J[-1]/100:.2f}",
        "CURVE": "SPLINE", "IDENTITY": "IDENTITY", "BLACK": "BLACK LEVEL",
        "SHADOWS": "SHADOWS", "MIDTONES": "MIDTONES", "WHITE": "WHITE", "HIGHLIGHTS": "HIGHLIGHTS",
        "TICK_02": "0.2", "TICK_04": "0.4", "TICK_06": "0.6", "TICK_08": "0.8",
        "TICK_12": "1.2", "TICK_14": "1.4", "TICK_16": "1.6",
        "PLUS_A": "+A", "MINUS_A": "-A", "PLUS_B": "+B", "MINUS_B": "-B",
        "ANCHOR": "ANCHOR", "MIDPOINT": "MIDPOINT", "REFERENCE": "REFERENCE",
        "WARN_HUE": "HUE", "WARN_TONE": "TONE", "CONTROL_WARNING": "TONING",
        "TANGENT": "TANGENT", "CONTRAST": "CONTRAST", "FOLLOW": "FOLLOW", "LIFT": "LIFT",
        "RED_EV": "RED EV", "YELLOW_EV": "YELLOW EV", "GREEN_EV": "GREEN EV",
        "CYAN_EV": "CYAN EV", "BLUE_EV": "BLUE EV", "MAGENTA_EV": "MAGENTA EV",
        "PROTECTION": "PROTECTION",
    }
    lines, data = [], []
    for key, label in labels.items():
        lines.append(f"#define PG_LABEL_{key} {len(data)}")
        data.append(len(label))
        for char in label:
            columns = bytes.fromhex(glyphs[char])
            data.extend((int.from_bytes(columns[:3], "little"), int.from_bytes(columns[3:], "little")))
    lines.append(f"__CONSTANT__ int pg_plot_font[{len(data)}] = {{")
    rows = ["    " + ", ".join(map(str, data[start:start+12])) for start in range(0, len(data), 12)]
    lines.extend((",\n".join(rows), "};"))
    return "\n".join(lines)


def numerical_source(source_dir, color_source, values, *, matrix_chart_variant=False):
    macros = "".join(f"#define PG_{name} {number(value)}\n" for name, value in values.items())
    # Resolve owns the combo enum names. Use distinct integer indices in the standalone helpers.
    for options in (PLOT_MODES, PLOT_PLACEMENTS):
        macros += "".join(f"#define {key}_INDEX {i}\n" for i, key in enumerate(options))
    headers = [(source_dir / (name + ".dctlh")).read_text(encoding="utf-8") for name in HEADERS]
    headers.insert(3, (source_dir / ("chart_matrix.dctlh" if matrix_chart_variant
                                    else "chart_direct.dctlh")).read_text(encoding="utf-8"))
    matrix_source = chart_matrix_source() if matrix_chart_variant else ""
    return "\n".join([color_source.read_text(encoding="utf-8"), white_guard_source(),
                      output_gamut_source(), macros, plot_labels(), matrix_source, *headers])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("output-dir", "source-dir", "color-source", "metadata"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--matrix-chart-variant", action="store_true")
    args = parser.parse_args()
    version = tomllib.loads(args.metadata.read_text())["version"]
    locales = json.loads((args.source_dir / "cone-locales.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    values = constants()
    numerical = numerical_source(args.source_dir, args.color_source, values,
                                 matrix_chart_variant=args.matrix_chart_variant)
    body = "/* PG_NUMERICAL_BEGIN */\n" + numerical + "\n/* PG_NUMERICAL_END */\n" + entry_point()
    for locale, suffix in (("en", ""), ("zh_HANS", "-zh-HANS")):
        header = ui_header(version, controls(locales[locale]))
        output = args.output_dir / f"Perceptual-Grade{suffix}.dctl"
        output.write_text(header + body, encoding="utf-8")


if __name__ == "__main__":
    main()
