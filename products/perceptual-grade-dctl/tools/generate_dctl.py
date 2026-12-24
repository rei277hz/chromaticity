"""Emit one standalone A02 grade per Resolve interface language."""
import argparse
import json
import math
from pathlib import Path
import tomllib

from color_tools.perceptual_grade_core.model import linear
from color_tools.perceptual_grade_reference.appearance import encode_cones, response_constants
from color_tools.perceptual_grade_reference.responses import GAMMA


# Resolve expects the complete entry-point declaration on one physical line.
TRANSFORM_DECLARATION = ("__DEVICE__ float3 transform(int p_Width,int p_Height,int p_X,int p_Y,"
                         "float p_R,float p_G,float p_B) {")
HEADERS = ("common", "linear", "chart", "warp", "tone", "appearance", "output", "grade")
HUES = ("red", "yellow", "green", "cyan", "blue", "magenta")
BADGES = ("🟥", "🟨", "🟩", "🧊", "🟦", "🟪")
TONE_KEYS = {"shadows": "SHADOW", "midtones": "MID", "highlights": "HIGH"}
REFERENCE = 203.


def number(value):
    literal = format(value, ".12g")
    if "." not in literal and "e" not in literal:
        literal += ".0"
    return literal + "f"


def toning_nits(spec):
    sources = spec["source_nits"]
    return {
        "shadows": REFERENCE * 2.**-7,
        "low_midtones": REFERENCE * 2.**-3.5,
        "midtones": sources["midtones"]["destination"],
        "white": REFERENCE,
        "highlights": sources["highlights"]["destination"],
    }


def constants(spec):
    """Use the signed Grade reference to convert the fixed neutral nits to J_A."""
    fl, aw = response_constants(REFERENCE)

    def neutral(nits):
        return float(encode_cones([nits / REFERENCE] * 3, constants=(fl, aw)).ja)

    values = {"FL": fl, "AW": aw, "GAMMA": GAMMA}
    for name, key in TONE_KEYS.items():
        source = spec["source_nits"][name]
        nits = source["destination"]
        values[key + "_J"] = neutral(nits)
        for bound in ("min", "max"):
            values[f"{bound.upper()}_{key}_EV"] = math.log2(source[bound] / nits)
    levels = toning_nits(spec)
    values["TINT1_J"] = neutral(levels["shadows"])
    values["TINT2_J"] = neutral(levels["low_midtones"])
    values["MAX_BLACK"] = values["MID_J"] * (1. - math.sqrt(.1))
    values["MAX_STRENGTH"] = math.sqrt(8.)
    return values


def warp_names(spec):
    for i, hue in enumerate(HUES):
        other = HUES[(i + 1) % len(HUES)]
        names = {}
        for field in spec["warp"]:
            anchor = f"{hue}_{other}" if field.startswith("midpoint_") else hue
            names[field] = f"warp_{field}_{anchor}"
        yield hue, other, BADGES[i], names


def controls(spec, labels, messages, values):
    """Expand repeated control families in the same order as PGSettings."""
    def slider(name, limits, text):
        def parameter(key):
            value = limits[key]
            return number(values[value] if isinstance(value, str) else value)
        args = ", ".join(parameter(k) for k in ("default", "min", "max", "step"))
        return name, "DCTLUI_SLIDER_FLOAT", args, *text

    enums = ", ".join(spec["modes"])
    choices = ", ".join(messages[key] for key in spec["modes"])
    yield "mode", "DCTLUI_COMBO_BOX", f"0, {{{enums}}}, {{{choices}}}", *messages["mode"]
    for name, limits in spec["linear"].items():
        yield slider(name, limits, (labels[f"control.{name}.label"], messages[name]))
    for level, key in TONE_KEYS.items():
        name = f"input_{level}_ev"
        limits = dict(default=0, min=f"MIN_{key}_EV", max=f"MAX_{key}_EV", step=.01)
        yield slider(name, limits, messages[name])
    for name, limits in spec["tone"].items():
        yield slider(name, limits, messages[name])

    for level, nits in toning_nits(spec).items():
        for axis in "ab":
            label = messages["toning_label"].format(level=messages["toning"][level], axis=axis)
            tip = messages["toning_tip"].format(nits=f"{nits:.6g}", axis=axis)
            yield slider(f"toning_{level}_{axis}", spec["toning"], (label, tip))

    for name, limits in spec["appearance"].items():
        yield slider(name, limits, messages[name])
    colors = messages["colors"]
    for hue, other, badge, names in warp_names(spec):
        for field, name in names.items():
            pattern, tip = messages[field]
            label = badge + " " + pattern.format(color=colors[hue], next=colors[other])
            yield slider(name, spec["warp"][field], (label, tip))
    yield slider("warp_neutral_protection", spec["warp_neutral_protection"], messages["warp_neutral_protection"])
    for name, default in spec["output"].items():
        yield name, "DCTLUI_VALUE_BOX", number(default), *messages[name]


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
    # The three limited modes follow the two open modes in the picker.
    for index, space in enumerate(("ACEScg", "Linear Rec.2020", "Linear Rec.709")):
        to_white = linear.bradford(linear.D65, linear.white(space))
        to_rgb = linear.mm(linear.xyz_to_rgb(space), to_white)
        branch = ("if (gamut == 0)", "else if (gamut == 1)", "else")[index]
        lines.extend((f"    {branch} {{", f"        result.to_rgb = {matrix_literal(to_rgb)};",
                      f"        result.to_xyz = {matrix_literal(linear.inverse(to_rgb))};", "    }"))
    lines.extend(("    return result;", "}"))
    return "\n".join(lines) + "\n"


def entry_point(spec):
    tints = ",\n            ".join(
        f"make_float3(ui_toning_{level}_a, ui_toning_{level}_b, 0.0f)"
        for level in toning_nits(spec))
    anchors = ",\n            ".join(
        "{" + ", ".join("ui_" + name for name in names.values()) + "}"
        for _, _, _, names in warp_names(spec))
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
                      output_gamut_source(), macros, *headers])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("output-dir", "source-dir", "color-source", "metadata", "catalog-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    version = tomllib.loads(args.metadata.read_text())["version"]
    spec = json.loads((args.source_dir / "ui-spec.json").read_text(encoding="utf-8"))
    locales = json.loads((args.source_dir / "cone-locales.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    values = constants(spec)
    numerical = numerical_source(args.source_dir, args.color_source, values)
    body = "/* PG_NUMERICAL_BEGIN */\n" + numerical + "\n/* PG_NUMERICAL_END */\n" + entry_point(spec)
    for locale, suffix in (("en", ""), ("zh_HANS", "-zh-HANS")):
        labels = json.loads((args.catalog_dir / (locale + ".json")).read_text(encoding="utf-8"))
        header = ui_header(version, controls(spec, labels, locales[locale], values))
        output = args.output_dir / f"Perceptual-Grade{suffix}.dctl"
        output.write_text(header + body, encoding="utf-8")


if __name__ == "__main__":
    main()
