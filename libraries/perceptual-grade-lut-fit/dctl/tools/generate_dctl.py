"""Emit one standalone grade per Resolve interface language."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import tomllib

from color_tools.color_core import linear
from color_tools.perceptual_grade_lut_fit import a02_linear, a02_spec, b22_spec
from pg_dctl_tools import b15_spec


# Resolve expects the complete entry-point declaration on one physical line.
TRANSFORM_DECLARATION = ("__DEVICE__ float3 transform(int p_Width,int p_Height,int p_X,int p_Y,"
                         "float p_R,float p_G,float p_B) {")
HEADERS = ("common", "settings", "linear", "chart", "warp", "tone", "appearance", "output", "grade")
MODES = ("PG_OPEN_FORWARD", "PG_OPEN_INVERSE", "PG_FORWARD_AP1", "PG_FORWARD_REC2020", "PG_FORWARD_REC709")
DENSITY_PATHS = ("PG_ORIGINAL_LIGHTNESS", "PG_SHARED_PATH")
COMPRESSION_MODELS = ("PG_SHOULDER_A", "PG_SHOULDER_B", "PG_SHOULDER_C", "PG_SHOULDER_D")
B18_MODELS = ("PG_B16_ORIGINAL", "PG_POWER", "PG_PIVOT_SHAPE", "PG_TAIL", "PG_FULL_STRENGTH", "PG_BYPASS")
BADGES = ("🟥", "🟨", "🟩", "🧊", "🟦", "🟪")


def number(value, digits=12):
    literal = format(value, f".{digits}g")
    if "e" in literal:
        literal = format(Decimal(literal), "f")
    if "." not in literal:
        literal += ".0"
    return literal + "f"


def constants(spec):
    values = {k: getattr(spec, k) for k in (
        "FL", "AW", "GAMMA", "HK", "REFERENCE", "MAX_BLACK", "PIVOT", "MIN_HUE_GAP")}
    if spec is not a02_spec:
        values.update(DENSITY_ANCHOR=b15_spec.DENSITY_ANCHOR, BLACK_ENDPOINT=spec.BLACK_ENDPOINT,
                      REGIONAL_PEAK=spec.REGIONAL_PEAK,
                      MAX_COMPRESSION_KNEE=spec.LIMITS["compression_knee"][1],
                      TINT3_J=spec.TONING_J[2], TINT5_J=spec.TONING_J[4])
        values.update({f"SAT{i}": value for i, value in enumerate(spec.SATURATION[:-1], 1)})
    else:
        values.update(TRANSITION=spec.TRANSITION, MAX_STRENGTH=spec.MAX_STRENGTH,
                      MAX_SLOPE_KNEE=spec.MAX_SLOPE_KNEE)
    values["MIN_PROTECTION"], values["MAX_PROTECTION"] = spec.LIMITS["warp_neutral_protection"]
    values["WARP_EV"] = spec.WARP_FIELDS["exposure_stops"][1]
    keys = ("SHADOW", "MID", "HIGH")
    for name, key, j in zip(spec.DESTINATIONS, keys, spec.TONE_J, strict=True):
        values[key + "_J"] = j
        values[key + "_NITS"] = spec.DESTINATIONS[name]
        values["MIN_" + key + "_EV"], values["MAX_" + key + "_EV"] = spec.LIMITS[f"input_{name}_ev"]
    values["TINT1_J"], values["TINT2_J"] = spec.TONING_J[:2]
    return values


def picker(messages, name, options):
    labels = ", ".join(messages[key] for key in options)
    args = f"0, {{{', '.join(options)}}}, {{{labels}}}"
    return name, "DCTLUI_COMBO_BOX", args, *messages[name]


def controls(messages, spec, design, density_bounds=None):
    """Resolve owns the presentation. Physical values come from the evaluator."""
    yield picker(messages, "mode", MODES)
    text = dict(messages)
    if spec is not a02_spec:
        for level, nits in spec.DESTINATIONS.items():
            key = "input_" + level + "_ev"
            label, tip = messages[key]
            text[key] = label, tip.format(nits=f"{nits:.6g}")
        for key, value in (("merged_black_level", spec.BLACK_ENDPOINT), ("saturation_contrast", spec.PIVOT)):
            label, tip = messages[key]
            text[key] = label, tip.format(value=value)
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
    items = spec.controls() if spec is a02_spec else spec.controls(design)
    for control in items:
        name = control["name"]
        if name == "compression_density" and density_bounds:
            control = dict(control, min=density_bounds[0], max=density_bounds[1])
        if design == "b18" and name == "compression_strength":
            yield picker(messages, "compression_model", B18_MODELS)
        if name in ("enable_compression", "clip_negative"):
            if name == "clip_negative" and design in ("b16", "b17"):
                yield picker(messages, "density_path", DENSITY_PATHS)
            yield name, "DCTLUI_CHECK_BOX", str(control["default"]), *text[name]
            if name == "enable_compression":
                yield picker(messages, "compression_model", COMPRESSION_MODELS)
        elif spec is a02_spec and control["stage"] == "Output":
            yield name, "DCTLUI_VALUE_BOX", number(control["default"]), *text[name]
        else:
            args = ", ".join(number(control[k]) for k in ("default", "min", "max", "step"))
            yield name, "DCTLUI_SLIDER_FLOAT", args, *text[name]
    if spec is not a02_spec:
        yield "tone_curve_overlay", "DCTLUI_CHECK_BOX", "0", *text["tone_curve_overlay"]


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


def output_gamut_source(*, split=False):
    """Bake both directions of the adapted XYZ D65 to scene RGB transform."""

    extra = " ColorMat rgb_error;" if split else ""
    lines = ["typedef struct { ColorMat to_rgb; ColorMat to_xyz;" + extra + " } PGOutputGamut;",
             "__DEVICE__ PGOutputGamut pg_output_gamut(int gamut) {", "    PGOutputGamut result;"]
    # The three limited modes follow the two open modes in the picker.
    for index, space in enumerate(("ACEScg", "Linear Rec.2020", "Linear Rec.709")):
        to_white = linear.bradford(linear.D65, linear.SPACES[space][1])
        to_rgb = linear.mm(linear.xyz_to_rgb(space), to_white)
        branch = ("if (gamut == 0)", "else if (gamut == 1)", "else")[index]
        lines.extend((f"    {branch} {{", f"        result.to_rgb = {matrix_literal(to_rgb)};",
                      f"        result.to_xyz = {matrix_literal(linear.inverse(to_rgb))};"))
        if split:
            import numpy as np

            residual = np.asarray(to_rgb) - np.asarray(to_rgb, dtype=np.float32)
            lines.append(f"        result.rgb_error = {matrix_literal(residual)};")
        lines.append("    }")
    lines.extend(("    return result;", "}"))
    return "\n".join(lines) + "\n"


def chart_matrices():
    """Bake normalized CAT16 matrices for the fixed D65 chart conversion."""
    white = linear.xyz(linear.D65)
    cat = linear.CAT16
    scales = linear.mv(cat, white)
    to_cones = tuple(tuple(value / scale for value in row)
                     for row, scale in zip(cat, scales, strict=True))
    to_xyz = linear.mm(linear.inverse(cat), tuple(tuple(scales[i] if i == j else 0.
                                                         for j in range(3))
                                                  for i in range(3)))
    return to_cones, to_xyz


def chart_matrix_source():
    to_cones, to_xyz = chart_matrices()
    return "\n".join((
        f"__DEVICE__ ColorMat pg_fast_xyz_to_cones() {{ return {matrix_literal(to_cones)}; }}",
        f"__DEVICE__ ColorMat pg_fast_cones_to_xyz() {{ return {matrix_literal(to_xyz)}; }}",
    )) + "\n"


def entry_point(spec, design):
    tints = ",\n            ".join(
        f"make_float3(ui_toning_{level}_a, ui_toning_{level}_b, 0.0f)"
        for level in spec.TONING_NAMES)
    anchors = ",\n            ".join(
        "{" + ", ".join("ui_" + spec.warp_name(field, i) for field in spec.WARP_FIELDS) + "}"
        for i in range(len(spec.HUES)))
    if spec is not a02_spec:
        low = "ui_input_low_midtones_ev"
        contrast = "ui_midtone_contrast, ui_shadow_contrast"
        if spec.white_contrast:
            contrast += ", ui_white_contrast"
        appearance = "ui_shadow_saturation, ui_highlight_saturation"
        if design == "b22":
            output = """pg_shoulder(ui_compression_strength, ui_compression_knee),
        ui_compression_density, ui_clip_negative"""
        elif design == "b22-pivot":
            output = """pg_shoulder(ui_compression_strength, ui_compression_knee, ui_compression_shape),
        ui_compression_density, ui_clip_negative"""
        elif design == "b16":
            output = """pg_shoulder(ui_compression_strength, ui_compression_knee, ui_density_path),
        ui_compression_density, ui_clip_negative"""
        elif design == "b18":
            output = """pg_shoulder(ui_compression_model, ui_compression_strength, ui_compression_knee, ui_compression_shape),
        ui_compression_density, ui_clip_negative"""
        else:
            output = """pg_shoulder(ui_enable_compression, ui_compression_model, ui_compression_knee,
                    ui_compression_edge, ui_compression_shape, ui_density_path),
        ui_compression_density, ui_clip_negative"""
        if design in b15_spec.B22_VARIANTS:
            # Resolve inspects the final return expression when identifying an RGB DCTL.
            grade = """PGGradeResult result = pg_grade(make_float3(p_R, p_G, p_B), s);
    float3 output = result.xyz;
    if (!result.valid)
        output = pg_error_color();
    else if (ui_tone_curve_overlay)
        output = pg_tone_overlay(output, s, p_Width, p_Height, p_X, p_Y);
    return make_float3(output.x, output.y, output.z);"""
        else:
            # Preserve the frozen B16–B18 review sources and the CPU host's error hook.
            grade = """PGGradeResult result = pg_grade(make_float3(p_R, p_G, p_B), s);
    if (!result.valid) return pg_error_color();
    if (ui_tone_curve_overlay)
        return pg_tone_overlay(result.xyz, s, p_Width, p_Height, p_X, p_Y);
    return result.xyz;"""
    else:
        low = "ui_input_shadows_ev"
        contrast = "ui_tone_tangent_stops, ui_shadow_contrast, ui_color_follows_contrast"
        appearance = """ui_sqrt_chroma_compression_strength,
        ui_saturation_knee, ui_compression_slope"""
        output = """make_float3(ui_output_cyan_threshold, ui_output_magenta_threshold, ui_output_yellow_threshold),
        ui_output_shared_limit"""
        grade = """float3 output = pg_grade(make_float3(p_R, p_G, p_B), s);
    return make_float3(output.x, output.y, output.z);"""
    return f"""{TRANSFORM_DECLARATION}
    PGSettings s = {{
        ui_mode,
        ui_exposure, ui_source_x, ui_source_y,
        ui_cr_balance, ui_yb_balance, ui_cr_spread, ui_yb_spread, ui_cr_heading, ui_yb_heading,
        make_float3({low}, ui_input_midtones_ev, ui_input_highlights_ev),
        {contrast}, ui_merged_black_level,
        {{
            {tints}
        }},
        ui_saturation_contrast, ui_saturation_stops, {appearance},
        {{
            {anchors}
        }},
        ui_warp_neutral_protection,
        {output}
    }};
    {grade}
}}
"""


def cone_source(path):
    """Embed the same FP32 primary angles and inverse capacities used by LUT-fit."""
    import numpy as np

    table = np.load(path, allow_pickle=False)
    if (table.dtype != np.float32 or table.ndim != 3 or table.shape[0] != 3
            or table.shape[1] != 33 or table.shape[2] < 6 or table.shape[2] % 3
            or table.nbytes >= 48 * 1024 or not np.isfinite(table).all()):
        raise ValueError("Invalid T17 cone table")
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


def capacity_source(directory, hk):
    """Keep the same interpolation across achromatic and HK cone tables."""
    coordinates = "hk_coordinates.dctlh" if hk else "ja_coordinates.dctlh"
    text = (directory / "capacity.dctlh").read_text(encoding="utf-8")
    text = text.replace("PG_CAPACITY_COORDINATES", (directory / coordinates).read_text().rstrip())
    description = "r/C samples are interpolated in r/(r+200)"
    value = "r/(left + (right-left)*(x-i))"
    if hk:
        description = "scaled slopes follow HK brightness"
        value = "(PG_RADIUS_GUARD*response)/(pg_hypot(liftHK, left+(right-left)*(x-i))+liftHK)"
    return text.replace("PG_TABLE_DESCRIPTION", description).replace("PG_CAPACITY_VALUE", value)


def output_headers(directory, design, hk):
    def read(name):
        return (directory / (name + ".dctlh")).read_text(encoding="utf-8")

    yield capacity_source(directory, hk)
    if design == "b22-pivot":
        # Preserve the header order included in the original B23 score keys.
        yield read("pivot_excess")
    if design in b15_spec.B22_VARIANTS:
        yield read("ray_position")
    if hk:
        if hk != "c2":
            yield read("hk_fade")
        guide = ""
        if hk in ("b", "c"):
            guide = read("hk_guide").replace("PG_BOUND_HK", "1" if hk == "c" else "0")
        signed = read("hk_split" if hk == "c2" else "hk_signed")
        precision = read("hk_rgb") if hk == "c2" else ""
        output = read("b24").replace("PG_GUIDE_HK\n", guide).replace("PG_SIGNED_HK\n", signed)
        yield output.replace("PG_SPLIT_PRECISION\n", precision)
    elif design in b15_spec.B22_VARIANTS:
        retained = "pg_half_power_excess(chroma-start, (1.0f-knee)*cb)"
        if design == "b22-pivot":
            retained = "pg_pivot_excess(chroma-start, (1.0f-knee)*cb, s.shoulder.shape)"
        yield read("b22").replace("PG_RETAINED_EXCESS", retained)
    else:
        yield read("b16" if design == "b16" else "output")
    yield read("clip")


def white_contrast_source(text, enabled):
    """Include the extra T17 tangent only in the White Contrast preview."""
    text = text.replace("PG_WHITE_FIELD ", "contrastWhite, " if enabled else "")
    for key, line in (
        ("PG_WHITE_BOUNDS", "    if (!pg_inside(s.contrastWhite, -3.0f, 3.0f)) return 0;"),
        ("PG_WHITE_SLOPE", "    m[3] *= _exp2f(s.contrastWhite);"),
        ("PG_WHITE_EDIT", "    if (s.contrastWhite != 0.0f) return 1;"),
    ):
        text = text.replace(key + "\n", line + "\n" if enabled else "")
    return text


def numerical_source(source_dir, color_source, spec, design, *, matrix_chart_variant=False, t17_dir=None,
                     cone_table=None, hk=None, audit=None):
    values = constants(spec)
    if hk:
        values["RADIUS_GUARD"] = audit["radius_guard"]
    density_ray = design in b15_spec.B22_VARIANTS
    if density_ray:
        if b22_spec.RAY_STEPS < 8 or b22_spec.RAY_STEPS % 8:
            raise ValueError("B22 requires groups of eight ray intervals")
        del values["DENSITY_ANCHOR"]
        values["MAX_COMPRESSION_KNEE"] = b22_spec.KNEE_MAX
    macros = "".join(f"#define PG_{name} {number(value)}\n" for name, value in values.items())
    if density_ray:
        macros += f"#define PG_RAY_STEPS {b22_spec.RAY_STEPS}\n"
    headers = []
    if t17_dir:
        headers.append(cone_source(cone_table))
    for name in HEADERS:
        path = name + ".dctlh"
        directory = t17_dir if t17_dir and name in (
            "settings", "tone", "appearance", "output", "grade") else source_dir
        if t17_dir and name == "settings":
            shoulder = {"b22": "half_power_shoulder", "b22-pivot": "pivot_shoulder"}.get(design, "legacy_shoulder")
            headers.append((t17_dir / (shoulder + ".dctlh")).read_text(encoding="utf-8"))
        if t17_dir and name == "output":
            headers.extend(output_headers(t17_dir, design, hk))
        else:
            text = (directory / path).read_text(encoding="utf-8")
            if t17_dir and name in ("settings", "tone", "grade"):
                text = white_contrast_source(text, spec.white_contrast)
            if t17_dir and name == "grade":
                # Emit literal bounds so archived previews retain their exact bytes.
                density = next(c for c in spec.controls(design) if c["name"] == "compression_density")
                low, high = audit["monotone_bounds"] if hk else (density["min"], density["max"])
                text = text.replace("PG_DENSITY_MIN", number(low)).replace("PG_DENSITY_MAX", number(high))
                # B24 needs the post-Grade linear color as well as the chart.
                chart_output = "" if hk else "                q = pg_output_chart(q, s);\n"
                xyz_output = "        if (compress) xyz = pg_hk_output(xyz, q, s);\n" if hk else ""
                text = text.replace("PG_CHART_OUTPUT\n", chart_output)
                text = text.replace("PG_XYZ_OUTPUT\n", xyz_output)
            headers.append(text)
        if name == "settings" and design in ("b17", "b18"):
            headers.append((t17_dir / (design + ".dctlh")).read_text(encoding="utf-8"))
        if name == "chart":
            variant = "chart_matrix.dctlh" if matrix_chart_variant else "chart_direct.dctlh"
            chart = (source_dir / variant).read_text(encoding="utf-8")
            if density_ray:
                scaled = [[round(v * 1_000_000) / 2**20 for v in row] for row in linear.CAT16]
                fallback = (t17_dir / "signed_cones.dctlh").read_text(encoding="utf-8")
                headers.append(fallback.replace("PG_SCALED_CAT16", matrix_literal(scaled)))
                check = "if (least < 0.03125f * pg_maximum(xyz)) cones = pg_signed_cones(xyz, white);"
            else:
                check = "if (least < 0.03125f * _fabs(xyz.y)) cones = color_mv(cat, xyz) / scale;"
            headers.append(chart.replace("PG_SIGNED_CONE_FALLBACK", check))
    matrix_source = chart_matrix_source() if matrix_chart_variant else ""
    return "\n".join([color_source.read_text(encoding="utf-8"), white_guard_source(),
                      output_gamut_source(split=hk == "c2"), macros, matrix_source, *headers])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("output-dir", "source-dir", "color-source", "metadata"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--matrix-chart-variant", action="store_true")
    parser.add_argument("--t17-dir", type=Path)
    parser.add_argument("--cone-table", type=Path)
    parser.add_argument("--preview-name", action="store_true")
    parser.add_argument("--hk-audit", type=Path)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--b24", choices=("a", "b", "c", "c2"))
    output.add_argument("--b25", action="store_true")
    output.add_argument("--b26-layout", type=int, choices=(0, 28))
    for design in ("b16", "b18", *b15_spec.B22_VARIANTS):
        output.add_argument("--" + design, dest="design", action="store_const", const=design)
    args = parser.parse_args()
    if args.preview_name and args.b24 != "c2":
        parser.error("--preview-name requires --b24 c2")
    if bool(args.hk_audit) != bool(args.b24):
        parser.error("--b24 and --hk-audit must be supplied together")
    audit = density_bounds = None
    if args.b25 or args.b26_layout is not None:
        args.design = "b22"  # Both previews retain B22 Original Output.
    if args.b24:
        args.design = "b22"  # Identical T17 controls, with the new audited Density bounds.
        audit = json.loads(args.hk_audit.read_text())
        density_bounds = audit["monotone_bounds"]
        if not -1. <= density_bounds[0] < 0. < density_bounds[1] <= 1.:
            parser.error("Unsafe B24 density bounds")
    if bool(args.cone_table) != bool(args.t17_dir):
        parser.error("--t17-dir and --cone-table must be supplied together")
    if args.design and not args.t17_dir:
        parser.error("T17 Output requires --t17-dir")
    version = tomllib.loads(args.metadata.read_text())["version"]
    locales = json.loads((args.source_dir / "cone-locales.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    spec = b15_spec.ORIGINAL if args.t17_dir else a02_spec
    design = args.design or ("b17" if args.t17_dir else "a02")
    variant, model = "", "A02"
    if args.t17_dir:
        locale_files = ["cone-locales.json"]
        if design in b15_spec.B22_VARIANTS:
            model = "B22-T17"
            if args.b25:
                spec, model = b15_spec.rounded(), "B25-T17"
            if args.b26_layout is not None:
                spec = b15_spec.b26(args.b26_layout)
                label = f"B26-L{args.b26_layout:02d}"
                model = label + "-T17"
                variant = "-" + label + ("-White-Contrast" if spec.white_contrast else "")
            locale_files.append("b22-locales.json")
            if args.b24:
                model = f"B24-{args.b24.upper()}-T17"
                variant = "-T17-B24" if args.preview_name else ""
                locale_files.append("b24-locales.json")
            if design == "b22-pivot":
                locale_files.append("b22-pivot-locales.json")
        elif design == "b16":
            variant, model = "-T17-Density", "B16-T17"
            locale_files.append("b16-locales.json")
        elif design == "b18":
            variant, model = "-T17-B18", "B18-T17"
            locale_files.append("b18-locales.json")
        else:
            variant, model = "-T17-Shoulder", "B17-T17"
        for name in locale_files:
            overrides = json.loads((args.t17_dir / name).read_text(encoding="utf-8"))
            for locale, messages in overrides.items():
                locales[locale].update(messages)
    numerical = numerical_source(args.source_dir, args.color_source, spec, design,
                                 matrix_chart_variant=args.matrix_chart_variant, t17_dir=args.t17_dir,
                                 cone_table=args.cone_table, hk=args.b24, audit=audit)
    body = "/* PG_NUMERICAL_BEGIN */\n" + numerical + "\n/* PG_NUMERICAL_END */\n"
    if args.t17_dir:
        body += f"#define PG_OVERLAY_MAX_J {number(a02_spec.neutral(1000.))}\n"
        body += (args.t17_dir / "tone_overlay.dctlh").read_text(encoding="utf-8") + "\n"
    body += entry_point(spec, design)
    for locale, suffix in (("en", ""), ("zh_HANS", "-zh-HANS")):
        items = controls(locales[locale], spec, design, density_bounds)
        header = ui_header(version, model, items)
        output = args.output_dir / f"Perceptual-Grade{variant}{suffix}.dctl"
        output.write_text(header + body, encoding="utf-8")


if __name__ == "__main__":
    main()
