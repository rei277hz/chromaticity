"""Author Perceptual Grade reference and current LUT figures."""

import argparse
from pathlib import Path
import os
import shutil

os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

import numpy as np

from color_tools.color_core import linear as color
from color_tools.perceptual_grade_lut_fit import (
    pg01_linear, pg011_reference as ref, pg011_spec as spec, pg011_model,
    ok_jmh, control_protection, f9_model, linear, warp_kernels, warp_pipeline,
)
from color_tools.kernel import lut
from pg_book_generators.figure_common import manifest, write_json


COLORS = ("bookblue", "bookorange", "bookgreen", "bookpurple")
SERIES = tuple(color + "," + style for color, style in
               zip(COLORS, ("solid", "dashed", "dashdotted", "densely dotted")))
FIT_VALUES = (-2, 0, 1, 2)
GROUP_BEGIN = (r"\begin{groupplot}[book axis,width=70mm,height=55mm,"
               r"group style={group size=2 by 1,horizontal sep=12mm}]")
GROUP_END = r"\end{groupplot}"
LEGEND_BELOW = r"legend style={at={(0.5,-0.28)},anchor=north,legend columns=1}"


class Author:
    def __init__(self, root):
        self.root = Path(root)
        self.tables = self.root / "tables"
        self.plots = self.root / "plots"
        self.tables.mkdir(parents=True, exist_ok=True)
        self.plots.mkdir(parents=True, exist_ok=True)
        self.figures = []

    def table(self, name, **columns):
        arrays = {key: np.asarray(value) for key, value in columns.items()}
        if not arrays or len({len(value) for value in arrays.values()}) != 1:
            raise ValueError(f"Invalid numeric table columns: {name}")
        if any(value.ndim != 1 or not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError(f"Nonfinite or nonvector numeric table: {name}")
        path = self.tables / (name + ".dat")
        with path.open("w", encoding="utf-8") as stream:
            stream.write(" ".join(arrays) + "\n")
            for row in zip(*arrays.values()):
                stream.write(" ".join(format(float(value), ".17g") for value in row) + "\n")
        return "tables/" + path.name

    def plot(self, name, title, description, body):
        (self.plots / (name + ".tex")).write_text(
            "\\input{plot-style.tex}\n\\begin{document}\n\\begin{tikzpicture}\n"
            + "\n".join(body)
            + "\n\\end{tikzpicture}\n\\end{document}\n", encoding="utf-8")
        self.figures.append({"id": name, "title": title, "description": description,
                             "scope": "current-reference"})


def line(table, y="y", label=None, options="", x="x"):
    if label is None:
        options += ",forget plot"
    command = rf"\addplot[{options}] table[x={x},y={y}] {{{table}}};"
    return command + ("\n" + rf"\addlegendentry{{{label}}}" if label else "")


def coordinates(points, options="", label=None):
    if label is None:
        options += ",forget plot"
    values = " ".join(f"({float(x):.17g},{float(y):.17g})" for x, y in points)
    command = rf"\addplot[{options}] coordinates {{{values}}};"
    return command + ("\n" + rf"\addlegendentry{{{label}}}" if label else "")


def panel(options):
    return r"\nextgroupplot[" + options + "]"


def numeric_figures(author):
    def axis(ja, chroma=0.):
        return np.stack(np.broadcast_arrays(ja, chroma, 0.), axis=-1)

    x = np.linspace(-1, 1, 301)
    columns = {"x": x}
    white = linear.WHITE_XYZ
    for index, reference in enumerate(pg01_linear.references()):
        vector = np.asarray(color.xyz(reference)) - white
        columns[f"default{index}"] = 1 + x * vector[1]
        samples = white[None, :] + x[:, None] * vector
        settings = {("cr_balance" if index == 0 else "yb_balance"): .4}
        columns[f"balanced{index}"] = ref.evaluate_stage("linear", samples, settings)[:, 1]
    basis = author.table("linear-basis", **columns)
    adaptation = ref.evaluate_stage("linear", np.eye(3), dict(source_x=.38, source_y=.35)).T
    cone = color.CAT16 @ adaptation @ np.linalg.inv(color.CAT16)
    gains = author.table("linear-cone-gains", x=np.arange(1, 4), y=np.diag(cone))
    body = [GROUP_BEGIN, panel(r"xlabel={Axis position (D65 at 0)},ylabel={Relative $Y$},"
                             r"title={Balance response}," + LEGEND_BELOW)]
    for index, label in enumerate(("Cyan--Red", "Yellow--Blue")):
        body.extend((line(basis, f"default{index}", label + " / default", COLORS[index]),
                     line(basis, f"balanced{index}", label + " / $+0.4$ stops", COLORS[index] + ",dashed")))
    body.extend((panel(r"ylabel={CAT16 gain},title={$(0.38,0.35)\to D65$},"
                       r"xtick={1,2,3},xticklabels={Cone 1,Cone 2,Cone 3},ymin=0,ybar,bar width=9pt"),
                 line(gains, options="bookblue,fill=bookblue"),
                 coordinates(((0.5, 1), (3.5, 1)), "bookgray,dashed,sharp plot,no marks,forget plot"), GROUP_END))
    author.plot("linear-basis", "White-fixed directional basis and CAT16 gains",
                "Balance changes colored-pixel luminance around an unchanged white. CAT16 independently adapts the source white to D65.", body)

    example = [.5, 85., 1400.]
    tone_edits = {"input_" + key + "_ev": np.log2(nits / dest)
                  for (key, dest), nits in zip(spec.DESTINATIONS.items(), example, strict=True)}
    tone_edits["toe_lift_ev"] = -tone_edits.pop("input_low_midtones_ev")
    sources = np.array([0., *(spec.neutral(x) for x in example[:2]), 100., spec.neutral(example[2])])
    targets = np.array([0., *spec.TONE_J[:2], 100., spec.TONE_J[2]])
    H = np.unique(np.r_[np.linspace(0., spec.neutral(4000.), 600), sources])
    columns = {"x": H / 100., "identity": H / 100.}
    for index, fit in enumerate(FIT_VALUES):
        controls = tone_edits | {"white_contrast": fit}
        columns[f"fit{index}"] = ref.evaluate_stage("tone", axis(H), controls)[:, 0] / 100.
    curves = author.table("tone-curves", **columns)
    landmarks = author.table("tone-landmarks", x=sources / 100., y=targets / 100.)
    body = [r"\begin{axis}[book axis,width=140mm,height=65mm,xlabel={Input $J/100$},"
            r"ylabel={Output $J/100$},title={Monotone tone curve and White Contrast},"
            r"legend style={at={(0.5,-0.22)},anchor=north,legend columns=3}]"]
    body.extend(line(curves, f"fit{index}", f"White Contrast {fit}", SERIES[index]) for index, fit in enumerate(FIT_VALUES))
    body.extend((line(curves, "identity", "Identity", "bookgray,dashed"),
                 line(landmarks, label="Exact anchors", options="black,only marks,mark=x,mark size=3pt"),
                 coordinates(((1, 0), (1, float(max(columns["fit3"])))), "bookgray,dotted,no marks"),
                 coordinates(((0, 1), (float(max(H / 100)), 1)), "bookgray,dotted,no marks,forget plot"), r"\end{axis}"))
    author.plot("tone-curves", "Monotone tone curves and White Contrast",
                "Four White Contrast settings pass through the same anchors. Dashed identity and unit reference lines show the tone remapping.", body)

    # Both panels render the combined neutral curve that appears in the hosts.
    levels = np.linspace(0., spec.TONE_J[1], 401)
    columns = {"x": levels}
    for i, (ev, lift) in enumerate(((-4., 0.), (0., 0.), (2., 0.), (0., 6.), (0., 12.))):
        controls = {"toe_lift_ev": ev, "merged_black_level": lift}
        spline = ref.evaluate_stage("tone", axis(levels), controls)
        columns[f"curve{i}"] = ref.evaluate_stage("black", spline, controls)[:, 0]
    shadows = author.table("toe-lift", **columns)
    body = [GROUP_BEGIN]
    for title, choices in (("Toe Lift", ((0, "-4 EV"), (1, "Reset"), (2, "+2 EV"))),
                           ("Black Level", ((1, "Reset"), (3, "6 J"), (4, "12 J")))):
        body.append(panel("xlabel={Input $J$},ylabel={Output $J$},title={" + title + "}," + LEGEND_BELOW))
        for i, label in choices:
            body.append(line(shadows, f"curve{i}", label, "bookgray,dashed" if i == 1 else COLORS[i % 4]))
    body.append(GROUP_END)
    author.plot("toe-lift", "Toe Lift and Black Level",
                "Toe Lift changes the shadow arc with black pinned. Black Level raises the floor. Both panels end at 18 percent grey.", body)

    chroma = np.linspace(0, 160, 400)
    input_ja = 50.0
    tone_state = ref.evaluate_stage("tone", axis(input_ja, chroma), tone_edits)
    output_chroma = np.hypot(tone_state[:, 1], tone_state[:, 2])
    output_saturation = output_chroma / np.abs(tone_state[:, 0])
    input_saturation = chroma / input_ja
    saturation = author.table("tone-saturation", x=chroma, output_chroma=output_chroma,
                               input_saturation=input_saturation,
                               output_saturation=output_saturation)
    body = [GROUP_BEGIN, panel(r"xlabel={Input chroma $M$},ylabel={Output chroma $M$},title={$|J|=50$}," + LEGEND_BELOW),
            line(saturation, "output_chroma", "Output chroma", "bookblue"),
            line(saturation, "x", "Input chroma", "bookgray,dashed"),
            panel(r"xlabel={Input chroma $M$},ylabel={Saturation $M/|J|$},title={Tone ray response}"),
            line(saturation, "input_saturation", "Input", "bookgray,dashed"),
            line(saturation, "output_saturation", "Output", "bookorange"), GROUP_END]
    author.plot("tone-saturation", "Tone ray chroma and saturation response",
                "Tone remaps absolute J and scales signed J and opponent chroma together along each ray, preserving M/|J|.", body)

    anchors = np.asarray(spec.TONING_J)
    pairs = [(-12., -6.), (-8., -4.), (-5., -2.), (6., 3.), (12., 6.)]
    settings = {"toning_" + name + "_" + channel: value
                for name, pair in zip(spec.TONING_NAMES, pairs, strict=True)
                for channel, value in zip("ab", pair, strict=True)}
    heights = np.unique(np.r_[np.linspace(0., anchors[-1] + 20., 400), anchors])
    shifted = ref.evaluate_stage("toning", axis(heights), settings)
    adaptation = author.table("toning-targets", x=heights, a=shifted[:, 1], b=shifted[:, 2])
    body = [GROUP_BEGIN, panel(r"xlabel={$|J|$},ylabel={Target $a$},title={Neutral targets}," + LEGEND_BELOW),
            line(adaptation, "a", "$a$ target", "bookblue"),
            panel(r"xlabel={$|J|$},ylabel={Target $b$},title={Five Toning anchors}," + LEGEND_BELOW),
            line(adaptation, "b", "$b$ target", "bookorange"), GROUP_END]
    author.plot("toning-targets", "Toning across five lightness anchors",
                "Toning fades smoothly from black and continues the last segment above Highlights.", body)

    chroma = np.linspace(0, 150, 400)
    appearance = dict(saturation_contrast=.7, shadow_saturation=.5)
    appearance_columns = {"x": chroma}
    for height in (25., 100., 180.):
        adjusted = ref.evaluate_stage("regional_saturation", axis(height, chroma), appearance)
        mapped = ref.evaluate_stage("saturation", adjusted, appearance)
        appearance_columns[f"height{int(height)}"] = np.hypot(mapped[:, 1], mapped[:, 2])
    appearance_table = author.table("appearance-chroma", **appearance_columns)
    body = [r"\begin{axis}[book axis,width=140mm,height=65mm,xlabel={Input chroma $M$},ylabel={Output chroma $M$},"
            r"title={Appearance chroma controls},legend style={at={(0.5,-0.22)},anchor=north,legend columns=3}]",
            line(appearance_table, "x", "Identity", "bookgray,dashed"),
            line(appearance_table, "height25", "$|J|=25$", "bookblue"),
            line(appearance_table, "height100", "$|J|=100$", "bookorange"),
            line(appearance_table, "height180", "$|J|=180$", "bookgreen"), r"\end{axis}"]
    author.plot("appearance-chroma", "Regional and global saturation",
                "Shadow Saturation followed by Saturation Contrast at three absolute lightness values.", body)

    saturation = np.linspace(0., 2., 401)
    edits = {"warp_exposure_stops_" + hue: .5 for hue in spec.HUES}
    gain = ref.evaluate_stage("exposure", axis(1., saturation), edits)[:, 0]
    effectiveness = np.log2(gain) / .5
    warp_table = author.table("warp-exposure-effectiveness", saturation=saturation,
                              effectiveness=effectiveness)
    body = [r"\begin{axis}[book axis,width=140mm,height=65mm,xlabel={Incoming saturation $M/|J|$},"
            r"ylabel={Exposure effectiveness},title={Warp Exposure Effectiveness},xmin=0,xmax=2,ymin=0,ymax=1.05]",
            line(warp_table, "effectiveness", "Neutral Protection = 0.25", "bookblue", x="saturation"),
            coordinates(((0.25, 0), (0.25, 0.5)), "bookgray,dashed,no marks"),
            r"\end{axis}"]
    author.plot("warp-exposure-effectiveness", "Warp exposure effectiveness across saturation",
                "Neutral Protection sets the input saturation at which half the interpolated Warp Exposure applies. All six anchors share the default of 0.25.", body)

    input_ratio = np.linspace(0., 2., 301)
    rgb = np.column_stack((1. - input_ratio, np.ones_like(input_ratio), np.ones_like(input_ratio)))

    def output_ratio(controls, clip=False):
        xyz = ref.evaluate_stage("output", rgb @ linear.AP1_TO_XYZ_D65.T, controls, gamut="ap1", clip_negative=clip)
        return 1. - (xyz @ linear.XYZ_D65_TO_AP1.T)[:, 0]

    output_columns = {"input_ratio": input_ratio, "hard_limit": output_ratio({}, clip=True)}
    for knee in (.4, .6, .8):
        controls = dict(compression_knee=knee, compression_strength=1.)
        output_columns[f"knee{int(knee * 100)}"] = output_ratio(controls)
    output_table = author.table("output-rgb-compression", **output_columns)
    body = [r"\begin{axis}[book axis,width=140mm,height=65mm,xlabel={Input red deficit},"
            r"ylabel={Output red deficit},title={RGB Output compression},xmin=0,xmax=2,ymin=0,ymax=1.05,"
            r"legend style={at={(0.5,-0.22)},anchor=north,legend columns=2}]",
            line(output_table, "hard_limit", "Clip Negative", "bookgray,dashed", x="input_ratio"),
            line(output_table, "knee40", "Knee = 0.4", "bookorange", x="input_ratio"),
            line(output_table, "knee60", "Knee = 0.6", "bookgreen", x="input_ratio"),
            line(output_table, "knee80", "Knee = 0.8", "bookblue", x="input_ratio"), r"\end{axis}"]
    author.plot("output-rgb-compression", "RGB Output compression controls",
                "The red channel varies while green and blue stay at one. Three knees at full strength are compared with Clip Negative.", body)

    grid_values = lut.axis()
    preview_values = lut.axis(lut.PREVIEW_SIZE)
    grid = author.table("lut-input-grid", x=np.arange(lut.SIZE), y=grid_values)
    preview = author.table("lut-input-grid-preview", x=np.arange(lut.PREVIEW_SIZE), y=preview_values)
    zoom_count = min(lut.SIZE, int(np.searchsorted(grid_values, 0.25, side="right")) + 1)
    grid_zoom = author.table("lut-input-grid-zoom", x=np.arange(zoom_count), y=grid_values[:zoom_count])
    body = [GROUP_BEGIN, panel(r"xlabel={Grid index},ylabel={Linear ACEScg component},title={Final 65-point and preview grids}"),
            line(grid, label="Final 65", options="bookblue,mark=*,mark size=0.8pt"),
            line(preview, label="Preview 33", options="bookorange,mark=square*,mark size=1pt"),
            panel(r"xlabel={Grid index},ylabel={Linear ACEScg component},title={Near-black samples},xmin=0,xmax=" + str(zoom_count - 1) + r",ymin=0,ymax=0.25"),
            line(grid_zoom, options="bookblue,mark=*,mark size=0.8pt"),
            coordinates(((0, 0), (zoom_count - 1, 0)), "bookgray,no marks,forget plot"), GROUP_END]
    author.plot("lut-input-grid", "Blender Stack LUT input grids",
                "The Blender Stack uses logarithmic ACEScg axes with 65 samples for final bakes and 33 for previews, both spanning 0 to 1024.", body)

    cell = 20
    cell_points = np.linspace(grid_values[cell], grid_values[cell + 1], 200)
    shaped_position = lut.CELLS * np.log1p(cell_points / lut.KAPPA) / lut.LOG_RANGE
    shaped_fraction = shaped_position - cell
    physical_fraction = ((cell_points - grid_values[cell]) /
                         (grid_values[cell + 1] - grid_values[cell]))
    interpolation = author.table("lut-interpolation", x=cell_points,
                                 shaped=shaped_fraction, physical=physical_fraction)
    low_width, high_width = grid_values[1] - grid_values[0], grid_values[-1] - grid_values[-2]
    low_points = np.linspace(lut.MINIMUM - low_width, grid_values[1], 200)
    high_points = np.linspace(grid_values[-2], lut.MAXIMUM + high_width, 200)
    low_fraction = lut._cell_coordinates(np.column_stack((low_points, low_points, low_points)))[1][:, 0]
    high_fraction = lut._cell_coordinates(np.column_stack((high_points, high_points, high_points)))[1][:, 0]
    edge_low = author.table("lut-edge-cells-low", x=(low_points - lut.MINIMUM) / low_width,
                            fraction=low_fraction)
    edge_high = author.table("lut-edge-cells-high", x=(high_points - lut.MAXIMUM) / high_width,
                             fraction=high_fraction)
    body = [GROUP_BEGIN, panel(r"xlabel={Linear ACEScg component},ylabel={Fraction across cell},title={Address versus interpolation coordinate}," + LEGEND_BELOW),
            line(interpolation, "shaped", "Shaped index fraction", "bookblue"),
            line(interpolation, "physical", "Physical RGB fraction", "bookorange,dashed"),
            panel(r"xlabel={Distance from boundary / cell width},ylabel={Cell fraction},title={Boundary-cell extrapolation},xmin=-1,xmax=1," + LEGEND_BELOW),
            line(edge_low, "fraction", "Lower boundary", "bookgreen"),
            line(edge_high, "fraction", "Upper boundary", "bookpurple"),
            coordinates(((-1, 0), (1, 1)),
                        "bookgray,dotted,no marks,forget plot"), GROUP_END]
    author.plot("lut-interpolation", "Blender Stack address and tetrahedral interpolation",
                "The logarithmic address selects a nonuniform cell while tetrahedral interpolation uses physical input fractions. Blender retains the boundary cell and lets its fraction extrapolate outside 0 to 1 at either domain boundary.", body)
    return {"model": spec.MODEL, "reference_nits": spec.REFERENCE,
            "peak_nits": spec.DESTINATIONS["highlights"], "tone_input_nits": list(spec.DESTINATIONS.values()),
            "white_contrast_values": list(FIT_VALUES), "tone_targets": (targets / 100.).tolist(),
            "toning_target_anchors": anchors.tolist(), "tone_example_input_nits": example,
            "toning": {"targets": pairs}, "appearance_example": appearance,
            "warp_exposure_effectiveness": {
                "neutral_protection": spec.DEFAULTS["warp_neutral_protection"]},
            "output_rgb_compression": {
                "channel": "red", "peak": 1., "gamut": "ap1",
                "knees": [.4, .6, .8], "strength": 1.0, "clip_negative": True},
            "lut_size": lut.SIZE, "lut_preview_size": lut.PREVIEW_SIZE,
            "lut_minimum": lut.MINIMUM, "lut_maximum": lut.MAXIMUM, "lut_kappa": lut.KAPPA}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("style", "output-dir"):
        parser.add_argument("--" + argument, type=Path, required=True)
    args = parser.parse_args(argv)
    author = Author(args.output_dir)
    shutil.copyfile(args.style, args.output_dir / "plot-style.tex")
    numerical = numeric_figures(author)
    write_json(args.output_dir / "numerical-data.json", numerical)
    write_json(args.output_dir / "figures.json", {"figures": author.figures})
    manifest(args.output_dir,
             [args.style, Path(__file__),
              *(Path(module.__file__) for module in (
                  ref, spec, linear, pg01_linear, f9_model, pg011_model, ok_jmh,
                  control_protection, warp_kernels, warp_pipeline, color, lut))],
             "PG 0.1.1 and Blender LUT figures and PGFPlots sources",
             {"plot-style": args.style.parent, "generators": Path(__file__).parent,
              "lut-fit": Path(ref.__file__).parent,
              "color-core": Path(color.__file__).parent,
              "blender-kernel": Path(lut.__file__).parent})


if __name__ == "__main__":
    main()
