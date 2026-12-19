"""Author Perceptual Grade reference and current LUT figures."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from color_tools.perceptual_grade_reference import appearance as ra, warp6
from color_tools.perceptual_grade_reference import dctl_stages as ds
from color_tools.perceptual_grade_reference import model as rm, output as ro, responses as rr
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
    tone_settings = ds.ToneStageSettings()
    tone = ds.ToneStage(tone_settings)
    tone_example_settings = ds.ToneStageSettings(
        input_nits=(ds.LOW_Y * 203., 55., 1400.))
    tone_example = ds.ToneStage(tone_example_settings)
    H = np.linspace(0, 100 * float(tone_example.nits_to_j(4000.)), 600)

    x = np.linspace(-1, 1, 301)
    columns = {"x": x}
    white_xy = np.asarray(rm.WHITES["D65"])
    white = rm.xyz_from_xy(white_xy)
    anchors = white_xy + .3 * (np.array([[.64, .33], [.15, .06]]) - white_xy)
    for index, reference in enumerate(anchors):
        vector = rm.xyz_from_xy(reference) - white
        columns[f"default{index}"] = 1 + x * vector[1]
        parameters = rm.LinearSettings(balance=(.4, 0.) if index == 0 else (0., .4))
        matrix = rm.linear_matrix(parameters, white)
        samples = white[None, :] + x[:, None] * vector
        columns[f"balanced{index}"] = (samples @ matrix.T)[:, 1]
    basis = author.table("linear-basis", **columns)
    adaptation = rm.adaptation(rm.xyz_from_xy((0.38, 0.35)), white)
    cone = rm.CAT16 @ adaptation @ np.linalg.inv(rm.CAT16)
    gains = author.table("linear-cone-gains", x=np.arange(1, 4), y=np.diag(cone))
    body = [GROUP_BEGIN, panel(r"xlabel={Position around white},ylabel={Relative $Y$},"
                             r"title={Balance response}," + LEGEND_BELOW)]
    for index, label in enumerate(("Cyan--Red", "Yellow--Blue")):
        body.extend((line(basis, f"default{index}", label + " / default", COLORS[index]),
                     line(basis, f"balanced{index}", label + " / UI $+0.4$", COLORS[index] + ",dashed")))
    body.extend((panel(r"ylabel={CAT16 gain},title={$(0.38,0.35)\to D65$},"
                       r"xtick={1,2,3},xticklabels={Cone 1,Cone 2,Cone 3},ymin=0,ybar,bar width=9pt"),
                 line(gains, options="bookblue,fill=bookblue"),
                 coordinates(((0.5, 1), (3.5, 1)), "bookgray,dashed,sharp plot,no marks,forget plot"), GROUP_END))
    author.plot("linear-basis", "White-fixed directional basis and CAT16 gains",
                "Balance changes colored-pixel luminance around an unchanged white. CAT16 independently adapts the source white to D65.", body)

    columns = {"x": H / 100, "identity": H / 100}
    for index, fit in enumerate(FIT_VALUES):
        model = ds.ToneStage(ds.ToneStageSettings(
            input_nits=tone_example_settings.input_nits, fit=fit))
        columns[f"fit{index}"] = model.remap(H) / 100
    curves = author.table("tone-curves", **columns)
    landmarks = author.table("tone-landmarks", x=tone_example.source, y=tone_example.target)
    body = [r"\begin{axis}[book axis,width=140mm,height=65mm,xlabel={Input $H/100$},"
            r"ylabel={Output $H/100$},title={Monotone tone curve and adjustable Fit},"
            r"legend style={at={(0.5,-0.22)},anchor=north,legend columns=3}]"]
    body.extend(line(curves, f"fit{index}", f"Fit {fit}", SERIES[index]) for index, fit in enumerate(FIT_VALUES))
    body.extend((line(curves, "identity", "Identity", "bookgray,dashed"),
                 line(landmarks, label="Soft targets", options="black,only marks,mark=x,mark size=3pt"),
                 coordinates(((1, 0), (1, float(max(columns["fit3"])))), "bookgray,dotted,no marks"),
                 coordinates(((0, 1), (float(max(H / 100)), 1)), "bookgray,dotted,no marks,forget plot"), r"\end{axis}"))
    author.plot("tone-curves", "Monotone tone curves and adjustable Fit",
                "Four Fit settings use the same editable input anchors and soft targets. Dashed identity and unit reference lines show the tone remapping.", body)

    chroma = np.linspace(0, 160, 400)
    input_ja = 50.0
    q = np.stack((rr.signed_hk(input_ja, chroma), chroma, np.zeros_like(chroma)), axis=-1)
    state = rr.State(q, np.full_like(chroma, input_ja * input_ja))
    tone_state = tone_example.apply_state(state)
    output_chroma = np.hypot(tone_state.q[:, 1], tone_state.q[:, 2])
    output_saturation = np.divide(output_chroma, np.abs(tone_state.ja),
                                  out=np.zeros_like(output_chroma), where=np.abs(tone_state.ja) > 0)
    input_saturation = chroma / input_ja
    saturation = author.table("tone-saturation", x=chroma, output_chroma=output_chroma,
                               input_saturation=input_saturation,
                               output_saturation=output_saturation)
    body = [GROUP_BEGIN, panel(r"xlabel={Input chroma $C$},ylabel={Output chroma $C$},title={$|J_A|=50$}," + LEGEND_BELOW),
            line(saturation, "output_chroma", "Output chroma", "bookblue"),
            line(saturation, "x", "Input chroma", "bookgray,dashed"),
            panel(r"xlabel={Input chroma $C$},ylabel={Saturation $C/|J_A|$},title={Tone ray response}"),
            line(saturation, "input_saturation", "Input", "bookgray,dashed"),
            line(saturation, "output_saturation", "Output", "bookorange"), GROUP_END]
    author.plot("tone-saturation", "Tone ray chroma and saturation response",
                "The current Tone stage remaps H-K magnitude and scales signed J_A and opponent chroma together along each ray, preserving C/|J_A|.", body)

    tone = ds.ToneStage(ds.ToneStageSettings())
    anchors = tone.target[1:] * 100
    adaptance_settings = ds.AdaptanceSettings(
        targets=((-12., -6.), (-5., -2.), (6., 3.), (12., 6.)))
    adaptance = ds.AdaptanceStage(adaptance_settings, tone)
    heights = np.unique(np.concatenate((
        np.linspace(0, anchors[-1] + 20., 400), anchors)))
    neutral = np.stack((rr.signed_hk(heights, np.zeros_like(heights)),
                        np.zeros_like(heights), np.zeros_like(heights)), axis=-1)
    neutral_state = rr.State(neutral, heights * np.abs(heights))
    targets = adaptance.apply_state(neutral_state).q[:, 1:]
    adaptation = author.table("adaptance-targets", x=heights, a=targets[:, 0], b=targets[:, 1])
    body = [GROUP_BEGIN, panel(r"xlabel={$|J_A|$},ylabel={Target $a$},title={Tone-anchored neutral targets}," + LEGEND_BELOW),
            line(adaptation, "a", "$a$ target", "bookblue"),
            panel(r"xlabel={$|J_A|$},ylabel={Target $b$},title={Piecewise-linear target path}," + LEGEND_BELOW),
            line(adaptation, "b", "$b$ target", "bookorange"), GROUP_END]
    author.plot("adaptance-targets", "Adaptance targets across Tone anchors",
                "Adaptance interpolates four a/b neutral destinations at the current Tone output anchors, scales the first segment from black, and holds the final target above Highlights.", body)

    chroma = np.linspace(0, 150, 400)
    appearance_settings = ds.AppearanceSettings(saturation_contrast=.7,
                                                 shadow_chroma=.5, highlight_chroma=-.35)
    appearance = ds.AppearanceStage(appearance_settings)
    appearance_columns = {"x": chroma}
    for height in (25., 100., 180.):
        q = np.stack((rr.signed_hk(height, chroma), chroma, np.zeros_like(chroma)), axis=-1)
        mapped = appearance.apply_state(rr.State(q, np.full_like(chroma, height * height)))
        appearance_columns[f"height{int(height)}"] = np.hypot(mapped.q[:, 1], mapped.q[:, 2])
    appearance_table = author.table("appearance-chroma", **appearance_columns)
    body = [r"\begin{axis}[book axis,width=140mm,height=65mm,xlabel={Input chroma $C$},ylabel={Output chroma $C$},"
            r"title={Appearance chroma controls},legend style={at={(0.5,-0.22)},anchor=north,legend columns=3}]",
            line(appearance_table, "x", "Identity", "bookgray,dashed"),
            line(appearance_table, "height25", "$|J_A|=25$", "bookblue"),
            line(appearance_table, "height100", "$|J_A|=100$", "bookorange"),
            line(appearance_table, "height180", "$|J_A|=180$", "bookgreen"), r"\end{axis}"]
    author.plot("appearance-chroma", "Appearance saturation contrast and tonal shaping",
                "Saturation Contrast and the shadow/highlight controls combine with a soft Tone Crossover at three absolute lightness values.", body)

    saturation = np.linspace(0., 2., 401)
    chart = np.column_stack((np.ones_like(saturation), saturation, np.zeros_like(saturation)))
    settings = warp6.Warp6Settings(exposure_stops=(.5,) * 6)
    _, gain = warp6.Warp6(settings).map(chart)
    effectiveness = np.log2(gain) / .5
    warp_table = author.table("warp-exposure-effectiveness", saturation=saturation,
                              effectiveness=effectiveness)
    body = [r"\begin{axis}[book axis,width=140mm,height=65mm,xlabel={Incoming saturation $C/|J_A|$},"
            r"ylabel={Exposure effectiveness},title={Warp Exposure Effectiveness},xmin=0,xmax=2,ymin=0,ymax=1.05]",
            line(warp_table, "effectiveness", "Half-Influence Saturation = 0.25", "bookblue", x="saturation"),
            coordinates(((0.25, 0), (0.25, 0.5)), "bookgray,dashed,no marks"),
            r"\end{axis}"]
    author.plot("warp-exposure-effectiveness", "Warp exposure effectiveness across saturation",
                "Warp uses one per-hue saturation-to-exposure curve. It fades to zero at neutral, reaches half influence at the shared 0.25 saturation default, and approaches one at high saturation.", body)

    _, aw = ra.response_constants(203.)
    ja = 80.
    input_ratio = np.linspace(0., 2., 301)
    direction = np.tile((1., 0.), (len(input_ratio), 1))
    capacity = ja * ro.lookup_capacity(
        ro._atlas("ap1"), np.full_like(input_ratio, ja), np.zeros_like(input_ratio), ro._WHITE_J)
    chroma = input_ratio * capacity
    wire = ra.response_from_ja_ab(
        np.full_like(chroma, ja), direction * chroma[:, None], aw)
    def output_ratio(controls):
        output_xyz = ro.output_xyz(wire, controls)
        decoded = ro.output_xyz(
            output_xyz, ro.OutputSettings(limit_to_gamut=False), inverse=True)
        output_state = ra.state_from_response(decoded, aw)
        return np.hypot(output_state.q[:, 1], output_state.q[:, 2]) / capacity

    output_columns = {"input_ratio": input_ratio, "hard_limit": output_ratio(ro.OutputSettings())}
    for threshold in (.4, .6, .8):
        controls = ro.OutputSettings(
            gamut="ap1", cyan_threshold=threshold, magenta_threshold=threshold,
            yellow_threshold=threshold, cyan_limit=1.25, magenta_limit=1.25,
            yellow_limit=1.25, roll_off=1.2)
        output_columns[f"threshold{int(threshold * 100)}"] = output_ratio(controls)
    output_table = author.table("output-jc-compression", **output_columns)
    body = [r"\begin{axis}[book axis,width=140mm,height=65mm,xlabel={Input chroma / boundary capacity},"
            r"ylabel={Output chroma / boundary capacity},title={J--C Output compression},xmin=0,xmax=2,ymin=0,ymax=1.05,"
            r"legend style={at={(0.5,-0.22)},anchor=north,legend columns=2}]",
            line(output_table, "hard_limit", "Limit = 1, hard clip", "bookgray,dashed", x="input_ratio"),
            line(output_table, "threshold40", "Threshold = 0.4", "bookorange", x="input_ratio"),
            line(output_table, "threshold60", "Threshold = 0.6", "bookgreen", x="input_ratio"),
            line(output_table, "threshold80", "Default Threshold = 0.8", "bookblue", x="input_ratio"), r"\end{axis}"]
    author.plot("output-jc-compression", "J–C output compression controls",
                "Reference-model curves hold Limit at 1.25 and Roll-off at 1.2 while varying all three thresholds together. The hard-limit curve shows Limit 1.0. Chroma is measured against the local AP1 boundary capacity at fixed J and hue.", body)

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
    return {"model": "perceptual-grade-reference", "reference_nits": tone.reference,
            "peak_nits": tone.peak, "tone_input_nits": list(tone_settings.input_nits),
            "tone_fit_values": list(FIT_VALUES), "tone_targets": tone.target.tolist(),
            "adaptance_target_anchors": anchors.tolist(),
            "tone_example_input_nits": list(tone_example_settings.input_nits),
            "adaptance": {"targets": [list(row) for row in adaptance_settings.targets],
                          "half_influence_saturation": adaptance_settings.half_influence_saturation},
            "appearance_example": {"saturation_contrast": .7,
                                   "shadow_chroma": .5, "highlight_chroma": -.35},
            "warp_exposure_effectiveness": {
                "half_influence_saturation": settings.half_influence_saturation},
            "output_jc_compression": {
                "lightness": ja, "input_hue_degrees": 0., "gamut": "ap1",
                "thresholds": [.4, .6, .8], "limit": 1.25, "roll_off": 1.2,
                "hard_limit": 1.0},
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
              *(Path(module.__file__) for module in (ds, rm, ro, rr, ra, warp6, lut)),
              Path(ds.__file__).with_name("unified_chroma.py"),
              Path(ds.__file__).with_name("grading.py")],
             "Perceptual Grade DCTL reference stages and Blender LUT figures and PGFPlots sources",
             {"plot-style": args.style.parent, "generators": Path(__file__).parent,
              "reference": Path(ds.__file__).parent,
              "blender-kernel": Path(lut.__file__).parent})


if __name__ == "__main__":
    main()
