"""Contract of the standalone Resolve grade in each language."""
import math
import re
import unittest

from tests.support import oracle
from tests.support.dctl import LOCALES, body, controls, entry, filename


HUES = ("red", "yellow", "green", "cyan", "blue", "magenta")
OUTPUT = {"output_cyan_threshold": .8, "output_magenta_threshold": .8,
          "output_yellow_threshold": .8, "output_shared_limit": 1.}
MODES = ["PG_OPEN_FORWARD", "PG_OPEN_INVERSE", "PG_FORWARD_AP1", "PG_FORWARD_REC2020", "PG_FORWARD_REC709"]
PLOTS = ["PG_PLOT_OFF", "PG_PLOT_TONE_CURVE", "PG_PLOT_WARP_DIAGRAM"]
PLACEMENTS = ["PG_PLOT_TOP_LEFT", "PG_PLOT_TOP_RIGHT", "PG_PLOT_BOTTOM_LEFT",
              "PG_PLOT_BOTTOM_RIGHT", "PG_PLOT_FULL_SCREEN"]


def sliders():
    """Expected UI order, default, lower bound, upper bound and step."""
    yield "exposure", (0, -6, 6, .01)
    yield "source_x", (.3127, 0, .9, .0001)
    yield "source_y", (.329, 0, .9, .0001)
    for field, limits in (("balance", (0, -2, 2, .01)), ("spread", (0, -100, 150, .1)),
                          ("heading", (0, -180, 180, .1))):
        for axis in ("cr", "yb"):
            yield f"{axis}_{field}", limits
    for level, base, lo, hi in (("shadows", 203. / 1024., .01, 50.),
                                ("midtones", 203. / 4., .1, 202.4),
                                ("highlights", 1000., 203.6, 10000.)):
        yield f"input_{level}_ev", (0, math.log2(lo / base), math.log2(hi / base), .01)
    yield "tone_tangent_stops", (0, -4, 4, .01)
    yield "shadow_contrast", (0, -2, 2, .01)
    yield "color_follows_contrast", (0, -1, 1, .01)
    yield "merged_black_level", (0, 0, 39.92018935675231, .01)
    for level in ("shadows", "low_midtones", "midtones", "white", "highlights"):
        for axis in "ab":
            yield f"toning_{level}_{axis}", (0, -100, 100, .01)
    yield "saturation_contrast", (1, .1, 4, .01)
    yield "saturation_stops", (0, -2, 2, .01)
    yield "sqrt_chroma_compression_strength", (0, 0, math.sqrt(8.), .001)
    yield "saturation_knee", (.65, 0, .95, .001)
    yield "compression_slope", (0, -1, 1, .001)
    for i, hue in enumerate(HUES):
        pair = hue + "_" + HUES[(i + 1) % 6]
        yield "warp_radial_hue_offset_" + hue, (0, -180, 180, .1)
        yield "warp_radial_density_" + hue, (0, -95, 150, .1)
        yield "warp_exposure_stops_" + hue, (0, -1, 1, .01)
        yield "warp_midpoint_hue_" + pair, (0, -90, 90, .1)
        yield "warp_midpoint_density_" + pair, (0, -1, 1, .01)
    yield "warp_neutral_protection", (.25, .05, 1, .01)


class InterfaceTests(unittest.TestCase):
    def test_standalone_files(self):
        expected = {"Perceptual-Grade.dctl", "Perceptual-Grade-zh-HANS.dctl"}
        self.assertEqual({filename(locale) for locale in LOCALES}, expected)
        self.assertEqual({p.name for p in oracle.DCTL_DIR.iterdir()}, expected)
        self.assertEqual(body(oracle.source()), body(oracle.source("zh_HANS")))
        self.assertEqual(entry(oracle.source()), entry(oracle.source("zh_HANS")))
        for locale in LOCALES:
            source = oracle.source(locale)
            self.assertRegex(source, r"^// Perceptual Grade \S+ \| A02 \| Linear XYZ D65")
            self.assertNotIn("#include", source)
            declaration = re.findall(r"^__DEVICE__ float3 transform\((.*)\) \{$", source, re.M)
            self.assertEqual(declaration, [
                "int p_Width,int p_Height,int p_X,int p_Y,float p_R,float p_G,float p_B"])
            self.assertEqual(entry(source).count("pg_grade("), 1)
            self.assertIn("return make_float3(output.x, output.y, output.z);", entry(source))

    def test_selectors_sliders_and_output_value_boxes(self):
        expected = dict(sliders())
        self.assertEqual(len(expected), 62)
        names = ["ui_" + name for name in ("mode", "plot_mode", "plot_placement", *expected, *OUTPUT)]
        for locale in LOCALES:
            source = oracle.source(locale)
            rows = controls(source)
            self.assertEqual([c["name"] for c in rows], names)
            self.assertEqual(re.findall(r"\bui_\w+", entry(source)), names)
            picker, plot, placement = rows[:3]
            for selector, default in ((picker, 0), (plot, 0), (placement, 1)):
                self.assertEqual((selector["type"], selector["default"]), ("DCTLUI_COMBO_BOX", default))
            choices = (["Open Forward", "Open Inverse", "Forward ACEScg AP1", "Forward Rec.2020", "Forward Rec.709"]
                       if locale == "en" else ["开放正向", "开放逆向", "正向 ACEScg AP1", "正向 Rec.2020", "正向 Rec.709"])
            self.assertEqual(picker["options"], [MODES, choices])
            if locale == "en":
                self.assertEqual((plot["label"], placement["label"]), ("Plot", "Plot Placement"))
                plots = ["Off", "Tone Curve", "Warp Diagram"]
                places = ["Top Left", "Top Right", "Bottom Left", "Bottom Right", "Full Screen"]
            else:
                self.assertEqual((plot["label"], placement["label"]), ("绘图", "图表位置"))
                plots = ["关闭", "色调曲线", "扭曲图"]
                places = ["左上", "右上", "左下", "右下", "全屏"]
            self.assertEqual(plot["options"], [PLOTS, plots])
            self.assertEqual(placement["options"], [PLACEMENTS, places])
            for control, (name, limits) in zip(rows[3:-4], expected.items(), strict=True):
                with self.subTest(locale=locale, control=name):
                    self.assertEqual(control["type"], "DCTLUI_SLIDER_FLOAT")
                    for field, value in zip(("default", "min", "max", "step"), limits, strict=True):
                        self.assertAlmostEqual(control[field], value, delta=1.e-9)
            for control, value in zip(rows[-4:], OUTPUT.values(), strict=True):
                self.assertEqual((control["type"], control["default"]), ("DCTLUI_VALUE_BOX", value))
            # Resolve expects just a default for each value box, with bounds enforced in the kernel.
            self.assertEqual(len(re.findall(r", DCTLUI_VALUE_BOX, [0-9.]+f\)$", source, re.M)), 4)

    def test_translated_labels_and_tooltips(self):
        for en, zh in zip(oracle.ui(), oracle.ui("zh_HANS"), strict=True):
            self.assertNotEqual(en["label"], zh["label"])
        for locale in LOCALES:
            source = oracle.source(locale)
            self.assertNotRegex(source, r"\\u[0-9a-fA-F]{4}")
            labels = [item["label"] for item in oracle.ui(locale)]
            self.assertEqual(len(set(labels)), len(labels))
            for label in labels:
                self.assertNotRegex(label, r"[(),]")
            tips = re.findall(r'^DEFINE_UI_TOOLTIP\(([^,]+), ".+"\)$', source, re.M)
            self.assertEqual(tips, labels)

    def test_warp_colors_and_transitions(self):
        for locale, colors in (("en", ("Red", "Yellow", "Green", "Cyan", "Blue", "Magenta")),
                               ("zh_HANS", ("红色", "黄色", "绿色", "青色", "蓝色", "品红色"))):
            warp = [row["label"] for row in oracle.ui(locale) if row["name"].startswith("ui_warp_")]
            self.assertEqual(len(warp), 31)
            for i, badge in enumerate(("🟥", "🟨", "🟩", "🧊", "🟦", "🟪")):
                prefix = badge + " " + colors[i]
                for k, label in enumerate(warp[5 * i:5 * i + 5]):
                    expected = prefix if k < 3 else prefix + "–" + colors[(i + 1) % 6]
                    self.assertTrue(label.startswith(expected + " "), label)
            self.assertEqual(warp[-1], "Neutral Protection" if locale == "en" else "中性色保护")
