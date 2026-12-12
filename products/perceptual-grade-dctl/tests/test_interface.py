"""Product files, localized controls and Resolve entry-point conventions."""
import json
import re
import unittest

from tests.support import oracle
from tests.support.dctl import LOCALES, STAGES, DCTL_OUTPUT_VARIANTS, body, controls, entry, filename

CENTER = {f"tone{tone}Adaptance{axis}" for tone in "SMWH" for axis in "AB"}


class InterfaceTests(unittest.TestCase):
    def test_seven_stage_distribution(self):
        self.assertEqual(tuple(STAGES), ("linear_new", "input_new", "warp6", "tone_stage",
                                         "adaptation", "appearance", "output_new"))
        self.assertEqual(STAGES["warp6"], "2-Cone-Warp")
        expected = {filename(stage, locale) for stage in (*STAGES, *DCTL_OUTPUT_VARIANTS)
                    for locale in LOCALES}
        self.assertEqual({path.name for path in oracle.STAGE_DIR.iterdir()}, expected)

    def test_warp_and_appearance_control_ranges(self):
        ranges = {
            "warp6": {field + str(angle): limits for angle in range(30, 360, 60)
                      for field, limits in (("exposureStops", (0, -.5, .5, .01)),
                                            ("radialSpread", (0, -100, 150, .1)),
                                            ("radialHueOffset", (0, -180, 180, .1)),
                                            ("perpendicularSpread", (0, -95, 150, .1)),
                                            ("perpendicularHueOffset", (0, -90, 90, .1)))}
                     | {"halfInfluenceSaturation": (.25, .05, 1., .01)},
            "appearance": {"saturationContrast": (1, .1, 4, .01),
                           "saturationPivot": (.5, .01, .99, .01), "shadowChroma": (0, -4, 4, .01),
                           "highlightChroma": (0, -4, 4, .01), "toneCrossover": (.45, .1, 1.4, .001),
                           "toneCrossoverWidth": (1, .25, 2, .01)},
        }
        for stage, sliders in ranges.items():
            records = {item["name"]: item for item in oracle.ui(stage)}
            self.assertEqual(list(records), [*sliders, "direction"])
            for name, limits in sliders.items():
                with self.subTest(stage=stage, slider=name):
                    self.assertEqual(records[name]["type"], "DCTLUI_SLIDER_FLOAT")
                    self.assertEqual(tuple(records[name][key] for key in ("default", "min", "max", "step")), limits)
        tone = {item["name"]: item for item in oracle.ui("tone_stage")}
        for name, minimum, maximum in (("inputShadows", .01, 50), ("inputMidtones", .1, 202.4),
                                      ("inputHighlights", 203.6, 10000)):
            with self.subTest(slider=name):
                self.assertEqual((tone[name]["min"], tone[name]["max"]), (minimum, maximum))
        self.assertEqual(tuple(tone["blackCompression"][key] for key in ("default", "min", "max")),
                         (0, 0, 10))
        for locale, half_label, appearance_labels in (
            ("en", "Half-Influence Saturation",
             ("Saturation Contrast", "Saturation Pivot", "Tone Crossover", "Tone Crossover Width")),
            ("zh_HANS", "半影响饱和度", ("饱和度对比度", "饱和度枢轴", "影调交叉点", "影调交叉宽度")),
        ):
            for stage in ("warp6", "adaptation"):
                row = next(item for item in controls(oracle.source(stage, locale))
                           if item["name"] == "halfInfluenceSaturation")
                self.assertEqual(row["label"], half_label)
                self.assertEqual(tuple(row[key] for key in ("default", "min", "max", "step")), (.25, .05, 1., .01))
            labels = {row["name"]: row["label"] for row in controls(oracle.source("appearance", locale))}
            self.assertEqual(tuple(labels[key] for key in ("saturationContrast", "saturationPivot",
                                                          "toneCrossover", "toneCrossoverWidth")), appearance_labels)

    def test_locales_match_numerically_and_declare_unique_translated_controls(self):
        for stage in (*STAGES, *DCTL_OUTPUT_VARIANTS):
            english = oracle.source(stage)
            chinese = oracle.source(stage, "zh_HANS")
            with self.subTest(stage=stage):
                self.assertEqual(body(english), body(chinese))
                self.assertEqual(entry(english), entry(chinese))
                translated = controls(chinese)
                self.assertEqual(len(oracle.ui(stage)), len(translated))
                if translated:
                    self.assertTrue(any(left["label"] != right["label"] for left, right in
                                        zip(oracle.ui(stage), translated)))
                for left, right in zip(oracle.ui(stage), translated):
                    self.assertEqual({k: v for k, v in left.items() if k not in ("label", "options")},
                                     {k: v for k, v in right.items() if k not in ("label", "options")})
                    if "options" in left:
                        self.assertEqual(left["options"][0], right["options"][0])
                for source in (english, chinese):
                    labels = [item["label"] for item in controls(source)]
                    self.assertEqual(len(set(labels)), len(labels))
                    for label in labels:
                        self.assertNotRegex(label, r"[()]")
                    tooltip_labels = re.findall(r"^DEFINE_UI_TOOLTIP\(([^,]+),", source, re.M)
                    self.assertCountEqual(tooltip_labels, labels)

    def test_public_transform_signature_and_return(self):
        expected = "intp_Width,intp_Height,intp_X,intp_Y,floatp_R,floatp_G,floatp_B"
        for stage in (*STAGES, *DCTL_OUTPUT_VARIANTS):
            for locale in LOCALES:
                with self.subTest(stage=stage, locale=locale):
                    source = oracle.source(stage, locale)
                    self.assertEqual(re.findall(r"transform\(([^)]*)\)", re.sub(r"\s+", "", source)),
                                     [expected])
                    self.assertRegex(entry(source), r"\breturn\s+make_float3\(")

    def test_hk_repair_is_only_bundled_into_xyz_output(self):
        for stage in STAGES:
            with self.subTest(stage=stage):
                self.assertEqual("pg_guard(" in body(oracle.source(stage)), stage == "output_new")

    def test_hk_lift_comparison_variants_keep_the_output_interface(self):
        for variant, details in DCTL_OUTPUT_VARIANTS.items():
            for locale in LOCALES:
                with self.subTest(variant=variant, locale=locale):
                    standard = oracle.source("output_new", locale)
                    source = oracle.source(variant, locale)
                    standard_controls = controls(standard)
                    variant_controls = controls(source)
                    self.assertEqual(variant_controls[:-1], standard_controls)
                    self.assertEqual(variant_controls[-1]["name"], "saturatedColorLiftStrength")
                    self.assertEqual(tuple(variant_controls[-1][key]
                                           for key in ("type", "default", "min", "max", "step")),
                                     ("DCTLUI_SLIDER_FLOAT", 1, 0, 2, .01))
                    self.assertEqual(body(standard), body(source))
                    self.assertIn(f"pg_cone_output_hk_lift(pixel,", entry(source))
                    self.assertIn(f", saturatedColorLiftStrength, {details['mode']})", entry(source))
                    self.assertNotIn("pg_cone_output(pixel,", entry(source))
                    compression_label = next(
                        item["label"] for item in controls(source)
                        if item["name"] == "saturationCompression"
                    )
                    compression_tooltip = re.search(
                        rf"DEFINE_UI_TOOLTIP\({re.escape(compression_label)}, (.+)\)", source
                    )
                    self.assertIsNotNone(compression_tooltip)
                    tooltip = json.loads(compression_tooltip.group(1))
                    self.assertIn("0.44 ×", tooltip)
                    if details["lift_bound"] == "sourceEnergy":
                        self.assertIn("min(H²", tooltip)
                        self.assertIn("energy" if locale == "en" else "能量", tooltip.lower())
                    else:
                        self.assertIn("H²", tooltip)
                    lift_label = variant_controls[-1]["label"]
                    lift_tooltip = re.search(
                        rf"DEFINE_UI_TOOLTIP\({re.escape(lift_label)}, (.+)\)", source
                    )
                    self.assertIsNotNone(lift_tooltip)
                    lift_text = json.loads(lift_tooltip.group(1))
                    if locale == "en":
                        self.assertEqual(lift_label, "Saturated Color Lift Strength")
                        self.assertIn("unscaled bounded", lift_text)
                    else:
                        self.assertEqual(lift_label, "饱和色彩提升强度")
                        self.assertIn("零值停用", lift_text)

    def test_controls_belong_to_their_stage(self):
        expected = {
            "linear_new": {"srcWhite", "globalExposure", "srcX", "srcY", "le", "be", "ls", "bs", "la", "ba"},
            "input_new": set(),
            "warp6": {f"{control}{angle}" for angle in range(30, 360, 60)
                      for control in ("exposureStops", "radialSpread", "radialHueOffset",
                                      "perpendicularSpread", "perpendicularHueOffset")}
                     | {"halfInfluenceSaturation", "direction"},
            "tone_stage": {"blackCompression", "inputShadows", "inputMidtones",
                           "inputHighlights", "remapFit", "peakNits", "direction", "showToneCurve"},
            "adaptation": CENTER | {"halfInfluenceSaturation", "peakNits", "direction"},
            "appearance": {"saturationContrast", "saturationPivot", "shadowChroma",
                           "highlightChroma", "toneCrossover", "toneCrossoverWidth", "direction"},
            "output_new": {"subtractiveDensity", "densityPivot", "saturationCompression", "saturationKnee",
                           "saturationCeiling", "limitToGamut", "outputGamut"},
        }
        for stage in STAGES:
            with self.subTest(stage=stage):
                records = {item["name"]: item for item in oracle.ui(stage)}
                self.assertEqual(records.keys(), expected[stage])
                if stage == "output_new":
                    toggle = records["saturationCompression"]
                    self.assertEqual((toggle["type"], toggle["default"]), ("DCTLUI_CHECK_BOX", 0))
                    values = (("subtractiveDensity", .05, 0., 1.), ("densityPivot", .7, .05, 2.),
                              ("saturationKnee", .7, 0., 2.), ("saturationCeiling", .9, 0., 2.))
                    for name, default, minimum, maximum in values:
                        fields = ("type", "default", "min", "max", "step")
                        self.assertEqual(tuple(records[name][key] for key in fields),
                                         ("DCTLUI_SLIDER_FLOAT", default, minimum, maximum, .01))
                    self.assertEqual(records["subtractiveDensity"]["label"], "Subtractive Density")
                    self.assertEqual(records["densityPivot"]["label"], "Density Pivot")
                    translated = {item["name"]: item["label"] for item in controls(oracle.source(stage, "zh_HANS"))}
                    self.assertEqual(translated["subtractiveDensity"], "减色法密度")
                    self.assertEqual(translated["densityPivot"], "密度饱和度中点")
                    for locale, limit_label, selector_label in (
                        ("en", "Limit to Gamut", "Output Gamut"), ("zh_HANS", "限制到色域", "输出色域")
                    ):
                        ui = {item["name"]: item for item in controls(oracle.source(stage, locale))}
                        limit, selector = ui["limitToGamut"], ui["outputGamut"]
                        self.assertEqual((limit["label"], limit["type"], limit["default"]),
                                         (limit_label, "DCTLUI_CHECK_BOX", 1))
                        self.assertEqual((selector["label"], selector["type"], selector["default"]),
                                         (selector_label, "DCTLUI_COMBO_BOX", 0))
                        self.assertEqual(selector["options"][0], ["G_AP1", "G_REC2020", "G_REC709"])
                        self.assertEqual(selector["options"][1], ["ACEScg AP1", "Rec.2020 D65", "Rec.709 D65"])
                self.assertLessEqual(sum(i["type"] == "DCTLUI_SLIDER_FLOAT" for i in records.values()), 64)
                if "peakNits" in records:
                    self.assertEqual(records["peakNits"]["default"], 1)
                    self.assertEqual(records["peakNits"]["options"][1],
                                     ["500 nits", "1000 nits", "2000 nits", "4000 nits"])
                if "direction" in records:
                    self.assertEqual(records["direction"]["type"], "DCTLUI_COMBO_BOX")
                    self.assertEqual(records["direction"]["default"], 0)
                    self.assertEqual(records["direction"]["options"][1], ["Forward", "Inverse"])

        standard_names = {item["name"] for item in oracle.ui("output_new")}
        for locale, label in (("en", "Saturated Color Lift Strength"),
                              ("zh_HANS", "饱和色彩提升强度")):
            with self.subTest(stage="output_variant", locale=locale):
                row = next(item for item in controls(oracle.source("output_source_energy", locale))
                           if item["name"] == "saturatedColorLiftStrength")
                self.assertEqual(row["label"], label)
                self.assertEqual(tuple(row[key] for key in ("default", "min", "max", "step")),
                                 (1, 0, 2, .01))
                self.assertNotIn("saturatedColorLiftStrength", standard_names)
