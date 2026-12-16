"""Product files, localized controls and Resolve entry-point conventions."""
import re
import unittest

from tests.support import oracle
from tests.support.dctl import LOCALES, STAGES, body, controls, entry, filename

CENTER = {f"tone{tone}Adaptance{axis}" for tone in "SMWH" for axis in "AB"}


class InterfaceTests(unittest.TestCase):
    def test_stage_distribution_has_one_appearance_stage(self):
        self.assertEqual(tuple(STAGES), ("linear_new", "input_new", "warp6", "tone_stage",
                                         "adaptation", "appearance", "output_rational",
                                         "output_exponential", "output_slope_rational",
                                         "output_slope_exponential", "output_slope_chroma_rational"))
        self.assertEqual(STAGES["warp6"], "2-Cone-Warp")
        expected = {filename(stage, locale) for stage in STAGES for locale in LOCALES}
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
            expected_order = [*sliders, "direction"]
            self.assertEqual(list(records), expected_order)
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
            labels = {row["name"]: row["label"]
                      for row in controls(oracle.source("appearance", locale))}
            self.assertEqual(tuple(labels[key] for key in ("saturationContrast", "saturationPivot",
                                                          "toneCrossover", "toneCrossoverWidth")), appearance_labels)

    def test_locales_match_numerically_and_declare_unique_translated_controls(self):
        for stage in STAGES:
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
                    self.assertNotRegex(source, r"\\u[0-9a-fA-F]{4}")
                    labels = [item["label"] for item in controls(source)]
                    self.assertEqual(len(set(labels)), len(labels))
                    for label in labels:
                        self.assertNotRegex(label, r"[()]")
                    tooltip_labels = re.findall(r"^DEFINE_UI_TOOLTIP\(([^,]+),", source, re.M)
                    self.assertCountEqual(tooltip_labels, labels)
                if stage == "output_rational":
                    self.assertIn('DEFINE_UI_TOOLTIP(减色法密度, "范围为', chinese)
                    self.assertIn("密度跟随压缩肩部", chinese)

    def test_public_transform_signature_and_return(self):
        expected = "intp_Width,intp_Height,intp_X,intp_Y,floatp_R,floatp_G,floatp_B"
        for stage in STAGES:
            for locale in LOCALES:
                with self.subTest(stage=stage, locale=locale):
                    source = oracle.source(stage, locale)
                    self.assertEqual(re.findall(r"transform\(([^)]*)\)", re.sub(r"\s+", "", source)),
                                     [expected])
                    self.assertRegex(entry(source), r"\breturn\s+make_float3\(")

    def test_hk_repair_is_not_bundled_into_the_product(self):
        for stage in STAGES:
            with self.subTest(stage=stage):
                source = oracle.source(stage)
                self.assertNotIn("pg_guard", body(source))
                self.assertNotIn("hkRepair", entry(source))

    def test_controls_belong_to_their_stage(self):
        slope_controls = {"saturationCompressionStrength", "saturationKnee", "compressionSlope",
                          "slopeSofteningKnee", "shadowSlopeTransition", "highlightSlopeTransition",
                          "limitToGamut", "gamutSoftness", "outputGamut", "direction"}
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
            "output_rational": {"saturationCompressionStrength", "saturationKnee", "subtractiveDensity",
                                 "limitToGamut", "gamutSoftness", "outputGamut", "direction"},
            "output_exponential": {"saturationCompressionStrength", "saturationKnee", "subtractiveDensity",
                                   "limitToGamut", "gamutSoftness", "outputGamut", "direction"},
            "output_slope_rational": slope_controls,
            "output_slope_exponential": slope_controls,
            "output_slope_chroma_rational": (slope_controls - {"saturationCompressionStrength"})
                                            | {"chromaCompressionStrength"},
        }
        for stage in STAGES:
            with self.subTest(stage=stage):
                records = {item["name"]: item for item in oracle.ui(stage)}
                self.assertEqual(records.keys(), expected[stage])
                if stage.startswith("output_"):
                    if stage == "output_slope_chroma_rational":
                        amount = records["chromaCompressionStrength"]
                        self.assertEqual(amount["label"], "Chroma Compression Strength")
                    else:
                        amount = records["saturationCompressionStrength"]
                    self.assertEqual(tuple(amount[key] for key in ("type", "default", "min", "max", "step")),
                                     ("DCTLUI_SLIDER_FLOAT", 0, 0, 4, .01))
                    fields = ("type", "default", "min", "max", "step")
                    self.assertEqual(tuple(records["saturationKnee"][key] for key in fields),
                                     ("DCTLUI_SLIDER_FLOAT", .4, 0., 2., .01))
                    if "subtractiveDensity" in records:
                        density = records["subtractiveDensity"]
                        self.assertEqual(tuple(density[key] for key in ("type", "default", "min", "max", "step")),
                                         ("DCTLUI_SLIDER_FLOAT", 0, -.3, .3, .01))
                    else:
                        for name, limits in (
                            ("compressionSlope", (0, -.4, .4, .01)),
                            ("slopeSofteningKnee", (1, 0, 2, .01)),
                            ("shadowSlopeTransition", (10, 1, 1093, 1)),
                            ("highlightSlopeTransition", (985, 2, 1094, 1)),
                        ):
                            self.assertEqual(tuple(records[name][key] for key in fields),
                                             ("DCTLUI_SLIDER_FLOAT", *limits))
                    self.assertEqual((records["limitToGamut"]["type"], records["limitToGamut"]["default"]),
                                     ("DCTLUI_CHECK_BOX", 1))
                    softness = records["gamutSoftness"]
                    self.assertEqual(tuple(softness[key] for key in ("type", "default", "min", "max", "step")),
                                     ("DCTLUI_SLIDER_FLOAT", 0, 0, .5, .01))
                    for locale, selector_label in (("en", "Output Gamut"), ("zh_HANS", "输出色域")):
                        ui = {item["name"]: item for item in controls(oracle.source(stage, locale))}
                        selector = ui["outputGamut"]
                        self.assertEqual((selector["label"], selector["type"], selector["default"]),
                                         (selector_label, "DCTLUI_COMBO_BOX", 0))
                        self.assertEqual(selector["options"][0], ["G_AP1", "G_REC2020", "G_REC709"])
                        self.assertEqual(selector["options"][1], ["ACEScg AP1", "Rec.2020 D65", "Rec.709 D65"])
                if stage.startswith("output_") and "subtractiveDensity" in records:
                    translated = {item["name"]: item["label"]
                                  for item in controls(oracle.source(stage, "zh_HANS"))}
                    self.assertEqual(translated["subtractiveDensity"], "减色法密度")
                    self.assertEqual(translated["gamutSoftness"], "色域柔化")
                    self.assertEqual(translated["limitToGamut"], "限制到色域")
                elif stage.startswith("output_"):
                    translated = {item["name"]: item["label"]
                                  for item in controls(oracle.source(stage, "zh_HANS"))}
                    if stage == "output_slope_chroma_rational":
                        self.assertEqual(translated["chromaCompressionStrength"], "色度压缩强度")
                    self.assertEqual(translated["compressionSlope"], "压缩斜率")
                    self.assertEqual(translated["slopeSofteningKnee"], "斜率柔化起点")
                    self.assertEqual(translated["shadowSlopeTransition"], "暗部斜率过渡点")
                    self.assertEqual(translated["highlightSlopeTransition"], "亮部斜率过渡点")
                    self.assertEqual(translated["gamutSoftness"], "色域柔化")
                    self.assertEqual(translated["limitToGamut"], "限制到色域")
                self.assertLessEqual(sum(i["type"] == "DCTLUI_SLIDER_FLOAT" for i in records.values()), 64)
                if "peakNits" in records:
                    self.assertEqual(records["peakNits"]["default"], 1)
                    self.assertEqual(records["peakNits"]["options"][1],
                                     ["500 nits", "1000 nits", "2000 nits", "4000 nits"])
                if "direction" in records:
                    self.assertEqual(records["direction"]["type"], "DCTLUI_COMBO_BOX")
                    self.assertEqual(records["direction"]["default"], 0)
                    self.assertEqual(records["direction"]["options"][1], ["Forward", "Inverse"])
