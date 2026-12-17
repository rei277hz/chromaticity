"""Product files, localized controls and Resolve entry-point conventions."""
import re
import unittest

from tests.support import oracle
from tests.support.dctl import LOCALES, STAGES, body, controls, entry, filename

CENTER = {f"tone{tone}Adaptance{axis}" for tone in "SMWH" for axis in "AB"}


class InterfaceTests(unittest.TestCase):
    def test_stage_distribution_has_one_appearance_stage(self):
        self.assertEqual(tuple(STAGES), ("linear_new", "input_new", "warp6", "tone_stage",
                                         "adaptation", "appearance", "output"))
        self.assertEqual(STAGES["output"], "6-XYZ-Output")
        self.assertEqual(STAGES["warp6"], "2-Cone-Warp")
        expected = {filename(stage, locale) for stage in STAGES for locale in LOCALES}
        self.assertEqual({path.name for path in oracle.STAGE_DIR.iterdir()}, expected)

    def test_warp_and_appearance_control_ranges(self):
        ranges = {
            "warp6": {field + str(angle): limits for angle in range(30, 360, 60)
                      for field, limits in (("exposureStops", (0, -.5, .5, .01)),
                                            ("exposureBend", (.5, .35, 1., .01)),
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
                if stage == "warp6":
                    self.assertIn("270° Exposure Bend", english)
                    self.assertIn("270° 曝光弯曲", chinese)
                if stage == "output":
                    self.assertNotIn("PG_FOCUS_", english)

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
        expected = {
            "linear_new": {"srcWhite", "globalExposure", "srcX", "srcY", "le", "be", "ls", "bs", "la", "ba"},
            "input_new": set(),
            "warp6": {f"{control}{angle}" for angle in range(30, 360, 60)
                      for control in ("exposureStops", "exposureBend", "radialSpread", "radialHueOffset",
                                      "perpendicularSpread", "perpendicularHueOffset")}
                     | {"halfInfluenceSaturation", "direction"},
            "tone_stage": {"blackCompression", "inputShadows", "inputMidtones",
                           "inputHighlights", "remapFit", "peakNits", "direction", "showToneCurve"},
            "adaptation": CENTER | {"halfInfluenceSaturation", "peakNits", "direction"},
            "appearance": {"saturationContrast", "saturationPivot", "shadowChroma",
                           "highlightChroma", "toneCrossover", "toneCrossoverWidth", "direction"},
            "output": {"limitToGamut", "outputGamut", "direction"},
        }
        for stage in STAGES:
            with self.subTest(stage=stage):
                records = {item["name"]: item for item in oracle.ui(stage)}
                self.assertEqual(records.keys(), expected[stage])
                if stage == "output":
                    self.assertEqual(list(records), ["limitToGamut", "outputGamut", "direction"])
                    self.assertEqual((records["limitToGamut"]["type"], records["limitToGamut"]["default"]),
                                     ("DCTLUI_CHECK_BOX", 1))
                    for locale, selector_label in (("en", "Output Gamut"), ("zh_HANS", "输出色域")):
                        ui = {item["name"]: item for item in controls(oracle.source(stage, locale))}
                        selector = ui["outputGamut"]
                        self.assertEqual((selector["label"], selector["type"], selector["default"]),
                                         (selector_label, "DCTLUI_COMBO_BOX", 0))
                        self.assertEqual(selector["options"][0], ["G_AP1", "G_REC2020", "G_REC709"])
                        self.assertEqual(selector["options"][1], ["ACEScg AP1", "Rec.2020 D65", "Rec.709 D65"])
                    translated = {item["name"]: item["label"]
                                  for item in controls(oracle.source(stage, "zh_HANS"))}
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
