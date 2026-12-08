"""Product files, localized controls and Resolve entry-point conventions."""
import re
import unittest

from tests.support import oracle
from tests.support.dctl import (
    ALL_STAGES, ANCHOR_CENTER_PROTOTYPES, GAIN_PROTOTYPES, GLOBAL_SHAPE_PROTOTYPES, LEGACY_STAGES, LOCALES,
    OVERLAP_PROTOTYPES, PROTOTYPES, STAGES, STANDALONE_STAGES, SURFACE_PROTOTYPES,
    TONE_FIT_LINEAR_GAIN_PROTOTYPES, TONE_FIT_PROTOTYPES, TONE_FIT_UNIFIED_CHROMA_PROTOTYPES,
    WARP_QUADRATIC_SCALE_PROTOTYPES,
    body, controls, entry, filename,
)

J_C = {f"tone{tone}{receiver}Contrast" for tone in "SMWH" for receiver in "JC"}
SHAPE = {f"{family}Saturation{parameter}" for family in "jc" for parameter in ("Center", "Width")}
LGG = {f"tone{tone}{receiver}{wheel}" for tone in "SMWH" for receiver in "JC"
       for wheel in ("Lift", "Gamma", "Gain")}
WEB = ({f"web{family}{tone}{handle}" for family in ("chroma", "scale")
        for tone in range(4) for handle in range(6)}
       | {f"webhueRotation{tone}" for tone in range(4)}
       | {f"webhueGap{tone}{gap}" for tone in range(4) for gap in range(5)})
CENTER = {f"tone{tone}Adaptance{axis}" for tone in "SMWH" for axis in "AB"}


class InterfaceTests(unittest.TestCase):
    def test_default_and_legacy_distributions(self):
        self.assertEqual(tuple(STAGES), ("linear_new", "input_new", "warp6", "tone_stage",
                                         "adaptation", "appearance", "output_new"))
        self.assertEqual(STAGES["warp6"], "2-Cone-Warp")
        self.assertEqual(tuple(LEGACY_STAGES.values()), ("1-Linear", "1B-XYZ-Input", "2-3A-Cone-Tone-JC",
                                                        "3B-Cone-Warp", "4-XYZ-Output"))
        for stages, directory in ((STAGES, oracle.STAGE_DIR), (LEGACY_STAGES, oracle.LEGACY_DIR)):
            expected = {filename(stage, locale) for stage in stages for locale in LOCALES}
            self.assertEqual({path.name for path in directory.iterdir()}, expected)

    def test_standalone_tone_and_jc_are_opt_in_artifacts(self):
        expected = {filename(stage, locale) for stage in STANDALONE_STAGES for locale in LOCALES}
        self.assertEqual({path.name for path in oracle.STANDALONE_DIR.iterdir()}, expected)

    def test_warp_and_appearance_control_ranges(self):
        ranges = {
            "warp6": {field + str(angle): limits for angle in range(30, 360, 60)
                      for field, limits in (("exposureStops", (0, -.5, .5, .01)),
                                            ("radialSpread", (0, -100, 150, .1)),
                                            ("radialHueOffset", (0, -180, 180, .1)),
                                            ("perpendicularSpread", (0, -90, 90, .1)),
                                            ("perpendicularHueOffset", (0, -90, 90, .1)))}
                     | {"exposureHalfSaturation": (.25, .05, 1., .01)},
            "appearance": {"mutedGain": (1, .1, 4, .01), "saturationContrast": (1, .1, 4, .01),
                           "saturationPivot": (.5, .01, .99, .01), "shadowChroma": (0, -4, 4, .01),
                           "highlightChroma": (0, -4, 4, .01), "cToneCrossover": (.45, .1, 1.4, .001),
                           "cToneWidth": (1, .25, 2, .01)},
        }
        for stage, sliders in ranges.items():
            records = {item["name"]: item for item in oracle.ui(stage)}
            self.assertEqual(list(records), [*sliders, "direction"])
            for name, limits in sliders.items():
                with self.subTest(stage=stage, slider=name):
                    self.assertEqual(records[name]["type"], "DCTLUI_SLIDER_FLOAT")
                    self.assertEqual(tuple(records[name][key] for key in ("default", "min", "max", "step")), limits)
        tone = {item["name"]: item for item in oracle.ui("tone_stage")}
        self.assertEqual(tuple(tone["blackCompression"][key] for key in ("default", "min", "max")),
                         (0, 0, 10))
        for locale, label in (("en", "Half-influence saturation"), ("zh_HANS", "半影响饱和度")):
            warp = {item["name"]: item["label"] for item in controls(oracle.source("warp6", locale))}
            self.assertEqual(warp["exposureHalfSaturation"], label)
        translated = {item["name"]: item["label"] for item in controls(oracle.source("appearance", "zh_HANS"))}
        self.assertEqual(translated["mutedGain"], "彩度增益")
        self.assertEqual(translated["cToneWidth"], "彩度调域交界宽度")

    def test_legacy_unified_node_matches_opt_in_prototype_in_both_locales(self):
        for locale in LOCALES:
            with self.subTest(locale=locale):
                standard = oracle.source("tone_jc", locale)
                prototype = oracle.source("jc_tone_fit_unified_chroma", locale)
                self.assertEqual(body(standard), body(prototype))
                self.assertEqual(entry(standard), entry(prototype))
                self.assertEqual(controls(standard), controls(prototype))

    def test_prototype_artifact_contains_exactly_three_choices_per_locale(self):
        expected = {filename(stage, locale) for stage in PROTOTYPES for locale in LOCALES}
        self.assertEqual({path.name for path in oracle.PROTOTYPE_DIR.iterdir()}, expected)

    def test_overlap_artifacts_have_the_standalone_jc_controls(self):
        expected = {filename(stage, locale) for stage in OVERLAP_PROTOTYPES for locale in LOCALES}
        self.assertEqual({path.name for path in oracle.OVERLAP_DIR.iterdir()}, expected)
        for stage in OVERLAP_PROTOTYPES:
            for locale in LOCALES:
                with self.subTest(stage=stage, locale=locale):
                    self.assertEqual(controls(oracle.source(stage, locale)), controls(oracle.source("jc", locale)))

    def test_anchor_centers_artifact_groups_controls_by_tone(self):
        stage = "jc_anchor_centers"
        self.assertEqual({path.name for path in oracle.ANCHOR_CENTER_DIR.iterdir()},
                         {filename(stage, locale) for locale in LOCALES})
        per_tone = [f"tone{row}{family}{field}" for row in "SMWH" for family in "JC"
                    for field in ("Contrast", "Center")]
        shared = {"jSaturationWidth", "cSaturationWidth", "globalChromaGain", "peakNits", "direction"}
        fields = ("type", "default", "min", "max", "step")
        for locale in LOCALES:
            records = {item["name"]: item for item in controls(oracle.source(stage, locale))}
            broad = {item["name"]: item for item in controls(oracle.source("jc_broad_overlap", locale))}
            self.assertEqual(list(records)[:16], per_tone)
            self.assertEqual(set(records) - set(per_tone), shared)
            self.assertEqual(sum(item["type"] == "DCTLUI_SLIDER_FLOAT" for item in records.values()), 19)
            for name in per_tone:
                expected = broad["cSaturationCenter"] if name.endswith("Center") else broad[name]
                self.assertEqual(tuple(records[name][key] for key in fields), tuple(expected[key] for key in fields))
            for name in shared:
                self.assertEqual(records[name], broad[name])

    def test_gain_prototypes_expose_eight_tonal_sliders(self):
        expected = {filename(stage, locale) for stage in GAIN_PROTOTYPES for locale in LOCALES}
        self.assertEqual({path.name for path in oracle.GAIN_DIR.iterdir()}, expected)
        per_tone = [f"tone{row}{field}" for row in "SMWH" for field in ("JContrast", "CGain")]
        shared = ("peakNits", "direction")
        for stage in GAIN_PROTOTYPES:
            for locale in LOCALES:
                with self.subTest(stage=stage, locale=locale):
                    records = {item["name"]: item for item in controls(oracle.source(stage, locale))}
                    baseline = {item["name"]: item for item in controls(oracle.source("jc", locale))}
                    self.assertEqual(list(records), [*per_tone, *shared])
                    for name in per_tone:
                        fields = ("type", "default", "min", "max", "step")
                        self.assertEqual(tuple(records[name][field] for field in fields),
                                         ("DCTLUI_SLIDER_FLOAT", 0., -2., 2., .01))
                    for name in shared:
                        self.assertEqual(records[name], baseline[name])

    def test_surface_artifact_and_controls(self):
        expected = {filename(stage, locale) for stage in SURFACE_PROTOTYPES for locale in LOCALES}
        self.assertEqual({path.name for path in oracle.SURFACE_DIR.iterdir()}, expected)

        records = {item["name"]: item for item in oracle.ui("surface")}
        peak = next(item for item in oracle.ui("jc") if item["name"] == "peakNits")
        self.assertEqual(records.pop("peakNits"), peak)
        self.assertEqual(len(records), 13)
        ranges = {"globalChromaGain": (0., -3., 3., .01)}
        for row in "SMWH":
            ranges[f"tone{row}JContrast"] = (0., -20., 20., .1)
            ranges[f"tone{row}CContrast"] = (0., -2., 2., .01)
        for family in "jc":
            ranges[f"{family}SaturationCenter"] = (.5, .05, .95, .01)
            ranges[f"{family}SaturationWidth"] = (.5, .05, 1., .01)
        self.assertEqual(records.keys(), ranges.keys())
        for name, item in records.items():
            self.assertEqual(item["type"], "DCTLUI_SLIDER_FLOAT")
            self.assertEqual(tuple(item[key] for key in ("default", "min", "max", "step")), ranges[name])

    def test_global_shape_controls(self):
        stage = "jc_global_shape"
        self.assertEqual({path.name for path in oracle.GLOBAL_SHAPE_DIR.iterdir()},
                         {filename(stage, locale) for locale in LOCALES})
        shape = (0., -1., 1., .01)
        stops = (0., -2., 2., .01)
        lightness = (45., 10., 160., .1)
        ranges = dict(jContrast=stops, jPivot=lightness, jToe=shape, jShoulder=shape, jSaturationBias=shape,
                      cContrast=stops, cPivot=(.5, .05, .95, .01), cMuted=shape, cVivid=shape,
                      shadowChroma=stops, highlightChroma=stops, cToneCrossover=lightness)
        for locale in LOCALES:
            records = {item["name"]: item for item in controls(oracle.source(stage, locale))}
            self.assertEqual(list(records), [*ranges, "direction"])
            for name, limits in ranges.items():
                self.assertEqual(records[name]["type"], "DCTLUI_SLIDER_FLOAT")
                self.assertEqual(tuple(records[name][key] for key in ("default", "min", "max", "step")), limits)
            direction = next(item for item in controls(oracle.source("jc", locale)) if item["name"] == "direction")
            self.assertEqual(records["direction"], direction)

    def test_integrated_tone_and_chroma_controls(self):
        stage = "jc_tone_fit"
        self.assertEqual({path.name for path in oracle.TONE_FIT_DIR.iterdir()},
                         {filename(stage, locale) for locale in LOCALES})
        c_names = ("cContrast", "cPivot", "cMuted", "cVivid", "shadowChroma", "highlightChroma",
                   "cToneCrossover", "direction")
        for locale in LOCALES:
            tone = {item["name"]: item for item in controls(oracle.source("tone", locale))}
            tone.pop("inputBlack")
            global_jc = {item["name"]: item for item in controls(oracle.source("jc_global_shape", locale))}
            records = {item["name"]: item for item in controls(oracle.source(stage, locale))}
            self.assertEqual(records.keys(), tone.keys() | set(c_names) | {"blackCompression", "hkInfluence"})
            for name, baseline in (*tone.items(), *((name, global_jc[name]) for name in c_names)):
                # In the integrated node the displayed labels may describe both operations.
                for field in baseline.keys() - {"label"}:
                    self.assertEqual(records[name][field], baseline[field])
            for name, limits in (("blackCompression", (0., 0., 2.)), ("hkInfluence", (1., 0., 1.))):
                self.assertEqual(records[name]["type"], "DCTLUI_SLIDER_FLOAT")
                self.assertEqual(tuple(records[name][key] for key in ("default", "min", "max")), limits)

    def test_analytic_variants_have_their_baseline_controls(self):
        for stage, baseline, directory in (("jc_tone_fit_linear_gain", "jc_tone_fit", oracle.TONE_FIT_LINEAR_GAIN_DIR),
                                            ("warp_quadratic_scale", "warp", oracle.WARP_QUADRATIC_SCALE_DIR)):
            self.assertEqual({path.name for path in directory.iterdir()},
                             {filename(stage, locale) for locale in LOCALES})
            for locale in LOCALES:
                with self.subTest(stage=stage, locale=locale):
                    ui = controls(oracle.source(stage, locale))
                    self.assertEqual(ui, controls(oracle.source(baseline, locale)))
                    self.assertLessEqual(sum(item["type"] == "DCTLUI_SLIDER_FLOAT" for item in ui), 64)

    def test_unified_chroma_replaces_both_saturation_adjustments(self):
        self.assertEqual({path.name for path in oracle.TONE_FIT_UNIFIED_CHROMA_DIR.iterdir()},
                         {filename(stage, locale) for stage in TONE_FIT_UNIFIED_CHROMA_PROTOTYPES
                          for locale in LOCALES})
        stops = (0., -4., 4., .01)
        limits = {"cMutedGain": stops, "cVividGain": stops,
                  "cSaturationCrossover": (.5, 0., .99, .01),
                  "shadowChroma": stops, "highlightChroma": stops,
                  "cToneCrossover": (.45, .1, 1.4, .001)}
        for locale in LOCALES:
            with self.subTest(locale=locale):
                baseline = controls(oracle.source("jc_tone_fit_linear_gain", locale))
                removed = {"cContrast", "cPivot", "cMuted", "cVivid", "hkInfluence", "remapFit",
                           "shadowChroma", "highlightChroma", "cToneCrossover"}
                shared = [item for item in baseline if item["name"] not in removed]
                self.assertEqual(next(item for item in baseline if item["name"] == "remapFit")["max"], 6.)
                records = controls(oracle.source("tone_jc", locale))
                overlay = next(item for item in records if item["name"] == "showToneCurve")
                self.assertEqual((overlay["type"], overlay["default"]), ("DCTLUI_CHECK_BOX", 0))
                fit = next(item for item in records if item["name"] == "remapFit")
                self.assertEqual(tuple(fit[key] for key in ("type", "default", "min", "max", "step")),
                                 ("DCTLUI_SLIDER_INT", 0., -2., 2., 1.))
                new_controls = {*limits, "showToneCurve", "remapFit"}
                self.assertEqual([item for item in records if item["name"] not in new_controls], shared)
                adjustment = {item["name"]: item for item in records if item["name"] in limits}
                self.assertEqual(list(adjustment), list(limits))
                for name, item in adjustment.items():
                    self.assertEqual(tuple(item[key] for key in ("type", "default", "min", "max", "step")),
                                     ("DCTLUI_SLIDER_FLOAT", *limits[name]))

    def test_locales_match_numerically_and_declare_unique_translated_controls(self):
        for stage in ALL_STAGES:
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
        for stage in ALL_STAGES:
            for locale in LOCALES:
                with self.subTest(stage=stage, locale=locale):
                    source = oracle.source(stage, locale)
                    self.assertEqual(re.findall(r"transform\(([^)]*)\)", re.sub(r"\s+", "", source)),
                                     [expected])
                    self.assertRegex(entry(source), r"\breturn\s+make_float3\(")

    def test_hk_repair_is_only_bundled_into_xyz_output(self):
        for stage in (*STAGES, *LEGACY_STAGES, *STANDALONE_STAGES, *OVERLAP_PROTOTYPES, *ANCHOR_CENTER_PROTOTYPES, *GAIN_PROTOTYPES,
                      *GLOBAL_SHAPE_PROTOTYPES, *TONE_FIT_PROTOTYPES, *TONE_FIT_LINEAR_GAIN_PROTOTYPES,
                      *TONE_FIT_UNIFIED_CHROMA_PROTOTYPES,
                      *WARP_QUADRATIC_SCALE_PROTOTYPES):
            with self.subTest(stage=stage):
                self.assertEqual("pg_guard(" in body(oracle.source(stage)), stage in ("output_new", "output_legacy"))

    def test_controls_belong_to_their_stage(self):
        expected = {
            "linear_new": {"srcWhite", "globalExposure", "srcX", "srcY", "le", "be", "ls", "bs", "la", "ba"},
            "input_new": set(),
            "warp6": {f"{control}{angle}" for angle in range(30, 360, 60)
                      for control in ("exposureStops", "radialSpread", "radialHueOffset",
                                      "perpendicularSpread", "perpendicularHueOffset")}
                     | {"exposureHalfSaturation", "direction"},
            "tone_stage": {"blackCompression", "inputShadows", "inputMidtones", "inputWhite",
                           "inputHighlights", "remapFit", "peakNits", "direction", "showToneCurve"},
            "adaptation": CENTER | {"adaptanceHalfSaturation", "peakNits", "direction"},
            "appearance": {"mutedGain", "saturationContrast", "saturationPivot", "shadowChroma",
                           "highlightChroma", "cToneCrossover", "cToneWidth", "direction"},
            "tone_jc": {"blackCompression", "inputShadows", "inputMidtones", "inputWhite",
                        "inputHighlights", "remapFit", "peakNits", "cMutedGain", "cVividGain",
                        "cSaturationCrossover", "shadowChroma", "highlightChroma", "cToneCrossover",
                        "direction", "showToneCurve"},
            "warp": WEB | CENTER | {"adaptanceHalfSaturation", "peakNits", "direction"},
            "output_new": {"subtractiveDensity", "densityPivot", "saturationCompression", "saturationKnee",
                           "saturationCeiling"},
        }
        for base in ("linear", "input", "output"):
            expected[base + "_legacy"] = expected[base + "_new"]
        for stage in (*STAGES, *LEGACY_STAGES):
            with self.subTest(stage=stage):
                records = {item["name"]: item for item in oracle.ui(stage)}
                self.assertEqual(records.keys(), expected[stage])
                if stage in ("output_new", "output_legacy"):
                    toggle = records["saturationCompression"]
                    self.assertEqual((toggle["type"], toggle["default"]), ("DCTLUI_CHECK_BOX", 0))
                    if stage == "output_new":
                        values = (("subtractiveDensity", .05, 0., .6), ("densityPivot", .7, .05, 2.),
                                  ("saturationKnee", .7, 0., 2.), ("saturationCeiling", .9, 0., 2.))
                    else:
                        values = (("subtractiveDensity", 0., 0., .6), ("densityPivot", .5, .05, 8.),
                                  ("saturationKnee", .5, 0., 8.), ("saturationCeiling", 1., 0., 8.))
                    for name, default, minimum, maximum in values:
                        fields = ("type", "default", "min", "max", "step")
                        self.assertEqual(tuple(records[name][key] for key in fields),
                                         ("DCTLUI_SLIDER_FLOAT", default, minimum, maximum, .01))
                    self.assertEqual(records["subtractiveDensity"]["label"], "Subtractive Density")
                    self.assertEqual(records["densityPivot"]["label"], "Density Pivot")
                    translated = {item["name"]: item["label"] for item in controls(oracle.source(stage, "zh_HANS"))}
                    self.assertEqual(translated["subtractiveDensity"], "减色法密度")
                    self.assertEqual(translated["densityPivot"], "密度饱和度中点")
                self.assertLessEqual(sum(i["type"] == "DCTLUI_SLIDER_FLOAT" for i in records.values()), 64)
                if "peakNits" in records:
                    self.assertEqual(records["peakNits"]["default"], 1)
                    self.assertEqual(records["peakNits"]["options"][1],
                                     ["500 nits", "1000 nits", "2000 nits", "4000 nits"])
                if "direction" in records:
                    self.assertEqual(records["direction"]["type"], "DCTLUI_COMBO_BOX")
                    self.assertEqual(records["direction"]["default"], 0)
                    self.assertEqual(records["direction"]["options"][1], ["Forward", "Inverse"])

        standalone = {
            "tone": {"inputBlack", "inputShadows", "inputMidtones", "inputWhite", "inputHighlights",
                     "remapFit", "peakNits"},
            "jc": J_C | SHAPE | {"globalChromaGain", "peakNits", "direction"},
        }
        for stage, names in standalone.items():
            with self.subTest(stage=stage):
                records = {item["name"] for item in oracle.ui(stage)}
                self.assertEqual(records, names)

        jc = {item["name"]: item for item in oracle.ui("jc")}
        surface = {item["name"]: item for item in oracle.ui("surface")}
        for name in J_C | SHAPE | {"globalChromaGain"}:
            keys = ("type", "default", "min", "max", "step")
            expected = ("DCTLUI_SLIDER_FLOAT", 0., -2., 2., .01) if name in J_C else tuple(
                surface[name][key] for key in keys)
            self.assertEqual(tuple(jc[name][key] for key in keys), expected)
        warp = {item["name"]: item for item in oracle.ui("warp")}
        self.assertEqual(sum(item["type"] == "DCTLUI_SLIDER_FLOAT" for item in warp.values()), 57)
        for name in WEB:
            item = warp[name]
            if name.startswith("webhueRotation"):
                self.assertEqual((item["type"], item["default"], item["min"], item["max"], item["step"]),
                                 ("DCTLUI_SLIDER_INT", 0, -180, 180, 1))
            elif name.startswith("webhueGap"):
                self.assertEqual((item["type"], item["default"], item["min"], item["max"], item["step"]),
                                 ("DCTLUI_SLIDER_INT", 10, 1, 100, 1))
            elif name.startswith("webchroma"):
                self.assertEqual((item["default"], item["min"], item["max"]), (0, -16, 16))
            else:
                self.assertEqual(item["type"], "DCTLUI_SLIDER_FLOAT")
        translated = {item["name"]: item["label"] for item in controls(oracle.source("warp", "zh_HANS"))}
        self.assertEqual(translated["webhueRotation0"], "阴影色相旋转")
        self.assertEqual(translated["webhueGap34"], "高光蓝品红间隔比例×10")

    def test_prototype_control_ranges_and_defaults(self):
        common = {"lightnessFit", "chromaFit", "peakNits"}
        baseline = {item["name"]: item for item in oracle.ui("lgg")}
        for stage in PROTOTYPES:
            with self.subTest(stage=stage):
                records = {item["name"]: item for item in oracle.ui(stage)}
                expected = LGG | common
                if stage == "lgg_pivot":
                    expected.add("saturationPivot")
                    pivot = records["saturationPivot"]
                    self.assertEqual((pivot["type"], pivot["min"], pivot["max"], pivot["step"]),
                                     ("DCTLUI_SLIDER_FLOAT", .05, 2., .01))
                    self.assertAlmostEqual(pivot["default"], 35. / 75., places=10)
                self.assertEqual(records.keys(), expected)
                for name in common:
                    self.assertEqual(records[name], baseline[name])
                for name in LGG:
                    item = records[name]
                    limit, step = (20, .1) if name.endswith("JLift") else (2, .01)
                    self.assertEqual((item["type"], item["default"], item["min"], item["max"], item["step"]),
                                     ("DCTLUI_SLIDER_FLOAT", 0, -limit, limit, step))
