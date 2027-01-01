"""Check the PG 0.1.4 model and the three public Output sliders."""
from collections import Counter
import re
import unittest

from color_tools.perceptual_grade_lut_fit import pg014_spec as spec
from tests.support import oracle
from tests.support.dctl import LOCALES, body, entry, filename


class FixedOutputInterfaceTests(unittest.TestCase):
    def test_resolve_rgb_return(self):
        for locale in LOCALES:
            with self.subTest(locale=locale):
                _, declaration, transform = entry(oracle.source(locale)).partition("__DEVICE__ float3 transform(")
                self.assertTrue(declaration)
                self.assertEqual(re.findall(r"\breturn\b", transform), ["return"])
                self.assertTrue(transform.rstrip().endswith("return make_float3(output.x, output.y, output.z);\n}"))

    def test_localized_files(self):
        self.assertEqual({p.name for p in oracle.DCTL_DIR.iterdir()}, {filename(l) for l in LOCALES})
        for locale in LOCALES:
            source = oracle.source(locale)
            self.assertRegex(source, rf"^// Perceptual Grade \S+ \| {re.escape(spec.MODEL)} \| Linear XYZ D65")
            self.assertIn("pg_output_chart(", source)
            self.assertNotIn("#include", source)
            self.assertNotIn("compression_shape", source)
            self.assertNotIn("ui_compression_knee", source)
            self.assertNotIn("ui_compression_strength", source)
            self.assertNotIn("pg_half_power_excess", source)
            self.assertIn("120%", source)
            self.assertNotIn("shoulder.shape", source)
            self.assertNotIn("pg_ray_position", source)
            self.assertNotIn("PG_RAY_STEPS", source)
            self.assertNotIn("PG_SAT_AXIS", source)
            self.assertNotIn("PG_AXIS_REFERENCE_DISPLACEMENT", source)
            self.assertIn("Rec.709 75%", source)
            self.assertIn("Rec.709 Cb/Cr", source)
            self.assertNotIn("pg_decode_saturation", source)
            self.assertNotIn("ui_shadow_contrast", source)
            self.assertNotIn("ui_input_low_midtones_ev", source)
            self.assertIn("ui_toe_lift_ev", source)
            self.assertNotIn("J_A", source)
            self.assertIn("PG_WARP_HK", source)
            self.assertEqual(spec.WARP_HK, 50.)
            self.assertIn("PG_SATURATION_PIVOT", source)
            output = source.split("float3 pg_output_chart(", 1)[1].split("float3 pg_output_clip(", 1)[0]
            self.assertEqual(output.count("pg_gamut_capacity("), 2)
            self.assertNotIn("PG_WARP_HK", output)
            self.assertNotRegex(output, r"\b(for|while)\s*\(")
            self.assertEqual(body(source), body(oracle.source()))
            self.assertEqual(entry(source), entry(oracle.source()))
            self.assertEqual(entry(source).count("pg_grade("), 1)
            labels = [item["label"] for item in oracle.ui(locale)]
            self.assertEqual(len(labels), len(set(labels)))
            self.assertEqual(re.findall(r'^DEFINE_UI_TOOLTIP\(([^,]+), ".+"\)$', source, re.M), labels)
        for en, zh in zip(oracle.ui(), oracle.ui("zh_HANS"), strict=True):
            self.assertNotEqual(en["label"], zh["label"])

    def test_slider_budget_and_ranges(self):
        numeric = spec.controls()
        names = ["ui_mode", *("ui_" + c["name"] for c in numeric), "ui_clip_negative", "ui_tone_curve_overlay"]
        sliders = names.copy()
        first = names.index("ui_toe_lift_ev")
        sliders[first:first + 6] = [
            "ui_merged_black_level", "ui_toe_lift_ev", "ui_input_midtones_ev",
            "ui_midtone_contrast", "ui_white_contrast", "ui_input_highlights_ev",
        ]
        self.assertEqual(names[-5:-2], ["ui_protection", "ui_compression_reach", "ui_compression_density"])
        self.assertEqual(names[-2:], ["ui_clip_negative", "ui_tone_curve_overlay"])
        for locale in LOCALES:
            rows = oracle.ui(locale)
            source = oracle.source(locale)
            for nits in (*spec.DESTINATIONS.values(), *spec.TONING_NITS):
                self.assertIn(f"{nits:.6g} " + ("nits" if locale == "en" else "尼特"), source)
            self.assertIn(f"{spec.BLACK_ENDPOINT:.6g} J", source)
            self.assertIn(f"{spec.BLACK_START:.6g} J", source)
            self.assertIn(f"M/|J| = {spec.SATURATION_PIVOT:.4g}", source)
            for key in ("ui_shadow_saturation", "ui_highlight_saturation"):
                slider = next(r for r in rows if r["name"] == key)
                self.assertEqual((slider["min"], slider["max"]), (-2., 2.))
                self.assertIn("stops" if locale == "en" else "档", slider["label"])
            self.assertEqual([r["name"] for r in rows], sliders)
            self.assertEqual([r["default"] for r in rows[-5:-2]], [.85, 1., 0.])
            self.assertEqual((rows[-5]["min"], rows[-5]["max"]), (0., .99))
            self.assertEqual((rows[-3]["min"], rows[-3]["max"]), (-.6, 1.))
            self.assertEqual(re.findall(r"\bui_\w+", entry(oracle.source(locale))), names)
            self.assertEqual(Counter(r["type"] for r in rows), {
                "DCTLUI_COMBO_BOX": 1, "DCTLUI_SLIDER_FLOAT": 63,
                "DCTLUI_CHECK_BOX": 2,
            })
            self.assertEqual(rows[0]["options"][0], ["PG_OPEN_FORWARD", "PG_OPEN_INVERSE",
                                                     "PG_FORWARD_AP1", "PG_FORWARD_REC2020", "PG_FORWARD_REC709"])
            self.assertEqual([r["default"] for r in (rows[0], *rows[-2:])], [0.] * 3)
            by_name = {r["name"]: r for r in rows}
            for control in numeric:
                row = by_name["ui_" + control["name"]]
                for field in ("default", "min", "max", "step"):
                    self.assertAlmostEqual(row[field], control[field], delta=1.e-9)

    def test_warp_badges_belong_to_single_hues_only(self):
        badges = "🟥🟨🟩🧊🟦🟪"
        for locale in LOCALES:
            labels = {r["name"]: r["label"] for r in oracle.ui(locale)}
            for index, badge in enumerate(badges):
                for field in spec.WARP_FIELDS:
                    label = labels["ui_" + spec.warp_name(field, index)]
                    if field.startswith("midpoint_"):
                        self.assertTrue(set(badges).isdisjoint(label), label)
                    else:
                        self.assertTrue(label.startswith(badge + " "), label)
            self.assertEqual(labels["ui_warp_neutral_protection"],
                             "Exposure · Protect Gray" if locale == "en" else "曝光 · 中性色保护")
            if locale == "zh_HANS":
                for axis in "ab":
                    self.assertEqual(labels["ui_toning_white_" + axis], "参考白 " + axis)
