"""Check the PG 0.1 model and the three public Output sliders."""
from collections import Counter
import re
import unittest

from color_tools.perceptual_grade_lut_fit import pg01_spec as spec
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
            self.assertNotIn("shoulder.shape", source)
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
        self.assertEqual(names[-5:-2], ["ui_compression_" + k for k in ("strength", "knee", "density")])
        self.assertEqual(names[-2:], ["ui_clip_negative", "ui_tone_curve_overlay"])
        for locale in LOCALES:
            rows = oracle.ui(locale)
            source = oracle.source(locale)
            for nits in (*spec.DESTINATIONS.values(), *spec.TONING_NITS):
                self.assertIn(f"{nits:.6g} " + ("nits" if locale == "en" else "尼特"), source)
            self.assertIn(f"{spec.BLACK_ENDPOINT:.6g} J_A", source)
            self.assertIn(f"{spec.PIVOT:.4g}", source)
            self.assertEqual([r["name"] for r in rows], names)
            self.assertEqual(re.findall(r"\bui_\w+", entry(oracle.source(locale))), names)
            self.assertEqual(Counter(r["type"] for r in rows), {
                "DCTLUI_COMBO_BOX": 1, "DCTLUI_SLIDER_FLOAT": 64,
                "DCTLUI_CHECK_BOX": 2,
            })
            self.assertEqual(rows[0]["options"][0], ["PG_OPEN_FORWARD", "PG_OPEN_INVERSE",
                                                     "PG_FORWARD_AP1", "PG_FORWARD_REC2020", "PG_FORWARD_REC709"])
            self.assertEqual([r["default"] for r in (rows[0], *rows[-2:])], [0.] * 3)
            for row, control in zip(rows[1:-2], numeric, strict=True):
                for field in ("default", "min", "max", "step"):
                    self.assertAlmostEqual(row[field], control[field], delta=1.e-9)
