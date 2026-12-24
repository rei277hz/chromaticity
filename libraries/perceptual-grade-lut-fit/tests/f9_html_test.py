"""Cross-check the displayed curves against the fitted forward model."""
import json
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import f9_html, f9_model


class F9HtmlTest(unittest.TestCase):
    def test_sampled_laws(self):
        for kind in f9_model.BLACKS:
            with self.subTest(kind=kind):
                design = f9_model.Design(black=kind)
                sample, nits, maximum = f9_html.sampler(design.fields())
                settings = dict(zip(design.names(), design.reset, strict=True))
                settings.update(input_shadows_nits=1., input_midtones_nits=1.001, input_highlights_nits=203.6,
                                shadow_contrast=1.5, tone_tangent_stops=1., toning_midtones_a=12.,
                                merged_black_level=maximum, saturation_contrast=1.4, saturation_knee=0.,
                                sqrt_chroma_compression_strength=2., compression_slope=-.5)
                data = sample({"settings": settings})
                json.dumps(data, allow_nan=False)
                self.assertEqual(len(nits), 9)
                self.assertAlmostEqual(data["minimum"], design.floor)
                x, y, knots = data["T"]
                self.assertTrue(np.all(np.diff(x) > 0.))
                self.assertAlmostEqual(x[knots[2]] - x[knots[1]], .1)
                np.testing.assert_allclose(np.asarray(y)[knots], [0., *design.locations[:2], 100., design.locations[7]],
                                           atol=1.e-7)
                x, lift, slope, inverse, joins = data["B"]
                self.assertAlmostEqual(lift[x.index(0.)], maximum, places=6)
                self.assertAlmostEqual(min(slope), design.floor)
                self.assertAlmostEqual(max(inverse), 1. / design.floor)
                self.assertEqual(len(joins), 4 if kind in ("current", "spline") else 3)
                x, a, b, knots = data["N"]
                self.assertAlmostEqual(a[knots[3]], 12.)
                self.assertAlmostEqual(b[knots[3]], 0.)
                c, y, knots = data["S"]
                self.assertAlmostEqual(c[knots[0]], y[knots[0]], places=6)
                for k, j in (("L", 25.), ("H", 100.)):
                    c, result, moved, knots = data[k]
                    self.assertEqual(knots, [0])
                    self.assertLess(result[-1], c[-1])
                    self.assertGreater(moved[-1], j)

    def test_bad_curve(self):
        with self.assertRaisesRegex(ValueError, "ordered"):
            f9_html._series([[0., 0., 1.], [0., 1., 2.]], [0.])
        with self.assertRaisesRegex(ValueError, "Missing"):
            f9_html._series([[0., 1.], [1., 2.]], [.5])

    def test_public_projection(self):
        scores = {k: dict(loss=1., mean_delta_e=.7, p95_delta_e=1., worst_vertex=13) for k in f9_html.PAIRS}
        fit = dict(unit=["private-unit"], starts=[dict(stop="limit", iterations=20, best_unit=["private-point"])],
                   validation_sha256="private-sha", settings={"</script>": 1.}, hits=[], prefix_loss=1., start=0,
                   validation_regions={}, screens=dict(black=dict(passed=True, worst_input=[1., 0., 0.])),
                   **dict.fromkeys(f9_html.PARTS, scores))
        value = f9_html._json(f9_html._metrics(fit))
        for excluded in ("private", "worst_input", "worst_vertex", "</script>"):
            self.assertNotIn(excluded, value)
        self.assertEqual(json.loads(value)["settings"], fit["settings"])

    def test_archive_requires_both_studies(self):
        with self.assertRaisesRegex(ValueError, "complete"):
            f9_html.combined("<html></html>", "<!--switch--><!--archive-->")
