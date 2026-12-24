"""Matched search budgets, family coverage and boundary-driven retries."""
from unittest import TestCase, mock

from color_tools.perceptual_grade_lut_fit import f9_fit, f9_layout as layout, f9_model as model, f9_search
from color_tools.perceptual_grade_lut_fit import control_toning_search


class SearchTest(TestCase):
    def test_reference_and_individual_probes(self):
        probes = f9_fit.experiments()
        self.assertEqual(len(probes), 41)
        self.assertEqual(len(set(d for _, d in probes)), 41)
        self.assertEqual(probes[0][1], model.BASELINE)
        self.assertEqual([d.ranges[0] for _, d in probes if d.ranges], list(model.RANGES))
        scores = [dict(design=d.fields(), change=-i) for i, (_, d) in enumerate(probes)]
        proposals = f9_search.proposals(scores)
        self.assertLessEqual(len(proposals), 25)
        self.assertEqual(sum(p["fixed"] for p in proposals), 1)
        self.assertEqual(sum(p["continuous"] for p in proposals), 1)
        options = [model.Design.read(p["design"]) for p in proposals]
        self.assertEqual(set(d.black for d in options), set(model.BLACKS))
        self.assertEqual(set(d.ties for d in options), set(layout.TIES))
        self.assertTrue(any(len(d.ranges) == 2 for d in options))
        self.assertEqual(f9_fit.design_for("final", 0, None), model.BASELINE)

    def test_matched_start_prefix(self):
        for mode in ("xyz", "aces"):
            short, final = (control_toning_search.tasks([model.BASELINE], mode, starts=n) for n in (32, 64))
            for (_, i, a), (_, j, b) in zip(short, final[:32], strict=True):
                self.assertEqual(i, j)
                self.assertTrue((a == b).all())

    def test_soft_and_hard_limits(self):
        spec = dict(name="control", design=model.BASELINE.fields(), fixed=False, continuous=False)

        def measure(rows, d, steps, **kwargs):
            v = [*model.LOCATIONS, *model.SHAPES]
            v[index] = endpoint
            d = layout.updated(d, v)
            return d, dict(ratio=1., boundaries=layout.boundaries(d, expanded=kwargs["expanded"]), units=[])

        with mock.patch.object(f9_search.f9_place, "joint", side_effect=measure):
            index, endpoint = 6, 80.
            report = f9_search.placement([], spec, 1)
            self.assertEqual(len(report["placements"]), 20)
            self.assertTrue(report["best"]["placement"]["expanded"])
            self.assertEqual(report["best"]["placement"]["boundaries"], [])
            index, endpoint = 5, 100.
            report = f9_search.placement([], spec, 1)
            self.assertEqual(len(report["placements"]), 10)
            self.assertEqual(report["best"]["placement"]["boundaries"], ["shadow_transition"])

