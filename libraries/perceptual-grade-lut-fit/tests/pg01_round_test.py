"""Rounding is selected on matched 256 holdouts. The 512 chart has no vote."""
import unittest

from color_tools.perceptual_grade_lut_fit import pg01_round as study, pg01_spec as spec


def paired(pivot, changes, hits=None):
    """Vary absolute grade errors over orders of magnitude without changing pair weights."""
    records = []
    for i in range(9):
        candidates = []
        for p in study.grid(pivot):
            percent = changes.get(p, 9. if p != pivot else 0.)
            if isinstance(percent, list):
                percent = percent[i]
            loss = (1. + percent / 100.) * 2.**i
            grade = {"shadow_saturation": "max"} if hits and i < hits.get(p, 0) else {}
            candidates.append(dict(pivot=p, losses=dict(fit=0., holdout=loss, validation=1. / loss),
                                   endpoints=dict(grade=grade, output={"compression_density": "min"})))
        records.append(dict(grade=str(i), mode="xyz" if i < 2 else "aces", candidates=candidates))
    return study.compare(pivot, records)


class RoundingTests(unittest.TestCase):
    def test_neighbor_grids_are_exact_positive_and_deduplicated(self):
        self.assertEqual(study.grid(.229),
                         {.2: .05, .25: .05, .22: .01, .23: .01, .225: .005,
                          study.BASELINE: None, .229: None})
        self.assertEqual(study.grid(.3), {.3: .05, study.BASELINE: None})
        self.assertIn(1.35, study.grid(1.311))
        self.assertNotIn(0., study.grid(.003))
        for p in (0., -1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                study.grid(p)

    def test_equal_grade_ratios_and_maximum_regression(self):
        passing = [1.] * 8 + [10.]
        report = paired(.229, {.2: passing, .25: [-20.] * 8 + [10.01], .22: -5.})
        self.assertEqual(report["pivot"], .2)
        by_pivot = {c["pivot"]: c for c in report["candidates"]}
        self.assertAlmostEqual(by_pivot[.2]["mean"], 2.)
        self.assertAlmostEqual(by_pivot[.2]["worst"], 10.)
        self.assertEqual(by_pivot[.2]["worst_grade"], "8")
        self.assertFalse(by_pivot[.25]["eligible"])

    def test_coarseness_then_grade_endpoints_then_mean_then_distance_then_lower(self):
        self.assertEqual(paired(.229, {.2: 2., .22: -5.}, {.2: 1})["pivot"], .2)
        self.assertEqual(paired(.229, {.2: 2., .25: -5.}, {.25: 1})["pivot"], .2)
        self.assertEqual(paired(.229, {.2: -1., .25: 0.})["pivot"], .2)
        self.assertEqual(paired(.229, {.2: 0., .25: 0.})["pivot"], .25)
        self.assertEqual(paired(.225, {.2: 0., .25: 0.})["pivot"], .2)
        self.assertEqual(paired(.229, {.225: 0.})["pivot"], .225)
        self.assertEqual(paired(.229, {.23: 0., .225: -5.})["pivot"], .23)

    def test_report_without_roundable_pivot_keeps_references(self):
        result = paired(.229, {study.BASELINE: -50.})
        self.assertIsNone(result["pivot"])
        self.assertEqual({c["pivot"] for c in result["candidates"]}, set(study.grid(.229)))
        self.assertEqual(paired(.3, {})["pivot"], .3)

    def test_only_active_nondefault_physical_endpoints_count(self):
        grade = {name: spec.DEFAULTS[name] for name in spec.GRADE_NAMES}
        grade.update(shadow_saturation=-2., highlight_saturation=2., warp_radial_hue_offset_red=-180.,
                     cr_heading=180., warp_neutral_protection=.008)
        output = dict(compression_strength=0., compression_knee=0., compression_density=spec.DENSITY_MIN)
        ends = study.endpoints(dict(grade=grade, output=output))
        self.assertEqual(ends["grade"], {"shadow_saturation": "min", "highlight_saturation": "max"})
        self.assertEqual(ends["output"], {})
        grade["warp_exposure_stops_red"] = .5
        output["compression_strength"] = .5
        ends = study.endpoints(dict(grade=grade, output=output))
        self.assertEqual(ends["grade"]["warp_neutral_protection"], "min")
        self.assertEqual(ends["output"], {"compression_knee": "min", "compression_density": "min"})

    def test_reject_mixed_searches_before_scoring(self):
        info = dict(grade="test", mode="xyz")
        result = dict(search_sha256="stale", inputs=info, budget=list(study.BUDGET), **info)
        with self.assertRaisesRegex(ValueError, "refit inputs"):
            study._check(result, info, "fresh", .229)
