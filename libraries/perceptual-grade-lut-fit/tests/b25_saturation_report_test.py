"""Check that saturation choices use matched open-grade replays and slider travel."""
from copy import deepcopy
import unittest

from color_tools.perceptual_grade_lut_fit import b25_model, b25_saturation_model as model
from color_tools.perceptual_grade_lut_fit import b25_saturation_report as report


def diagnostic(d, split):
    names = [d.names()[i] for i in (model.CONTRAST, model.GAIN, model.PIVOT) if d.mask("xyz")[i]]
    response = {name: dict(travel_passed=True, physical_travel=[.5, .5], effective_travel=[.55, .45],
                           rms_per_percent=.001, peak_per_percent=.005, span_rms=.1,
                           negligible_span=False, status="active") for name in names}
    curve = dict(input=[0., .5, 1.], output=[0., .6, 1.], ja_gain=[1., 1., None],
                 min_slope=.8, max_slope=1.2, endpoint_error=0.)
    overlap = [dict(first=names[0], second=names[1], cosine=.625)]
    data = dict(split=split, response=response, curve=curve, pivot=.5, below_pivot=.8, supported_pixels=4,
                bins=list(report.diagnostics.BINS), photo_mass=[.1, .2, .3, .2, .1, .1], effective_samples=3.5,
                response_cosines=overlap)
    if getattr(d, "saturation_variant", None) == report.LGG_VARIANTS[-1]:
        data.update(anchors=list(model.LGG_ANCHORS), photo_mass_below_anchors=[.3, .7], pivot=None, below_pivot=None)
        curve["slider_response"] = {k: [0., .01, 0.] for k in names}
    return data


def records(*, lgg=False):
    original = b25_model.design()
    variants = report.LGG_VARIANTS if lgg else report.VARIANTS
    designs = (report.A02_1000, original, *(model.design_from(original, v) for v in variants[2:]))
    inputs = [dict(grade=grade, mode="xyz", recipe="B22", photo_count=100, objective="photo",
                   weights_sha256="weights", corpus_sha256="corpus", chart_sha256="training", grade_sha256=grade)
              for grade in report.GRADES]
    rows, validations, measurements = [], [], []
    for i, (variant, design) in enumerate(zip(variants, designs, strict=True)):
        data = dict(variant=variant, design=design.fields(), code=report.A02_CODE if not i else design.key)
        scores, audit, measured, rows_256 = {}, [], {}, []
        for j, info in enumerate(inputs):
            grade = info["grade"]
            # The diagnostic pivot wins on error. The rational J_A law still
            # improves on B25 in the mean, despite a regression on grade 2.
            ratio = ((1., .9, .83) if lgg else (1., .9, .5, (.7, .95)[j], .87))[i]
            loss = ratio * (1. + 9. * j)
            meta = dict(info, chart_sha256="independent", grade_sha256=grade + "-512")
            scores[grade] = dict(inputs=meta, validation=loss, uniform_validation=loss * 2.)
            unit, settings = [.5, .5], {}
            if i:
                holdout = diagnostic(design, "holdout")
                measured[grade] = dict(unit=unit, inputs=info, validation_inputs=meta,
                                       saturation_diagnostics=holdout,
                                       saturation_diagnostics_512=diagnostic(design, "validation"))
                settings = {k: .4 for k in holdout["response"]}
                audit.append(dict(grade=grade, travel={k: dict(status="interior") for k in settings},
                                  roundtrip=dict(failures=0)))
            rows_256.append(dict(grade=grade, mode="xyz", unit=unit, controls=dict(grade=settings),
                                 normalizer=1., fit=loss, uniform_fit=loss * 2., holdout=loss, uniform_holdout=loss * 2.))
        checks = dict(grade_endpoints=0, grade_blocked=0, roundtrip_failures=0, grades=audit, failures=[])
        if lgg and i:
            checks.update(failures=["regional curvature"], regional=dict(peak_curvature=15.668))
        rows.append(dict(data, inputs=inputs, budget=[4, 200], grades=rows_256, audit=checks))
        validations.append(dict(data, grades=scores))
        if i:
            measurements.append(dict(data, grades=measured))
    return rows, validations, measurements


class SaturationReportTests(unittest.TestCase):
    def test_paired_means_disagreement_and_diagnostic_only_pivot(self):
        result = report.collect(*records())
        first = report.UNIFIED[0]
        self.assertEqual(result["recommended"], first)
        self.assertNotIn(report.PIVOT, result["decisions"])
        self.assertEqual(result["decisions"][first]["disagreements"], ["holdout", "validation"])
        row = result["models"][first]
        for key in report.METRICS:
            self.assertAlmostEqual(row["against"][report.BASELINE][key], -17.5)
        self.assertAlmostEqual(row["mean_loss"]["validation"], 5.1)
        summary = "\n".join(report.summary(result))
        self.assertIn("The two grades disagree", summary)
        self.assertIn("Independent 512", summary)
        self.assertIn("saturation_pivot", summary)
        plot = "\n".join(report.plot(result))
        self.assertEqual(plot.count("<svg "), 4)
        self.assertEqual(plot.count("<polyline "), 16)
        self.assertNotIn("None", plot)

    def test_both_means_and_both_grades_must_pass(self):
        rows, validations, measurements = records()
        validations[-1]["grades"][report.GRADES[0]]["validation"] = 1.2
        diagnostic = measurements[-2]["grades"][report.GRADES[1]]
        diagnostic["saturation_diagnostics"]["response"]["saturation_pivot"]["travel_passed"] = False
        result = report.collect(rows, validations, measurements)
        self.assertIsNone(result["recommended"])
        failures = result["decisions"][report.UNIFIED[0]]["failures"]
        self.assertIn("saturation_pivot lacks 5% travel", failures[0])
        rows[-2]["audit"]["grade_blocked"] = 1
        diagnostic["saturation_diagnostics"]["response"]["saturation_pivot"]["travel_passed"] = True
        self.assertIsNone(report.collect(rows, validations, measurements)["recommended"])

    def test_independent_travel_is_descriptive_and_no_minimum_accuracy_gain(self):
        rows, validations, measurements = records()
        rows[-2]["audit"]["failures"] = ["neutral reset"]
        for grade, row in zip(report.GRADES, rows[-1]["grades"], strict=True):
            row["holdout"] *= .899999 / .87
            diagnostics = measurements[-1]["grades"][grade]["saturation_diagnostics_512"]
            diagnostics["response"]["saturation_pivot"]["travel_passed"] = False
        self.assertEqual(report.collect(rows, validations, measurements)["recommended"], report.UNIFIED[1])

    def test_weak_pivot_cannot_pass_on_fractional_travel_alone(self):
        rows, validations, measurements = records()
        for measured in measurements[-2:]:
            response = measured["grades"][report.GRADES[0]]["saturation_diagnostics"]["response"]["saturation_pivot"]
            response.update(travel_passed=True, negligible_span=True)
        result = report.collect(rows, validations, measurements)
        self.assertIsNone(result["recommended"])
        self.assertTrue(all("saturation_pivot has negligible response" in d["failures"][0]
                            for d in result["decisions"].values()))

    def test_reject_mismatched_inputs(self):
        rows, validations, measurements = records()
        changed = deepcopy(validations)
        changed[-1]["grades"][report.GRADES[0]]["inputs"]["weights_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "independent chart"):
            report.collect(rows, changed, measurements)
        bad = deepcopy(measurements)
        bad[-1]["grades"][report.GRADES[1]]["unit"] = [.75, .5]
        with self.assertRaisesRegex(ValueError, "different fitted Grade"):
            report.collect(rows, validations, bad)
        measurements[-2], measurements[-1] = measurements[-1], measurements[-2]
        with self.assertRaisesRegex(ValueError, "saturation law"):
            report.collect(rows, validations, measurements)

    def test_lgg_preview_and_shared_curvature_warning(self):
        result = report.collect(*records(lgg=True), lgg=True)
        self.assertEqual(result["recommended"], report.LGG)
        self.assertEqual(result["decisions"][report.LGG]["failures"], [])
        self.assertEqual(tuple(result["models"]), report.LGG_LABELS)
        summary = "\n".join(report.summary(result))
        self.assertIn("for a Blender preview", summary)
        self.assertIn("peak curvature of 15.668", summary)
        self.assertIn("Weighted response overlap", summary)
        self.assertIn("+0.625", summary)
        plot = "\n".join(report.plot(result))
        self.assertEqual(plot.count("<svg "), 4)
        self.assertEqual(plot.count("<polyline "), 10)
        self.assertEqual(plot.count(">Gamma</span>"), 2)
        self.assertIn("landmark at q = 0.15", plot)

    def test_lgg_gate_rejects_accuracy_travel_and_new_curvature_failures(self):
        rows, validations, measurements = records(lgg=True)
        grade = report.GRADES[0]
        validations[-1]["grades"][grade]["validation"] *= 2.
        response = measurements[-1]["grades"][grade]["saturation_diagnostics"]["response"]
        response["saturation_lift_stops"]["travel_passed"] = False
        rows[-1]["audit"]["regional"]["peak_curvature"] = 16.0
        result = report.collect(rows, validations, measurements, lgg=True)
        self.assertIsNone(result["recommended"])
        self.assertEqual(result["decisions"][report.LGG]["failures"], [
            "regional curvature",
            f"{grade} saturation_lift_stops lacks 5% travel",
            "No mean validation improvement over continuous B25",
        ])

    def test_lgg_rejects_mismatched_curve_sampling(self):
        rows, validations, measurements = records(lgg=True)
        record = measurements[-1]["grades"][report.GRADES[0]]
        for key in report.DIAGNOSTICS:
            record[key]["curve"]["slider_response"]["saturation_gain_stops"].pop()
        with self.assertRaisesRegex(ValueError, "LGG control response"):
            report.collect(rows, validations, measurements, lgg=True)


if __name__ == "__main__":
    unittest.main()
