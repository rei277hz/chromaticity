"""Exercise the same report and sampled curves as the standalone B11 viewer."""
import json
from unittest import TestCase

from color_tools.perceptual_grade_lut_fit import b11_view as view


def fixture():
    coordinates = dict(zip(("tone_shadows", "tone_midtones", "tone_peak", "toning_shadows", "toning_low_midtones",
                            "toning_midtones", "toning_highlights", "shadow_transition", "black_endpoint",
                            "saturation_pivot", "saturation_low", "saturation_lower_bend", "saturation_mid",
                            "saturation_upper_bend", "shadow_pivot"), range(1, 16), strict=True))
    landmarks = {k: dict(ev=v, nits=v) for k, v in coordinates.items()}

    def replay(code, n):
        targets, changes = {}, []
        for i in range(9):
            grade = f"test-{i}"
            mode = "aces" if i < 7 else "xyz"
            values = {}
            targets[grade] = dict(mode=mode, values=values)
            for j, weight in enumerate(view.WEIGHTS):
                v = [0., .5, 1.]
                source = [0., 10., 40., 100., 140.]
                actual = [0., float(n + i + j + 1), 50., 100., 150.]
                guides = [[a, a + .01 * n, a + .01 * j] for a in (.25, .5, .75)]
                curves = dict(input=source, output=actual, source=source, actual=actual,
                              guides=dict(v=v, x=guides), effective_levels=[.1, .4, .6, .8, 1.])
                passed = n != 2 or i != 0 or j != 0
                score = {weight: dict(loss=1. + .01 * n)}
                values[weight] = dict(curves=curves, passed=passed, strict_passed=passed and not (n == 1 and i == j == 0),
                                      holdout=score, validation=score,
                                      screens=dict(open_roundtrip=dict(max_error=1.e-8 if passed else 1.e-4)),
                                      audit=dict(controls=dict(example=dict(problematic=False))))
                changes.append(dict(grade=grade, weight=weight, holdout=n, validation=n))
        item = dict(design=dict(seed=n), reset=True, coordinates=coordinates, landmarks=landmarks, eligible=n == 1,
                    reasons=[] if n == 1 else ["Checks failed"], holdout=n, photo=n, validation=n, pressure=0,
                    selection=dict(label="Example </script><i>wrong</i>"), headroom=3., width=.15, curvature=12.,
                    strict_passed_fits=17, passed_fits=18 if n == 1 else 17, against={view.REFERENCE: dict(pairs=changes)})
        row = dict(code=code, design=dict(seed=n), reset=dict(passed=True), targets=targets, chart="chart",
                   validation_chart="validation", budget=[4, 200])
        return item, row

    parent, continuous = replay(view.REFERENCE, 0)
    codes = ["B11-000", "B11-001"]
    valid, first = replay(codes[0], 1)
    failed, second = replay(codes[1], 2)
    report = dict(chart="chart", validation_chart="validation", continuous=parent, ranking=codes,
                  models=dict(zip(codes, (valid, failed), strict=True)),
                  selected=codes[0], closest=codes[0])
    return report, continuous, [first, second]


class ViewTests(TestCase):
    def test_only_passed_pairs_get_plots(self):
        report, continuous, rows = fixture()
        html = view.render(report, continuous, rows)
        self.assertNotIn("<i>wrong", html)
        data = json.loads(html.split('id="study">')[1].split("</script>")[0])
        plots = data["models"]["B11-001"]["frames"]["test-0"]
        self.assertIsNone(plots["photo"]["curves"])
        sample = rows[1]["targets"]["test-0"]["values"]["uniform"]["curves"]
        self.assertEqual(plots["uniform"]["curves"]["tone"], [sample["input"], sample["output"]])
        self.assertEqual(plots["uniform"]["curves"]["guides"], [sample["guides"]["v"], *sample["guides"]["x"]])
        self.assertNotIn('"against"', html)
        report.update(selected=None, closest="B11-001")
        self.assertIn('"selected":null,"first":"B11-001"', view.render(report, continuous, rows))

    def test_reject_stale_report_rows_and_truncated_plots(self):
        report, continuous, rows = fixture()
        for invalid in (rows[1:], rows + [rows[1]], [dict(rows[0], chart="different"), rows[1]],
                        [rows[0], dict(rows[1], design=rows[0]["design"])]):
            with self.assertRaises(ValueError):
                view.render(report, continuous, invalid)
        fit = rows[0]["targets"]["test-3"]["values"]["uniform"]
        fit["holdout"]["uniform"]["loss"] = .25
        with self.assertRaisesRegex(ValueError, "pair scores"):
            view.render(report, continuous, rows)
        fit["curves"]["guides"]["x"][0].pop()
        with self.assertRaisesRegex(ValueError, "plot samples"):
            view.render(report, continuous, rows)
