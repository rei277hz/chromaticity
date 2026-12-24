"""Synthetic offline report with changed controls, a grade guard and a diagnostic."""
import json
import unittest

from color_tools.perceptual_grade_lut_fit import alt_html


def example(*, refined=False):
    stages = ["warp", "tone", "black", "toning", "appearance", "output"]
    orders = {"reordered": "TBWNA", "split": "HDTBENSC", "combined": "XNTBEA"}
    keys = ["reference", *stages, *orders]
    targets = {"open": {"mode": "xyz", "stock": "A"},
               "film": {"mode": "aces", "stock": "B", "exposure_ev": -1},
               "ev0-2383fix": {"mode": "aces", "stock": "Direct", "exposure_ev": 0, "filter": {
                   "rule": "Graded Rec.709 channels in [0, 1].",
                   "fit": {"pixels": 32768, "retained": 26111, "supported": 128, "mass": .758},
                   "holdout": {"pixels": 32768, "retained": 26112, "supported": 127, "mass": .765},
               }}}
    targets["film"]["filter"] = targets["ev0-2383fix"]["filter"]
    designs, ranking = {}, []
    for i, key in enumerate(keys):
        if refined and key not in ("split", "combined"):
            continue
        order = orders.get(key, "WTBNA")
        edited = "output" if key == "reordered" else key
        groups = {edited: [edited]} if edited in stages else {}
        change = [0., -1., -4., -6., -5., 6., -2., -1.1, -4.4, -3.4][i]
        designs[key] = {"groups": groups, "order": order, "constants": {}, "label": key.title(), "phase": "screen",
                        "description": "A </script> label", "diagnostic": key == "black"}
        changes = {}
        for name, t in targets.items():
            shift = 0. if t["mode"] == "xyz" and key == "output" else change
            changes[name] = {"fit": shift, "holdout": shift}
            metrics = {"loss": 1. + shift / 100., "mean_delta_e": .5, "p95_delta_e": 1.5}
            region = dict(metrics, loss_share=.4, loss_fractions={"lightness": .3, "chroma": .1, "hue": .6})
            starts = [{"start": s, "termination": "iteration limit", "iterations": 25,
                       "fit": metrics, "holdout": metrics, "best_unit": [1.]} for s in range(2)]
            # Use an unrelated dictionary order so the explorer needs the actual pipeline.
            shown = sorted([*(alt_html._PARTS[c] for c in order), "follow"])
            if t["mode"] == "aces":
                shown.append("output")
            winner = dict(starts[0], settings={"visible": shift, "unused": 1.},
                          bounds={"upper": ["visible"], "lower": []}, holdout=dict(metrics, groups={"Dark": region}),
                          screens={s: {"passed": True, "max_error": 0.} for s in shown},
                          curves={s: {"shift": [[0., .1, 1.], [1., 1. + i, 2.]],
                                      "slope": [[0., 1.], [3., 3.]]} for s in shown})
            for s in set(shown) & {"saturation", "compression", "appearance"}:
                series = winner["curves"][s]
                series["Final chroma"] = series.pop("shift")
                series["Lightness shift"] = series.pop("slope")
                if s == "appearance":
                    series["Before compression"] = [[0., 1.], [0., 2.]]
            t.setdefault("designs", {})[key] = {"active": ["visible"], "winner": winner, "starts": starts}
        eligible = key not in ("black", "appearance")
        ranking.append({"design": key, "controls": {"xyz": i + 1, "aces": i + 3},
                        "eligible": eligible, "cost": i - 1, "changes_pct": changes, "in_band": eligible and change < -3.,
                        "reasons": [] if eligible else ["Diagnostic" if key == "black" else "Regression"],
                        "display_change_pct": change, "mean_change_pct": {"holdout": sum(
                            v["holdout"] for v in changes.values()) / len(targets)}})
    return {"targets": targets, "designs": designs, "ranking": ranking, "stages": stages,
            "best": "split" if refined else "black", "recommended": "combined" if refined else "tone",
            "best_eligible": "split" if refined else "toning", "search": {
                "starts": 2, "max_iterations": 25, "solver": "scaled"}}


class ReportTest(unittest.TestCase):
    def test_offline_report(self):
        page = alt_html.explore(example())
        self.assertTrue(page.startswith("<!doctype html>"))
        self.assertNotIn("https://", page)
        self.assertNotIn("best_unit", page)
        self.assertNotIn('"unused"', page)
        self.assertIn("3% band", page)
        self.assertIn("5% on any grade", page)
        self.assertIn('data-pick="tone"', page)
        data = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
        self.assertEqual(data["designs"]["reference"]["description"], "A </script> label")
        self.assertNotIn("output", data["targets"]["open"]["fits"])
        self.assertEqual(data["targets"]["open"]["fits"]["reordered"]["settings"]["visible"], -1.1)
        self.assertEqual(data["designs"]["split"]["order"], "HDTBENSC")
        self.assertIn('id="order"', page)
        self.assertIn('id="pipeline"', page)
        self.assertEqual(len(data["axes"]), 2)
        direct = data["targets"]["ev0-2383fix"]
        self.assertEqual(direct["label"], "Direct 2383")
        self.assertEqual(direct["filter"]["holdout"]["supported"], 127)
        self.assertIsNone(data["targets"]["open"]["filter"])
        item = data["targets"]["film"]["fits"]["output"]
        self.assertEqual(item["settings"], {"visible": -2.})
        self.assertEqual(item["regions"]["Dark"]["share"], .4)
        self.assertEqual(item["curves"]["output"]["slope"][1], [3., 3.])

    def test_refined_report_with_only_stage_orders(self):
        page = alt_html.explore(example(refined=True))
        data = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
        self.assertEqual(set(data["designs"]), {"split", "combined"})
        self.assertEqual(data["targets"]["open"]["fits"].keys(), data["designs"].keys())
        self.assertEqual(data["parts"]["X"], "hue_density")
        self.assertNotIn("appearance", data["targets"]["film"]["fits"]["split"]["curves"])

    def test_legacy_order_defaults_to_reference(self):
        fixture = example()
        del fixture["designs"]["output"]["order"]
        data = alt_html._payload(fixture)
        self.assertEqual(data["designs"]["output"]["order"], "WTBNA")
        self.assertNotIn("output", data["targets"]["open"]["fits"])

    def test_failed_screen_does_not_hide_valid_rows(self):
        data = example()
        winner = data["targets"]["film"]["designs"]["tone"]["winner"]
        winner["screens"]["tone"] = {"passed": False, "max_error": None}
        winner["curves"]["tone"]["shift"][1][1] = None
        content = alt_html.explore(data)
        self.assertIn('"passed":false', content)
        self.assertIn('"passed":true', content)
        self.assertIn('"max_error":null', content)
