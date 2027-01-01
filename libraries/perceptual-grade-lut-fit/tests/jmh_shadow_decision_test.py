"""Exercise the shadow screen, promotion gates and deterministic ordering."""
from copy import deepcopy
import unittest

from color_tools.perceptual_grade_lut_fit import jmh_shadow as sh
from color_tools.perceptual_grade_lut_fit import jmh_shadow_decision as decision, jmh_shadow_select as select


def model(key, gain=0., change=0., controls=61):
    rows = [dict(grade=str(i), losses=dict(holdout=dict(mix=1. + change), validation=dict(mix=10.)),
                 travel_status={}) for i in range(9)]
    return dict(id=key, control_count=controls, fits=rows, probes=dict(tone_unique=.5 + gain,
                tone_reach=.5, tint_unique=.5, tint_reach=.5))


class DecisionTests(unittest.TestCase):
    def test_shortlist_covers_each_mechanism(self):
        flat = dict(mean=0., worst=0., grade_hits=0, blocked=0)
        stats = dict.fromkeys(sh.ISOLATED, flat)
        for k in ("t8p5", "s9p5", "l4p25"):
            stats[k] = dict(flat, mean=-1.)
        joint = select.shortlist(stats, joint=False)
        self.assertEqual(len(set(joint) - set(stats)), 11)
        self.assertIn("t8p5+s9p5+l4p25", joint)
        for k in joint:
            sh.design(k)
            stats[k] = flat
        chosen = select.shortlist(stats, joint=True)
        self.assertEqual(len(set(chosen)), 8)
        self.assertIn("s9p5", chosen)
        self.assertIn("t8p5", chosen)
        self.assertEqual(sum("+" in k and sh.components(k)[0] is not None for k in chosen), 2)

    def test_selection_ignores_validation_and_ranks_close_simpler_models(self):
        rows = [model("current"), model("t10", .04, -.08), model("toe", .02, .02, 60)]
        result = decision.decide(rows)
        self.assertEqual(result["selected"], "toe")
        edited = deepcopy(rows)
        edited[2]["fits"][0]["losses"]["validation"]["mix"] = 1.e20
        self.assertEqual(result, decision.decide(edited))
        rows[1]["probes"]["tone_unique"] += .1
        self.assertEqual(decision.decide(rows)["selected"], "t10")

    def test_reject_regression_limit_and_redundancy(self):
        for why in ("mean", "worst", "limit", "gain", "average"):
            row = model("t10", .04)
            if why == "mean":
                row = model("t10", .04, .021)
            if why == "worst":
                row["fits"][0]["losses"]["holdout"]["mix"] = 1.101
            if why == "limit":
                row["fits"][0]["travel_status"]["x"] = dict(scope="grade", status="blocked")
            if why == "gain":
                row = model("t10", .0199)
            if why == "average":
                row["probes"]["tint_reach"] = .45
            self.assertIsNone(decision.decide([model("current"), row])["selected"], why)
        broken = model("t10", .04)
        broken["fits"].pop()
        with self.assertRaises(ValueError):
            decision.decide([model("current"), broken])

    def test_effective_landmarks(self):
        self.assertNotIn("Tone Low Midtones", decision.landmarks(sh.design("toe")))
        merged = decision.landmarks(sh.design("d25+m6"))
        self.assertNotIn("Toning Shadows", merged)
        self.assertIn("25.0%", merged["Shadow Depth position"])
