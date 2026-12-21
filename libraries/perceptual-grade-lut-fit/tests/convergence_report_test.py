"""Training-only budget selection and independent quality gates for both designs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import (
    chart_fit, control_convergence as bench, control_convergence_report as report,
    control_protection as study, control_toning_search as search, optimizer, xyz,
)


def example(name, threshold, *, width=8):
    limit = bench.LIMITS[name]

    def point(step):
        return {**dict.fromkeys(report.COSTS, 0), "iterations": step, "evaluations": step + 1,
                "seconds": .5 * (step + 1), "jax_loss": 1. if step >= threshold else 1.03,
                "projected_gradient": .5}

    return {"records": [{**point(limit), "start": 0, "max_iterations": limit,
                         "trace": [point(b) for b in bench.CHECKPOINTS if b <= limit]} for _ in range(width)]}


def fixture():
    reset = dict.fromkeys(range(8), 3.)
    actions = {
        name: {d.key: {grade: example(name, start + 10 * i) for grade in reset} for i, d in enumerate(bench.DESIGNS)}
        for name, start in zip(bench.LIMITS, (1490, 90, 30), strict=True)
    }
    selected, _ = report.lock(actions, reset)
    for r in selected.values():
        for grades in r["designs"].values():
            for grade in grades.values():
                grade["holdout"] = 1.
    return selected


class ConvergenceReportTest(unittest.TestCase):
    def test_locked_replay_and_holdout_isolation(self):
        pixels = np.linspace(.01, .28, 8)[:, None] * xyz.WHITE
        mask = np.arange(len(pixels)) % 2 == 0
        weights = np.arange(1., len(pixels) + 1.)
        source = xyz.Chart(pixels, None, mask, (), 0, "fixture")
        target = 1.2 * pixels
        training = chart_fit.training_inputs(source, target, weights, "xyz")
        scene, coords, mass = training
        actions = {name: {} for name in bench.LIMITS}
        for d in bench.DESIGNS:
            _, colors = study.render(d.reset, scene, mode="xyz", design=d)
            reset = optimizer.replay_loss(np.asarray(colors) - coords, mass)
            for name, limit in bench.LIMITS.items():
                r = example(name, 1, width=1)
                record = r["records"][0]
                for point in [record, *record["trace"]]:
                    point.update(best_unit=d.origin.tolist(), jax_loss=reset)
                actions[name][d.key] = {"test": r}
        selected, _ = report.lock(actions, {"test": reset + .1})
        winners = selected["scaled"]["designs"][study.BASELINE.key]["test"]
        report.replay(actions, selected, {"test": ("xyz", target)}, source, weights)
        old = winners.copy()
        target[mask] *= 2.
        again, _ = report.lock(actions, {"test": reset + .1})
        report.replay(actions, again, {"test": ("xyz", target)}, source, weights)
        new = again["scaled"]["designs"][study.BASELINE.key]["test"]
        self.assertEqual(selected["scaled"]["budget"], again["scaled"]["budget"])
        self.assertNotEqual(old.pop("holdout"), new.pop("holdout"))
        self.assertEqual(old, new)
        target[~mask] *= .5
        with self.assertRaisesRegex(ValueError, "training replay"):
            report.replay(actions, again, {"test": ("xyz", target)}, source, weights)

    def test_gates_do_not_pool_designs_or_rescue_failed_holdout(self):
        rows = fixture()
        self.assertEqual(rows["scaled"]["budget"], 100)
        self.assertEqual(rows["gauss-newton"]["budget"], 40)
        self.assertEqual(report.qualify(rows), "gauss-newton")
        grades = rows["gauss-newton"]["designs"][bench.DESIGNS[1].key]
        grades[2]["holdout"] = 1.02
        self.assertEqual(report.qualify(rows), "gauss-newton")
        grades[2]["holdout"] = 1.021
        self.assertEqual(report.qualify(rows), "scaled")
        for r in grades.values():
            r["holdout"] = 1.006
        self.assertEqual(report.qualify(rows), "scaled")
        self.assertEqual(rows["gauss-newton"]["budget"], 40)
        rows["scaled"]["speedup"] = 1.499
        self.assertIsNone(report.qualify(rows))
        rows["scaled"]["speedup"] = 1.5
        self.assertEqual(report.qualify(rows), "scaled")
        rows["scaled"]["nonfinite_trials"] = 1
        self.assertIsNone(report.qualify(rows))
        rows["scaled"]["nonfinite_trials"] = 0
        rows["scaled"]["iterations"] = rows["reference"]["iterations"]
        self.assertIsNone(report.qualify(rows))

    def test_reset_and_early_termination(self):
        record = example("scaled", 20)["records"][0]
        record.update(record["trace"][bench.CHECKPOINTS.index(10)])
        record["seconds"] += 1.
        self.assertEqual(report.checkpoint(record, 10)["seconds"], 5.5)
        self.assertEqual(report.checkpoint(record, 20)["seconds"], 6.5)
        out = report.aggregate([record], 1.03, 20)
        self.assertIsNone(out["start"])
        self.assertEqual(out["iterations"], 10)

    def test_read_rejects_changed_draws_and_missing_trace(self):
        d = study.BASELINE
        source = xyz.Chart(np.zeros((2, 3)), None, np.array([False, True]), (), 1, "chart")
        profile = {"weights_sha256": "profile"}
        with TemporaryDirectory() as temp:
            file = Path(temp) / "trials.json"
            grade = Path(temp) / "grade.exr"
            grade.touch()
            data = search.metadata(grade, source, profile, "xyz", [d], starts=study.STARTS)
            sampled = example("reference", 10, width=study.STARTS)
            data.update(sampled, solver="reference", training_rows=1)
            for record, (_, i, z) in zip(data["records"], search.tasks([d], "xyz", starts=study.STARTS), strict=True):
                record.update(start=i, initial_unit=z.tolist(), solver="reference", design=d.key)
                for p in [record, *record["trace"]]:
                    p["best_unit"] = z.tolist()

            def read():
                file.write_text(json.dumps(data))
                return report.read_action(file, "reference", d, grade, source, profile, "xyz", 1)

            self.assertEqual(len(read()["records"]), study.STARTS)
            first = data["records"][0]
            first["start"] = 1
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                read()
            first["start"] = 0
            first["trace"].pop(0)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                read()
