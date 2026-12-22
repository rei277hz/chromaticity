"""The threaded scheduler must leave every start and its optimization path intact."""
import unittest

import jax
import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_batch, alt_model as model, control_convergence
from color_tools.perceptual_grade_lut_fit import control_toning_search as search


class BatchTest(unittest.TestCase):
    def test_parallel_trials(self):
        jax.config.update("jax_cpu_enable_async_dispatch", False)
        d = model.Design(order="TWBNA")
        jobs = search.tasks([d], "xyz", starts=8)[:2]
        inputs = np.random.default_rng(5).uniform(.01, 1., (128, 3))
        training = [(inputs * gain, 20. * inputs, np.full(len(inputs), 1. / len(inputs)))
                    for gain in (1., .4)]
        fit = dict(model.FULL_FIT, max_iterations=3)
        result, usage = alt_batch.solve(training, jobs, "xyz", fit, 2)
        self.assertEqual(usage["threads"], 2)
        self.assertEqual(usage["batch_grades"], 2)
        for rows, trials in zip(training, result, strict=True):
            serial, _ = control_convergence.worker(rows, jobs, "xyz", fit["solver"], fit["max_iterations"],
                                                   trace=False, model=model)
            self.assertEqual([record["start"] for record in trials], [0, 1])
            for index, trial in enumerate(trials):
                original = serial(index)
                for name in ("settings", "jax_loss", "best_unit", "initial_unit", "evaluations", "termination"):
                    self.assertEqual(trial[name], original[name])
