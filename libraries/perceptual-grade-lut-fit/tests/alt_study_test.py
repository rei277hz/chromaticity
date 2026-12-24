"""Verify mask scope, warm starts, proposal provenance and the simplification margin."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from color_tools.perceptual_grade_lut_fit import alt_dataset, alt_model as model, alt_place, alt_replay
from color_tools.perceptual_grade_lut_fit import alt_report, alt_select, chart_fit, chart_weights, control_hue
from color_tools.perceptual_grade_lut_fit import control_report, control_toning_search as search, linear, xyz


class AlternativeStudyTest(unittest.TestCase):
    def test_merge_replay_masks(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("one", "two", "mismatch"):
                source = root / name
                (source / name).mkdir(parents=True)
                (source / "included.npy").write_bytes(b"other" if name == "mismatch" else b"shared")
                (source / name / "fitted.exr").touch()
                if name == "mismatch":
                    with self.assertRaises(ValueError):
                        alt_report.copy_grade(source, root / "out")
                else:
                    alt_report.copy_grade(source, root / "out")
            self.assertEqual((root / "out" / "included.npy").read_bytes(), b"shared")
            self.assertEqual({x.name for x in (root / "out").iterdir()}, {"included.npy", "one", "two"})

    def test_graded_domain_only(self):
        graded = np.array([[.2, .7, .3], [1.001, .2, .3], [-.001, .9, .7], [0., 0., 0.]])
        xyz_grade = np.tile(graded @ linear.REC709_TO_XYZ_D65.T, (2, 1))
        source = xyz.Chart(np.tile([[-.3, .1, 5.]], (8, 1)), np.zeros(8), np.arange(8) >= 4, ("all",), 1, "test")
        weights = chart_weights._normalize(np.arange(1., 9.), source)
        mass, info = alt_dataset.restrict(source, weights, xyz_grade)
        np.testing.assert_array_equal(mass > 0., [True, False, False, True] * 2)
        self.assertAlmostEqual(info["fit"]["mass"], .5)
        self.assertAlmostEqual(info["holdout"]["mass"], .5)
        restricted = chart_weights._normalize(mass, source)
        scene, _, training = chart_fit.training_inputs(source, xyz_grade, restricted, "aces")
        np.testing.assert_allclose(training, [.2, .8])
        np.testing.assert_allclose(scene, source.pixels[[0, 3]] @ linear.XYZ_D65_TO_AP1.T)
        self.assertEqual(len(chart_fit.training_inputs(source, xyz_grade, weights, "xyz")[0]), 4)
        self.assertEqual(control_report.target_info(alt_dataset.DIRECT, "aces")["stock"], "Direct")
        with self.assertRaises(ValueError):
            control_report.target_info(alt_dataset.DIRECT, "xyz")

    def test_catalog(self):
        counts = {"warp": 19, "tone": 22, "black": 14, "toning": 12, "appearance": 38, "output": 14}
        counts.update(warp_controls=36, tone_sources=2, output_controls=10)
        designs = [model.BASELINE]
        for stage, n in counts.items():
            variants = model.initial(stage)
            self.assertEqual(len(variants), n)
            inherited = set(model.module("warp").OPTIONS) if stage == "warp_controls" else set()
            self.assertEqual({k for d in variants for k in d.ids},
                             set(model.module(stage).OPTIONS) - set(model.SHARED) - inherited)
            designs.extend(variants)
        designs.extend(alt_place.seeds(i)[0] for i in range(4))
        self.assertEqual(len(set(d.key for d in designs)), len(designs))
        for mode in ("xyz", "aces"):
            for d in designs:
                with self.subTest(key=d.key, mode=mode):
                    self.assertEqual(model.Design.read(d.fields()), d)
                    self.assertEqual(len(d.names()), len(set(d.names())))
                    self.assertEqual(len(d.names()), len(d.origin))
                    active = d.mask(mode)
                    self.assertTrue(active[:9].all())
                    self.assertEqual(len(active), len(d.reset))
                    for _, _, z in search.tasks([d], mode, starts=model.STARTS):
                        self.assertTrue(np.all((0. <= z) & (z <= 1.)))
                        self.assertTrue(model.PARENT.certified(model.PARENT.warp_values(z)))
                    settings = np.asarray(model.decode(d.origin, active, d))
                    np.testing.assert_array_equal(settings[~active], d.reset[~active])

    def test_matched_reference(self):
        d = model.BASELINE
        scene = np.array([[0., 0., 0.], [-.1, .3, 1.], [12., 5., 10.], [.1, .2, .3]])
        for mode in ("xyz", "aces"):
            initial = search.tasks([d], mode, starts=model.STARTS)
            previous = search.tasks([control_hue.BASELINE], mode, starts=model.STARTS)
            for (_, _, z), (_, _, ref) in zip(initial, previous, strict=True):
                np.testing.assert_array_equal(z, ref)
            theta = model.decode(z, d.mask(mode), d)
            np.testing.assert_allclose(theta, control_hue.decode(ref, d.mask(mode), control_hue.BASELINE))
            for a, b in zip(model.render(theta, scene, mode=mode, design=d),
                            control_hue.render(theta, scene, mode=mode, design=control_hue.BASELINE), strict=True):
                np.testing.assert_allclose(a, b, atol=1.e-9, rtol=1.e-9)

    def test_selection(self):
        initial = [d for stage in alt_select.INITIAL for d in model.initial(stage)]
        ratios = {d: 1. for d in initial}
        by_id = {d.key: d for d in initial}
        for key in ("power-two", "tone-gap-5", "tone-kernel-rq", "tone-floor-free", "tint-white",
                    "black-endpoint-free", "sat-split", "exposure-2", "density-linear", "peak-smooth",
                    "compensation-half", "compensation-none", "compensation-quadratic"):
            ratios[by_id[key]] = .98
        for key in ("compensation-half", "compensation-none", "compensation-quadratic"):
            self.assertTrue(alt_select.diagnostic(by_id[key]))
        layouts = alt_select.reductions(ratios)
        self.assertEqual(len(layouts), 5)
        self.assertTrue(all("power-two" in d.ids for d in layouts))
        self.assertEqual(alt_select.batches(layouts, "xyz"), [None] * 5)
        stacks = alt_select.families(ratios)
        self.assertTrue(any(set(d.ids) == {"exposure-2", "density-linear"} for d in stacks))
        self.assertTrue(any(set(d.ids) == {"tone-kernel-rq", "tone-gap-5"} for d in stacks))
        self.assertFalse(any(alt_select.diagnostic(d) for d in [*stacks, *alt_select.combined(ratios)]))
        with self.assertRaises(ValueError):
            model.Design.make({"tone": ["tone-width-local", "tone-kernel-rq"]})
        with self.assertRaises(ValueError):
            model.Design.make({"tone": ["tone-peak-shared"]})
        with self.assertRaises(ValueError):
            alt_place.choose([])

    def test_matched_appearance_pairs(self):
        values = {"sat-unified": .5, "sat-split": .6, "sat-dual": .9, "sat-smooth": .91,
                  "sat-gain": .93, "comp-asinh": .94, "comp-knee-low": .96, "comp-slope-zero": .95}
        ratios = {d: values.get(d.key, 1.) for d in model.initial("appearance")}
        selected = alt_select.appearance_pairs(ratios)
        keys = {frozenset(d.ids) for d in selected}
        self.assertEqual(len(keys), 25)
        self.assertIn(frozenset(("sat-none", "comp-off")), keys)
        for sat in ("sat-dual", "sat-smooth", "sat-gain"):
            for comp in ("comp-asinh", "comp-slope-zero", "comp-knee-low"):
                self.assertIn(frozenset((sat, comp)), keys)
                self.assertIn(frozenset((sat, comp, "compression-first")), keys)
        self.assertLessEqual(len(alt_select.families(ratios)), 41)

    def test_control_counts_and_band(self):
        designs = [model.BASELINE, model.Design.make({"output": ["power-one"]}),
                   model.Design.make({"toning": ["tint-white"]})]
        rows = [{"design": d.key, "eligible": True, "mean_change_pct": {"holdout": v}}
                for d, v in zip(designs, [0., 2.99, 3.01], strict=True)]
        selection = alt_report.choose(rows, {d.key: d for d in designs})
        self.assertEqual(selection["recommended"], "power-one")
        self.assertEqual([r["in_band"] for r in rows], [True, True, False])
        rows[1]["eligible"] = False
        self.assertEqual(alt_report.choose(rows, {d.key: d for d in designs})["recommended"], "reference")

    def test_export_actual_ev(self):
        d = model.Design.make({"warp": ["exposure-2"]})
        settings = dict.fromkeys(d.names(), .4)
        winner = {"settings": settings, "curves": {"neutral_output_ucs": []}}
        alt_replay.physical_settings({"winner": winner}, d)
        self.assertAlmostEqual(winner["settings"]["warp_exposure_stops_blue"], 1.6)
        self.assertEqual(winner["settings"]["toning_white_a"], .4)

    def test_refine_and_interleaving(self):
        with_order = model.Design(order="XTBNAE")
        with_output = model.Design.make({"output": ["rgc-master-half"]}, order=with_order.order)
        candidates = [with_order, with_output, model.BASELINE, model.Design(order="TWBNA")]
        self.assertTrue(alt_select.applies(with_output, "xyz"))
        info = {d.key: alt_report.describe(d, "orders") for d in candidates}
        self.assertIn("Exposure", info[with_order.key]["description"])
        report = {"designs": info, "best_eligible": with_order.key, "recommended": with_output.key,
                  "ranking": [{"design": d.key, "eligible": i < 3, "mean_change_pct": {"holdout": float(i)}}
                              for i, d in enumerate(candidates)]}
        selected = alt_select.designs("refine", alt_select.finalists(report))
        self.assertEqual(selected, [model.BASELINE, with_order, with_output])
        for mode in ("xyz", "aces"):
            jobs = search.tasks(selected, mode, starts=model.REFINE_STARTS)
            self.assertEqual(len(jobs), 3 * model.REFINE_STARTS)
            for d, _, z in jobs:
                self.assertTrue(model.PARENT.certified(model.PARENT.warp_values(z)))
                self.assertTrue(d.mask(mode)[:9].all())

