"""B21 reviewer workload, coverage and blind presentation."""
from collections import Counter
from itertools import combinations_with_replacement, groupby
import unittest

from color_tools.perceptual_grade_lut_fit import b21_selection as selection


def case(scene, name, variant="plus", view="AgX", preset="reference", designs=("a", "b"), direct=False):
    candidate = f"{scene}/{name}/{variant}/{view}/{preset}"
    return dict(source=str(scene), cohort="ACES graded" if scene % 3 == 2 else "SRIC",
                comparison=name, view=view, preset=preset, roles=[variant, "reference"],
                candidate=candidate, stimulus=candidate, designs=list(designs), direct=direct,
                variant=variant, density=0., frame_fraction=.05, local_fraction=.7)


def vote(row, choice="left", reserved=False):
    return dict(row, choice=choice, reserved=reserved, notes="", round=1)


class SelectionTests(unittest.TestCase):
    def test_round_summary_uses_entering_leaders_and_keeps_comments(self):
        first = dict(vote(case(0, "pair")), notes="artifact")
        second = [dict(vote(case(1, "ab", direct=True), "Same"), round=2),
                  dict(vote(case(2, "bc", designs=("b", "c"), direct=True), "right"), round=2)]
        report = selection.report(second + [first])
        summary = report["by_round"][2]
        self.assertEqual(summary["entering_leaders"], ["a", "b"])
        self.assertEqual(summary["head_to_head"]["pairs"], 1)
        self.assertEqual(summary["head_to_head"]["same"], 1)
        self.assertEqual(summary["preferences"], 1)
        self.assertEqual(summary["outgoing_leaders"], report["finalists"])
        self.assertEqual(report["by_design"]["a"]["wins"], 1)
        self.assertEqual(report["leaders_without_feedback_scenes"], ["c", "b"])

    def test_geometry_summary_separates_gamut_and_direction(self):
        rows = [
            vote(dict(case(1, "b16-geometry", view="AgX"), density=.35)),
            vote(dict(case(1, "b17-geometry", view="ACES"), density=-.35), "right"),
            vote(dict(case(2, "b17-geometry", view="ACES"), density=-.35), "Neither"),
            vote(dict(case(3, "b18-pivot-geometry", view="OpenDRT"), density=-.35), "Same"),
            vote(case(4, "direct", direct=True)),
        ]
        grouped = selection.report(rows)["controlled"]["geometry"]
        self.assertEqual(grouped["total"], dict(left=1, right=1, same=1, neither=1,
                                                scenes=3, scene_left=0, scene_right=0, scene_tie=3))
        self.assertEqual(grouped["density_and_gamut"]["-0.35/ap1"]["right"], 1)
        self.assertEqual(grouped["density_and_gamut"]["0.35/rec709"]["left"], 1)

    def test_source_split(self):
        sources = {str(i): case(i, "test") for i in range(90)}
        reserve = selection.holdout(sources)
        self.assertEqual(reserve, selection.holdout(dict(reversed(sources.items()))))
        self.assertEqual(len(set(reserve)), 18)
        self.assertEqual(sum(sources[s]["cohort"] == "ACES graded" for s in reserve), 6)

    def test_shared_subject_stays_out_of_reserve(self):
        screens = {"ACES_OT_VWG_SampleFrames.0058.exr", "ACES_OT_VWG_SampleFrames.0059.exr"}
        sources = {str(i): case(i, "test") for i in range(18)}
        sources.update({name: case(2, "test") for name in screens})
        self.assertEqual(set(selection.holdout(sources)), sources.keys() - screens)

    def test_duplicate_images_under_different_model_labels(self):
        a = case(0, "A")
        b = dict(case(0, "B"), stimulus=a["stimulus"])
        self.assertEqual(len(selection.select([a, b], [], [])), 1)
        self.assertEqual(selection.select([b], [], [vote(a)]), [])
        with self.assertRaises(ValueError):
            selection.report([vote(a), vote(b)])

    def test_full_review(self):
        views = ("AgX", "Khronos", "OpenDRT", "ACES")
        groups = ("b18-power-matched", "b16-density-lightness", "a", "b", "c", "d")
        rows = [case(scene, name, sign, view, preset)
                for scene in range(90) for name in groups for sign in ("minus", "plus")
                for view in views for preset in ("mild", "reference", "strong")]
        held = selection.holdout({r["source"]: r for r in rows})
        rows.extend(case(scene, "direct", direct=True) for scene in range(90))
        core = selection.select(rows, held, [])
        self.assertEqual(core, selection.select(reversed(rows), held, []))
        self.assertEqual(len(core), 96)
        self.assertFalse(any(r["reserved"] or r["direct"] or r["source"] in held for r in core))
        self.assertEqual(len({(r["source"], r["comparison"]) for r in core}), len(core))
        self.assertLessEqual(max(Counter(r["source"] for r in core).values()), 3)
        self.assertGreater(sum(r["cohort"] == "SRIC" for r in core), len(core) / 2)
        counts = Counter(r["comparison"] for r in core)
        self.assertGreater(counts["b18-power-matched"], counts["a"])
        for name in groups:
            subset = [r for r in core if r["comparison"] == name]
            self.assertEqual({r["view"] for r in subset}, set(views))
            self.assertEqual({r["variant"] for r in subset}, {"minus", "plus"})
            self.assertEqual({r["preset"] for r in subset}, {"mild", "reference", "strong"})

    def test_scarce_scene_and_underfilled_review(self):
        rows = [case(0, "rare")] + [case(i, name) for i in range(2) for name in "abcde"]
        core = selection.select(rows, [], [])
        self.assertIn(dict(rows[0], reserved=False), core)
        self.assertEqual(len(core), 6)
        self.assertEqual(selection.select([], [], []), [])
        self.assertEqual(list(selection.schedule([], "B21")), [])

    def test_followup_and_final_are_disjoint(self):
        reserved = [str(i) for i in range(72, 90)]
        history = [vote(case(i, "design")) for i in range(6)]
        candidates = [case(i, name, sign, view, designs=pair, direct=name != "design")
                      for i in range(90) for sign in ("minus", "plus")
                      for view in ("AgX", "Khronos", "OpenDRT", "ACES")
                      for name, pair in (("design", ("a", "b")), ("ab", ("a", "b")), ("ac", ("a", "c")))]
        subsequent = selection.select(candidates, reserved, history)
        self.assertEqual(len(subsequent), 96)
        self.assertEqual(sum(r["direct"] for r in subsequent), 72)
        self.assertEqual(sum(r["comparison"] == "ab" for r in subsequent), 24)
        self.assertEqual(sum(r["comparison"] == "ac" for r in subsequent), 48)
        self.assertFalse(any(r["source"] in reserved for r in subsequent))
        self.assertFalse({r["candidate"] for r in history} & {r["candidate"] for r in subsequent})
        self.assertEqual(len({r["candidate"] for r in subsequent}), 96)

        for row in candidates:
            if row["comparison"] == "ab":
                row.update(direct=False, head_to_head=True)
        final = selection.select(candidates, reserved, history, final=True)
        self.assertEqual(len(final), 96)
        self.assertEqual({r["source"] for r in final}, set(reserved))
        self.assertTrue(all(r["reserved"] and r["comparison"] == "ab" for r in final))
        self.assertLessEqual(max(Counter(r["source"] for r in final).values()), 6)
        with self.assertRaises(ValueError):
            selection.select(candidates, reserved, history + [vote(final[0], reserved=True)])

    def test_scene_votes_frozen_finalists_and_sensitivity(self):
        scores = [vote(case(i, "pair")) for i in range(6)]
        scores += [vote(case(6, str(j)), "right") for j in range(10)]
        scores += [vote(case(7, "slider", designs=("x", "x"))), vote(case(8, "mixed"), "Same"),
                   vote(case(9, "mixed"), "Neither"), vote(case(10, "off", designs=("off", "a")))]
        result = selection.report(scores)
        self.assertEqual(result["finalists"], ["a", "b"])
        self.assertEqual(result["by_design"]["a"]["scene_wins"], 6)
        self.assertEqual((result["same"], result["neither"]), (1, 1))
        self.assertNotIn("x", result["by_design"])
        self.assertIsNone(result["final_verdict"])
        self.assertEqual(result["drop_one_scene"]["6"], ["a", "b"])
        fresh = [vote(case(i, "ab", view="ACES" if i == 18 else "AgX", direct=True),
                      "right", reserved=True) for i in range(11, 19)]
        complete = selection.report(scores + fresh)
        self.assertEqual(result["finalists"], complete["finalists"])
        self.assertEqual(complete["final_verdict"]["winner"], "b")
        fresh[-1]["choice"] = "left"
        self.assertEqual(selection.report(scores + fresh)["final_verdict"]["status"], "tie")
        with self.assertRaises(ValueError):
            selection.report(scores + [dict(fresh[0], designs=["a", "other"])])
        with self.assertRaises(ValueError):
            selection.report(scores + [scores[0]])

    def test_balance_sides_with_odd_groups(self):
        rows = [case(scene, str(count)) for count in range(1, 13) for scene in range(count)]
        result = list(selection.schedule(rows, "B21"))
        self.assertEqual(result, list(selection.schedule(reversed(rows), "B21")))
        self.assertNotEqual(result, list(selection.schedule(rows, "B21-extra-001")))
        self.assertCountEqual([id(r[0]) for r in result], [id(row) for row in rows])
        for col in (1, 2):
            for name in [None] + [str(count) for count in range(1, 13)]:
                counts = Counter(r[col] for r in result if name is None or r[0]["comparison"] == name)
                self.assertLessEqual(abs(counts["A"] - counts["B"]), 1)

    def test_repeat_spacing_including_dominant_scene(self):
        for sizes in combinations_with_replacement(range(7), 5):
            rows = [case(scene, str(index)) for scene, count in enumerate(sizes) for index in range(count)]
            peak = max(sizes)
            gap = (len(rows) - sizes.count(peak)) // (peak - 1) if peak > 1 else 1
            last = {}
            ordered = list(selection.schedule(rows, "B21-extra-002"))
            self.assertEqual(len(ordered), len(rows))
            for i, (row, _, _) in enumerate(ordered):
                scene = row["source"]
                self.assertGreaterEqual(i - last.get(scene, -gap), gap, sizes)
                last[scene] = i
            if gap == 1 and peak > 1:
                pieces = len(rows) - peak + 1
                longest = max(len(list(run)) for _, run in groupby(r["source"] for r, _, _ in ordered))
                self.assertEqual(longest, (peak + pieces - 1) // pieces)


if __name__ == "__main__":
    unittest.main()
