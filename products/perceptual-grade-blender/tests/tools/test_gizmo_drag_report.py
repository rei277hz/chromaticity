"""Exercise the timing contract without loading Blender or sleeping."""

import unittest

from tools.perceptual_grade.reports.gizmo_drag_report import (
    _partition, _region_spans, cadence, dispatch_metrics, observations, pipeline, redraw_metrics,
    overview, screen_updates, stats, summarize, summarize_paths, verify_current,
)


MS = 1_000_000


def draw(t, data, producer, *, held=None, status="current", demand=7):
    return dict(start=(t-3)*MS, trace_start=(t-2)*MS, trace_end=(t-1)*MS, end=t*MS, held=held, demand=demand,
                appearance=data, histogram=data, warp=data, producer=producer,
                appearance_producer=producer, status=status, appearance_status=status)


def drag():
    return dict(
        start=10*MS, deadline=90*MS, release=110*MS,
        initial=dict(generation=1, source=1, capture="abc", analysis="old"),
        initial_demand=dict(generation=1, source=1, capture="abc", analysis="old"),
        final=dict(generation=7, source=1, capture="abc", analysis="final"), timings=[],
        accepted=[{"start": 11*MS}, {"start": 33*MS}], moves=[[], []],
        plots=["appearance", "histogram"],
        draws=[draw(5, "a", 1), draw(30, "b", 4, status="retained"),
               draw(45, "b", 5), draw(70, "a", 6), draw(125, "c", 7)],
        captures=[[start*MS, (start+1)*MS, a, h] for start, a, h in (
            (6, "a", "a"), (16, "overlay", "a"), (32, "b", "a"),
            (52, "b", "a"), (75, "a", "a"), (130, "c", "c"))],
    )


def turn(t, selected):
    return dict(start=t*MS, end=(t+3)*MS, selected=selected, plot="eligible", owed=selected,
                task_start=(t+1)*MS, task_end=(t+2)*MS, delay=.008)


def workload():
    ticket = dict(generation=4, source=1, capture="abc", analysis="def")
    return dict(
        accepted=[dict(start=1*MS), dict(start=21*MS)],
        refresh=[], events=[], host=[], regions=[],
        timings=[
            dict(stage="request", edit=0, start=4*MS, **ticket),
            dict(stage="route_signature", start=2*MS, generation=4),
            dict(stage="request", edit=1, start=23*MS, generation=7),
            dict(stage="publish", start=41*MS, end=42*MS, generation=4, producer=4,
                 current=False, derived=False),
            dict(stage="publish", start=42*MS, end=43*MS, generation=88, producer=4,
                 current=False, derived=True),
        ],
        turns=[turn(7, "plot"), turn(25, "preview"), turn(39, "plot")],
        tasks=[dict(start=9*MS, **ticket)],
        jobs=[dict(submit=10*MS, entry=11*MS, exit=20*MS, generation=4)],
        polls=[dict(generation=4, start=40*MS, ready=True)],
        draws=[draw(30, "a", 1), draw(50, "b", 4, status="retained")], release=55*MS,
    )


class GizmoDragReportTests(unittest.TestCase):
    def test_screen_needs_new_data_and_paired_pixels(self):
        t = drag()
        a = cadence(t, "appearance")
        self.assertEqual(a["fps"], 20)
        self.assertEqual(a["fixed_window_fps"], 25)
        self.assertEqual(a["status"], {"retained": 1, "current": 1})
        self.assertEqual(a["unmatched"], 1)
        self.assertEqual(a["first_ms"], 23)
        self.assertEqual(a["gaps_ms"]["p50"], 43)
        self.assertEqual(a["longest_stall_ms"], 43)
        self.assertEqual(a["settle_draw_ms"], 15)
        h = cadence(t, "histogram")
        self.assertEqual(h["distinct_draws"], 2)
        self.assertEqual(h["confirmed"], 0)
        self.assertIsNone(h["gaps_ms"])
        self.assertEqual(h["longest_stall_ms"], 100)

    def test_slice_switch_and_duplicate_do_not_count(self):
        t = drag()
        t["plots"] = ["warp"]
        t["draws"][0]["held"] = 2
        self.assertEqual(cadence(t, "warp")["confirmed"], 1)

    def test_screen_reversal_needs_two_observed_generations(self):
        t = drag()
        t["draws"][3] = draw(70, "a", 3, status="updating")
        self.assertEqual(cadence(t, "appearance")["screen_reversals"], 1)
        self.assertEqual(cadence(t, "histogram")["screen_reversals"], 0)

    def test_overview_uses_whole_drag_time_and_counts_tone_once(self):
        sessions = []
        results = {}
        for scene, duration in (("grade_solid", 1.), ("stack_solid", 3.), ("grade_material", 5.)):
            t = dict(workload(), start=0, control="tone", detailed=True)
            sessions.append(dict(session=scene, trials=[t]))
            data = dict(runs=[dict(seconds=duration, inputs=10, confirmed=8, screen_reversals=1)])
            plots = dict(appearance=data, histogram=data)
            results[scene] = dict(controls=dict(tone=dict(plots=plots), output=dict(plots=dict(output=data))))
        row = overview(sessions, results, "solid", False)
        self.assertEqual((row["seconds"], row["edits"], row["fps"], row["reversals"]), (4., 5., 4., 2))

    def test_current_draw_needs_equivalent_full_receipt(self):
        t = drag()
        t["initial_demand"] = t["final"]
        t["draws"] = [dict(t["draws"][-1], appearance_producer=1)]
        t["initial"]["analysis"] = "final"
        verify_current(t, "appearance")
        for field in ("source", "capture", "analysis"):
            with self.assertRaisesRegex(ValueError, "Unverified"):
                verify_current(dict(t, initial={**t["initial"], field: "other"}), "appearance")
        with self.assertRaisesRegex(ValueError, "Unverified"):
            verify_current(dict(t, draws=[dict(t["draws"][0], reduced=True)]), "appearance")

    def test_release_disk_can_match_before_collection_and_reversed_producers_are_counted(self):
        t = drag()
        t["plots"] = ["warp"]
        t["draws"].insert(-1, draw(117, "c", 5, status="updating"))
        result = cadence(t, "warp")
        self.assertEqual(result["producer_reversals"], 1)
        self.assertTrue(result["release_matches_final"])
        self.assertEqual(result["release_draw_ms"], 7)
        self.assertEqual(result["settle_draw_ms"], 15)
        t["draws"][-2]["warp"] = "b"
        self.assertFalse(cadence(t, "warp")["release_matches_final"])

    def test_no_guess_when_multiple_changes_or_overlapping_capture(self):
        t = drag()
        t["captures"].pop(2)
        t["captures"].pop(2)
        updates, unmatched, ambiguous = screen_updates(t, "appearance")
        self.assertEqual((updates, unmatched, ambiguous), ([], 1, 1))
        t = drag()
        t["captures"][2][0] = 29*MS
        self.assertEqual(cadence(t, "appearance")["ambiguous"], 1)
        self.assertEqual(cadence(t, "appearance")["confirmed"], 1)

    def test_reject_unsettled_or_invalid_windows(self):
        for key, value in (("final", dict(drag()["final"], generation=8)), ("release", 0), ("captures", []),
                           ("captures", list(reversed(drag()["captures"])))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                cadence(dict(drag(), **{key: value}), "appearance")

    def test_equivalent_demand_after_current_draw(self):
        t = drag()
        t["timings"].append(dict(t["final"], stage="request"))
        t["final"]["generation"] += 1
        self.assertEqual(cadence(t, "appearance")["settle_demand"], 7)
        for key in ("analysis", "source", "capture"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "never converged"):
                cadence(dict(t, final={**t["final"], key: "changed"}), "appearance")
        t["timings"][0]["derived"] = True
        with self.assertRaisesRegex(ValueError, "never converged"):
            cadence(t, "appearance")
        t["initial_demand"] = dict(t["final"], generation=7)
        self.assertEqual(cadence(t, "appearance")["settle_demand"], 7)

    def test_join_uses_earlier_producer_and_additive_intervals(self):
        t = workload()
        p, = pipeline(t, "appearance", [dict(draw=50*MS, ns=54*MS)])["paths"]
        self.assertEqual((p["edit"], p["producer"], p["demand"]), (0, 4, 7))
        self.assertEqual(p["status"], "retained")
        self.assertEqual(sum(p["phases_ms"].values()), 49)
        self.assertEqual(p["edit_to_trace_ms"], 48)
        self.assertEqual(p["edit_to_screen_ms"], 53)
        self.assertEqual(p["phases_ms"]["publication"], 3)
        self.assertEqual(pipeline(t, "histogram")["paths"][0]["phases_ms"]["publication"], 2)
        self.assertEqual(p["phases_ms"]["poll_wait"], 20)
        self.assertEqual(p["poll"]["until_turn"], 5)
        self.assertEqual(p["poll"]["deferred"], 14)
        self.assertEqual(p["poll"]["task_ms"], 1)
        self.assertEqual(p["poll"]["dispatch"], 1)
        self.assertEqual(summarize_paths([p])["poll"]["skipped"], {"eligible/preview/preview": 1})

    def test_early_pair_is_timed_once_and_collection_remains_separate(self):
        t = workload()
        t["draws"][0] = dict(draw(30, "b", 4, status="preview", demand=4), preview=True)
        for plot, lag in (("appearance", 13), ("histogram", 12)):
            path, = pipeline(t, plot, [dict(draw=30*MS, ns=34*MS)])["paths"]
            self.assertEqual(path["status"], "preview")
            self.assertEqual(path["edit_to_screen_ms"], 33)
            self.assertEqual(path["phases_ms"]["preview_wait"], 7)
            self.assertNotIn("poll_wait", path["phases_ms"])
            self.assertEqual(sum(path["phases_ms"].values()), path["edit_to_draw_ms"])
            self.assertEqual(path["preview_to_poll_ms"], 10)
            self.assertEqual(path["preview_to_publication_ms"], lag)
            report = summarize_paths([path])
            self.assertEqual(report["previews"], 1)
            self.assertEqual(report["worker_to_poll_ms"]["mean"], 20)
        legacy, = pipeline(dict(t, assignments=[MS, 21*MS]), "appearance")["paths"]
        self.assertEqual(legacy["edit_to_draw_ms"], 49)
        self.assertFalse(legacy["preview"])

    def test_early_draw_without_publication_or_certain_poll_still_counts(self):
        t = workload()
        t["timings"].pop()
        t["polls"].clear()
        t["draws"][0] = dict(draw(30, "b", 4, status="preview", demand=4), preview=True)
        path, = pipeline(t, "appearance")["paths"]
        self.assertIsNone(path["publication_current"])
        self.assertEqual(path["edit_to_draw_ms"], 29)
        self.assertNotIn("poll", path)
        published, = pipeline(workload(), "appearance")["paths"]
        mixed = summarize_paths([path, published])
        self.assertEqual((mixed["count"], mixed["previews"], mixed["poll"]["count"]), (2, 1, 1))
        self.assertEqual(mixed["poll_host_ms"], summarize_paths([published])["poll_host_ms"])
        t["draws"][0] = dict(draw(50, "b", 4, status="preview", demand=4), preview=True)
        with self.assertRaisesRegex(ValueError, "followed publication"):
            pipeline(t, "histogram")

    def test_preview_delivery_requires_matching_demand_and_published_release(self):
        t = drag()
        t["draws"][1] = dict(draw(30, "b", 4, status="preview", demand=4), preview=True)
        self.assertEqual(cadence(t, "appearance")["status"], {"preview": 1, "current": 1})
        for change in (dict(demand=5), dict(appearance_producer=3), dict(appearance_status="current")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "preview receipt"):
                cadence(dict(t, draws=[dict(t["draws"][1], **change), *t["draws"][2:]]), "appearance")
        t["draws"][-1].update(preview=True, appearance_status="preview")
        with self.assertRaisesRegex(ValueError, "preview receipt"):
            cadence(t, "appearance")

    def test_only_unseen_publications_count_as_overtaken_by_a_preview(self):
        t = drag()
        t["timings"] = [dict(stage="publish", end=20*MS, producer=3, derived=True),
                        dict(stage="publish", end=40*MS, producer=4, derived=True)]
        t["draws"][1] = dict(draw(30, "b", 4, status="preview", demand=4), preview=True)
        t["draws"][2] = dict(draw(45, "b", 5, status="preview", demand=5), preview=True)
        self.assertEqual(cadence(t, "appearance")["overtaken_plots"], [3])
        self.assertEqual(cadence(t, "histogram")["overtaken_plots"], [])

    def test_refresh_dispatch_is_separate_from_timer_entries_and_draws(self):
        t = dict(workload(), start=5*MS, detailed=True)
        t["turns"].pop(0)
        t["tasks"][0]["immediate"] = True
        path, = pipeline(t, "appearance")["paths"]
        self.assertTrue(path["immediate"])
        self.assertEqual(path["queue"]["until_turn"], 0)
        self.assertEqual(path["queue"]["dispatch"], 5)
        # A second job finishes after release and has no corresponding draw.
        t["tasks"].append(dict(start=40*MS, generation=7))
        t["jobs"].append(dict(submit=41*MS, entry=44*MS, exit=69*MS, generation=7))
        t["accepted"].append(dict(start=39*MS))
        d = dispatch_metrics([t, dict(detailed=False)])
        self.assertEqual((d["immediate"], d["submitted"]), (1, 2))
        self.assertEqual((d["overtaken"], d["matched"]), (1, 2))
        self.assertEqual(d["worker_percent"], 40)
        self.assertEqual(d["edit_age_ms"]["mean"], 14.5)
        self.assertEqual(d["queue_ms"]["mean"], 11)

    def test_next_draw_excludes_superseded_edits_and_times_eligible_jobs(self):
        t = dict(workload(), control="ring", start=5*MS, detailed=True)
        t["jobs"][0].update(done=20*MS, components=[["trace_rgba", 0, 1], ["trace_rgba", 2, 3]])
        t["draws"][0] = draw(25, "trace", 4, demand=4)
        self.assertEqual(dispatch_metrics([t])["eligible"], 0)
        t["draws"][0] = draw(23, "trace", 4, demand=7)
        self.assertEqual(dispatch_metrics([t])["eligible"], 0)
        t["draws"][0] = draw(23, "trace", 4, demand=4)
        result = dispatch_metrics([t])
        self.assertEqual((result["next_draw"], result["eligible"]), (1, 1))
        self.assertEqual(result["warp_rasters"], {2: 1})
        t["draws"][0]["producer"] = 3
        result = dispatch_metrics([t])
        self.assertEqual(result["next_draw"], 0)
        self.assertEqual(result["eligible_ms"]["p50"], 10)

    def test_preview_and_poll_share_one_turn_even_if_worker_finishes_during_preview(self):
        for exit_ms, until_turn, dispatch in ((20, 5, 15), (35, 0, 5)):
            with self.subTest(exit_ms=exit_ms):
                t = workload()
                t["jobs"][0]["exit"] = exit_ms*MS
                t["turns"].pop()
                t["turns"][-1].update(task_end=39*MS, end=44*MS,
                                      plot_check=dict(start=39*MS, end=43*MS))
                paths = pipeline(t, "appearance")["paths"]
                p, = paths
                self.assertEqual(p["poll"]["until_turn"], until_turn)
                self.assertEqual(p["poll"]["dispatch"], dispatch)
                self.assertEqual(p["poll"]["deferred"], 0)
                self.assertEqual(p["poll"]["task_ms"], 0)
                self.assertEqual(summarize_paths(paths)["poll"]["paired_count"], 1)
                self.assertEqual(p["poll_host_ms"]["turns"], dispatch)
                self.assertEqual(sum(p["poll_host_ms"].values()), 40-exit_ms)
                spans = observations([dict(t, detailed=True, start=0, accepted=[], timings=[])])
                self.assertEqual(spans["task_preview"]["mean"], 13)
                self.assertEqual(spans["plot_check"]["mean"], 4)

    def test_paired_writer_poll_is_charged_once_and_keeps_its_own_timing(self):
        t = workload()
        t["turns"][1]["retirement"] = dict(task_start=25*MS, task_end=26*MS)
        path, = pipeline(t, "appearance")["paths"]
        self.assertEqual(path["poll"]["task_ms"], 2)
        spans = observations([dict(t, detailed=True, start=0, accepted=[], timings=[])])
        self.assertEqual(spans["task_retirement"]["mean"], 1)
        self.assertEqual(spans["task_preview"]["mean"], 1)
        self.assertEqual(spans["turns_wall"]["mean"], 3)

    def test_retry_collection_is_attributed_to_output(self):
        t = workload()
        t["turns"][-1].update(selected="output_retry", plot_check=dict(start=40*MS, end=41*MS))
        summary = summarize_paths(pipeline(t, "appearance")["paths"])
        self.assertEqual(summary["poll"]["paired_with"], {"output_retry": 1})

    def test_viewport_subintervals_never_replace_parent_or_bridge_edits(self):
        t = dict(workload(), start=0, regions=[
            ("depsgraph", "post", 2*MS), ("viewport", "PRE_VIEW", 4*MS),
            ("viewport", "POST_VIEW", 7*MS), ("viewport", "POST_PIXEL", 9*MS),
            ("depsgraph", "post", 18*MS), ("viewport", "PRE_VIEW", 22*MS),
            ("viewport", "POST_PIXEL", 26*MS), ("depsgraph", "post", 27*MS),
            ("depsgraph", "pre", 28*MS), ("viewport", "PRE_VIEW", 29*MS),
        ], compilation=[[0, True], [MS, False], [57*MS, True]], invalidations=[[MS, 2, 3, []]],
            bake_modes=[[MS, "stack", False, False, False], [MS, "stack", False, True, True]],
            gate_blocks=[[2*MS, "job"], [55*MS, "job"]])
        self.assertEqual(list(_region_spans(t["regions"])),
                         [("viewport", 4*MS, 9*MS), ("viewport", 22*MS, 26*MS)])
        metrics = redraw_metrics(t)
        self.assertEqual(metrics["gate_blocks"], {"job": 1})
        self.assertEqual((metrics["invalidations"], metrics["bake_mode_changes"]), (1, 1))
        self.assertEqual((metrics["compilation_samples"], metrics["compilation_active"]), (2, 1))
        spans = metrics["spans_ms"]
        self.assertEqual(spans["graph_to_view"], stats([2]))
        self.assertEqual(spans["view"], stats([3]))
        self.assertEqual(spans["pixels"], stats([2]))
        self.assertEqual(spans["viewport"], stats([5, 4]))

    def test_an_earlier_check_without_publication_is_not_a_paired_poll(self):
        t = workload()
        t["turns"][1]["plot_check"] = dict(start=27*MS, end=28*MS)
        p, = pipeline(t, "appearance")["paths"]
        self.assertFalse(p["poll"]["paired"])
        self.assertEqual(p["poll"]["task_ms"], 2)
        self.assertEqual(p["poll"]["deferred"], 14)

    def test_incomplete_or_superseded_jobs_are_accounted_for(self):
        t = workload()
        t["draws"][-1]["appearance_producer"] = 9
        self.assertEqual(pipeline(t, "appearance")["skipped"], {"never_drawn": 1})
        t["timings"].pop()
        self.assertEqual(pipeline(t, "appearance")["skipped"], {"unpublished": 1})
        t["polls"][0]["ready"] = False
        self.assertEqual(pipeline(t, "histogram")["skipped"], {"uncertain_poll": 1})
        t["tasks"][0]["analysis"] = "other"
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            pipeline(t, "histogram")

    def test_coalesced_input_has_no_invented_move_latency(self):
        t = workload()
        t["accepted"][0]["event"] = 0
        t["events"] = [dict(kind="MOUSEMOVE", start=MS//2, end=2*MS, consumed=True)]
        t["moves"] = [[0, 0]]
        evidence = [dict(draw=50*MS, ns=54*MS)]
        path, = pipeline(t, "appearance", evidence)["paths"]
        self.assertEqual(path["move_to_screen_ms"], 54.)
        self.assertEqual(path["event_to_edit_ms"], .5)
        t["moves"].append([MS, 2*MS])
        path, = pipeline(t, "appearance", evidence)["paths"]
        self.assertNotIn("move_to_screen_ms", path)
        self.assertEqual(path["edit_to_screen_ms"], 53.)

    def test_timers_and_multiple_slices(self):
        t = dict(workload(), start=0, detailed=True, accepted=[], refresh=[], events=[],
                 timings=[], host=[], regions=[("editor", "PRE_VIEW", MS),
                                              ("editor", "POST_PIXEL", 5*MS)])
        t["jobs"][0]["components"] = [("trace", 12*MS, 13*MS), ("trace", 14*MS, 17*MS)]
        result = observations([t])
        self.assertEqual(result["turns_requested"]["mean"], 8)
        self.assertEqual(result["turns_interval"]["mean"], 16)
        self.assertEqual(result["turns_overrun"]["mean"], 5)
        self.assertEqual(result["editor"]["mean"], 4)
        self.assertEqual(result["trace"]["mean"], 4)
        self.assertEqual(stats(range(1, 101))["p95"], 95)

    def test_wall_partition_clips_edges_without_charging_nested_spans_twice(self):
        spans = [("editor", 2*MS, 6*MS), ("nested", 4*MS, 5*MS), ("turns", 7*MS, 12*MS)]
        self.assertEqual(_partition(spans, 3*MS, 10*MS),
                         {"editor": 3., "turns": 3., "unobserved": 1.})

    def test_reject_partial_or_mixed_sessions(self):
        with self.assertRaisesRegex(ValueError, "four"):
            summarize([])
        with self.assertRaisesRegex(ValueError, "extension_sha256"):
            summarize([dict(session=node+"_"+view, extension_sha256=node)
                       for node in ("grade", "stack") for view in ("material", "solid")])

