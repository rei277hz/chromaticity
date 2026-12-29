"""F9-044 and A02 studies. Only frozen finalists access validation pixels."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":b09_study.bzl", "b09_study")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"

def f9_libraries():
    _f9_libraries()
    _b02_libraries()
    _library("b03_model", ["b02_model"])
    _library("b03_layout", ["b03_model", "f9_layout"])
    _library("b03_screen", ["b03_layout", "b02_screen"], runner = True)
    _library("b03_search", ["b03_screen", "b02_search"], runner = True)
    _library("b03_feasibility", ["b02_replay", "b03_model"], runner = True)
    _library("b03_replay", ["b03_feasibility", "b03_model"], runner = True)
    native.python_library(
        name = "b03_html",
        srcs = {"b03_html.py": "src/b03_html.py"},
        resources = {"b03_browser.js": "src/b03_browser.js"},
        deps = [":b02_html"],
        base_module = _PACKAGE,
    )
    _library("b03_report", ["b02_report", "b03_replay", "b03_html"], runner = True)
    _test("b03_report")
    _test("b03_replay")
    _test("b03_search", ["b03_feasibility"])
    _browser_test("b03_browser_fixture_tests", {}, b03 = True)
    _library("b04_model", ["b03_model"], visibility = [
        "//products/perceptual-grade-blender/tools/reports:tone_reference",
    ])
    _library("b04_layout", ["b04_model", "b03_layout"])
    _library("b04_screen", ["b04_layout", "b03_screen"], runner = True)
    _library("b04_search", ["b04_screen", "b02_search", "b03_feasibility"], runner = True)
    _test("b04_guard", library = "b04_search")
    _test("b04_search")
    _library("b04_replay", ["b03_replay", "b04_model"], runner = True)
    _test("b04_replay")
    native.python_library(
        name = "b04_html",
        srcs = {"b04_html.py": "src/b04_html.py"},
        resources = {"b04_browser.js": "src/b04_browser.js"},
        deps = [":b03_html", ":b04_model"],
        base_module = _PACKAGE,
    )
    _library("b04_report", ["b03_report", "b04_replay", "b04_html"], runner = True)
    _test("b04_report")
    _browser_test("b04_browser_fixture_tests", {}, b04 = True)
    _library("b05_model", ["b04_model"])
    _library("b05_layout", ["b05_model", "f9_layout"])
    _library("b05_screen", ["b05_layout", "b03_screen"], runner = True)
    _library("b05_search", ["b05_screen", "b02_search", "b03_feasibility"], runner = True)
    _test("b05_search")
    _library("b05_replay", ["b04_replay", "b05_model"], runner = True)
    _test("b05_replay")
    native.python_library(
        name = "b05_html",
        srcs = {"b05_html.py": "src/b05_html.py"},
        resources = {"b05_browser.js": "src/b05_browser.js"},
        base_module = _PACKAGE,
    )
    _library("b05_diagnostics", ["b05_replay", "b05_screen"], runner = True)
    _library("b05_report", ["b04_report", "b05_diagnostics", "b05_html", "b05_search"], runner = True)
    _test("b05_report")
    _library("b06_appearance", ["b02_color"])
    _test("b06_appearance", ["b05_model"])
    _library("b06_model", ["b06_appearance", "b05_model"])
    _test("b06_model")
    _library("b06_audit", ["b06_model", "b04_replay"])
    _test("b06_audit")
    _library("b06_archive", ["b06_audit"], runner = True)
    _library("b06_screen", ["b06_audit", "b05_layout", "b01_place"], runner = True)
    _library("b06_search", ["b06_screen", "b05_replay", "b02_search"], runner = True)
    _library("b06_replay", ["b05_replay", "b06_audit"], runner = True)
    _library("b06_report", ["b03_report", "b05_diagnostics", "b06_search", "b06_view"], runner = True)
    _test("b06_search", ["b06_replay", "b06_report"])
    _library("b07_tone", ["b02_tone"])
    _test("b07_tone", ["a02_highlights"])
    _library("b07_model", ["b07_tone", "b06_model", "b05_layout"])
    _library("b07_audit", ["b07_model", "b06_audit"])
    _test("b07_audit")
    _library("b07_archive", ["b07_audit"], runner = True)
    _library("b07_screen", ["b07_audit", "b01_place"], runner = True)
    _test("b07_model", ["b02_replay", "b07_screen"])
    _library("b07_adaptive", ["b07_model"])
    _test("b07_adaptive")
    _library("b07_search", ["b07_screen", "b06_search", "b07_adaptive"], runner = True)
    _library("b07_replay", ["b07_audit", "b06_replay"], runner = True)
    _library("b07_report", ["b06_report", "b07_search", "b07_view"], runner = True)
    _test("b07_search", ["b07_report", "b07_replay"])
    _library("b08_appearance", ["b06_appearance"])
    _library("b08_model", ["b07_model", "b08_appearance"])
    _library("b08_layout", ["b08_model"])
    _library("b08_screen", ["b08_layout", "b01_place"], runner = True)
    _library("b08_audit", ["b07_audit", "b08_model"])
    _library("b08_search", ["b08_screen", "b06_search"], runner = True)
    _library("b08_shadow", ["b08_search"], runner = True)
    _library("b08_a02", ["b03_search", "b03_replay", "b08_model"], runner = True)
    _library("b08_replay", ["b08_audit", "b06_replay"], runner = True)
    _library("b08_metrics", ["b06_report", "b08_layout", "b08_audit"])
    _library("b08_constants", ["b08_screen"], runner = True)
    _library("b08_decision", ["b08_layout"])
    _library("b08_report", ["b08_metrics", "b08_decision", "b08_shadow", "b08_view"], runner = True)
    _test("b08_constants")
    _test("b08_search", ["b08_report"])
    _test("b08_metrics")
    _test("b08_model", ["b02_replay"])
    _test("b08_layout", ["b08_screen"])
    _test("b08_audit")
    _test("b08_replay")
    _test("b08_view", ["b05_replay"])
    _library("b09_appearance", ["b02_color"])
    _library("b09_model", ["b08_model", "b09_appearance"])
    _library("b09_layout", ["b08_layout", "b05_replay"])
    _library("b09_screen", ["b08_screen", "b09_model", "b09_layout"], runner = True)
    _library("b09_starts", ["b08_search", "b03_search"], runner = True)
    _library("b09_search", ["b09_starts", "b09_screen"], runner = True)
    _library("b09_fit", ["b09_search"], runner = True)
    _library("b09_audit", ["b08_audit", "b09_model"])
    _library("b09_replay", ["b08_replay", "b09_audit"], runner = True)
    _library("b09_references", ["b09_starts", "b09_audit"], runner = True)
    _library("b09_transport", ["b09_search"], runner = True)
    _library("b09_decision", ["b09_model"])
    _library("b09_metrics", ["b08_metrics", "b09_layout", "b09_starts", "b09_model"])
    _library("b09_report", ["b08_report", "b09_decision", "b09_metrics", "b09_search"], runner = True)
    _library("b09_a02", ["b09_starts", "b09_view"], runner = True)
    _library("b10_model", ["b09_model"])
    _library("b10_place", ["b10_model", "b09_screen"], runner = True)
    _library("b10_fit", ["b10_model", "b09_fit"], runner = True)
    _library("b10_replay", ["b10_model", "b09_replay"], runner = True)
    _library("b10_report", ["b10_model", "b09_report"], runner = True)
    _test("b10_report")
    _test("b10_model", ["b10_fit", "b10_replay"])
    _library("b11_model", ["b10_model"])
    _library("b11_grid", ["b11_model", "b09_layout"])
    _library("b11_round", ["b11_grid", "b10_place"], runner = True)
    _library("b11_fit", ["b11_model", "b10_fit", "b10_replay"], runner = True)
    _library("b11_report", ["b10_report", "b11_grid"], runner = True)
    _library("b11_view", [], runner = True)
    _library("b12_cone", ["model"], runner = True)
    generate(
        name = "b12-cone-table",
        visibility = ["//products/perceptual-grade-blender:"],
        outputs = {"table": "ap1_cone.npy", "accuracy": "accuracy.json"},
        tool = ":b12_cone_runner",
    )
    # Only historical AP1 experiments consume this large generated table.
    # The standard model inherits their control layout and uses the frozen cone.
    _library("b12_capacity", ["b12_cone"])
    native.python_library(
        name = "b12_table",
        resources = {"ap1_cone.npy": ":b12-cone-table[table]"},
        base_module = _PACKAGE,
    )
    _library("b12_model", ["b10_model", "b12_capacity"], visibility = [
        "//products/perceptual-grade-blender/tools/reports:tone_reference",
    ])
    _library("b13_model", ["b12_model"], visibility = [
        "//products/perceptual-grade-blender/tools/reports:tone_reference",
    ])
    _library("b13_place", ["b13_model", "b10_place", "b12_table"], runner = True)
    _library("b13_fit", ["b13_place", "b10_fit"], runner = True)
    _library("b13_report", ["b13_fit", "b09_audit", "b10_replay"], runner = True)
    _library("b14_model", ["b13_model"])
    _library("b14_place", ["b14_model", "b13_place"], runner = True)
    _library("b14_fit", ["b14_model", "b13_fit"], runner = True)
    _library("b14_report", ["b14_fit", "b14_model", "b13_report", "b13_model", "b02_tone", "alt_order_run", "alt_order_knots", "alt_tone", "f9_model"], runner = True)
    _library("b14_view", ["b14_report"], runner = True)
    _library("b15_model", ["b13_model"], visibility = [
        "//libraries/perceptual-grade-lut-fit/dctl/tests:b15_reference",
    ])
    _library("b15_place", ["b15_model", "b13_place"], runner = True)
    _library("b15_fit", ["b15_model", "b13_fit"], runner = True)
    _library("b15_report", ["b15_fit", "b15_model", "b14_report"], runner = True)
    _library("b15_view", ["b15_report", "b15_model", "b13_model", "b13_report", "alt_order_run", "alt_order_knots", "alt_tone"], runner = True)
    _library("b15_snapshot", [], runner = True)
    _library("b16_cone", ["model"], runner = True)
    generate(
        name = "b16-cone-table",
        outputs = {"table": "cone.npy", "accuracy": "accuracy.json"},
        tool = ":b16_cone_runner",
        visibility = ["//libraries/perceptual-grade-lut-fit/dctl:", "//products/perceptual-grade-blender:"],
    )
    native.python_library(
        name = "b16_capacity",
        srcs = {"b16_capacity.py": "src/b16_capacity.py"},
        resources = {"b16_cone.npy": ":pg01_capacity[table]"},
        base_module = _PACKAGE,
        deps = [":b16_cone"],
        visibility = ["//libraries/perceptual-grade-lut-fit/dctl/tests:"],
    )
    _library("b16_spec", [], visibility = ["//libraries/perceptual-grade-lut-fit/dctl:"])
    _library("b16_model", ["b15_model", "b16_capacity", "b16_spec"], visibility = ["//libraries/perceptual-grade-lut-fit/dctl/tests:"])
    _library("b16_fit", ["b16_model", "b15_fit"], runner = True)
    _library("b16_report", ["b16_fit", "b13_report"], runner = True)
    _library("b16_view", ["b16_report"], runner = True)
    _library("b16_snapshot", ["b15_snapshot"], runner = True)
    native.python_test(
        name = "b16_capacity_tests",
        srcs = ["tests/b16_capacity_test.py"],
        base_module = "",
        env = {
            "B16_ACCURACY": "$(location :b16-cone-table[accuracy])",
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
            "OPENBLAS_NUM_THREADS": "1",
        },
        deps = [":b16_model"],
    )
    _library("b17_capacity", ["b16_capacity"], visibility = ["//libraries/perceptual-grade-lut-fit/dctl/tests:"])
    _library("b17_model", ["b16_model", "b17_capacity"], visibility = ["//libraries/perceptual-grade-lut-fit/dctl/tests:"])
    _library("b17_fit", ["b17_model", "b16_fit"], runner = True)
    _library("b17_report", ["b17_fit", "b16_report"], runner = True)
    _library("b17_view", ["b17_report", "b17_model", "b16_view"], runner = True)
    _library("b17_snapshot", ["b15_snapshot"], runner = True)
    _test("b17_capacity", ["b17_model"])
    _library("b18_model", ["b16_model", "b17_capacity"], visibility = ["//libraries/perceptual-grade-lut-fit/dctl/tests:"])
    _library("b18_fit", ["b18_model", "b16_fit"], runner = True)
    _library("b18_report", ["b18_fit", "b16_report"], runner = True)
    _library("b18_view", ["b16_view", "b18_model"], runner = True)
    _library("b18_snapshot", ["b15_snapshot"], runner = True)
    _test("b18_capacity", library = "b18_model")
    _library("b12_view", ["b12_model", "b12_table"], runner = True)
    native.python_library(
        name = "b12_browser",
        base_module = _PACKAGE,
        srcs = {"b12_browser.py": "tests/b12_browser.py"},
        deps = [":b12_view"],
        visibility = ["//products/perceptual-grade-blender/tests:capacity_comparison"],
    )
    view_args = []
    view_env = {"B12_HTML": "$(location :b12-capacity-view[html])"}
    if read_root_config("lut_fit", "b12_compare", "false") == "true":
        native.export_file(
            name = "b12-view-report",
            src = "results/control-study/b12/study/report.json",
            mode = "reference",
            visibility = ["//products/perceptual-grade-blender/tests:capacity_comparison"],
        )
        view_env["B12_REPORT"] = "$(location :b12-view-report)"
        view_args = ["--report", view_env["B12_REPORT"]]
    generate(
        name = "b12-capacity-view",
        visibility = ["//products/perceptual-grade-blender:"],
        args = view_args,
        outputs = {"html": "index.html"},
        tool = ":b12_view_runner",
    )
    _browser_test("b12_browser_tests", view_env, b12 = True)
    _library("b12_fit", ["b12_model", "b12_table", "b10_place", "b10_fit", "b10_replay"], runner = True)
    _library("b12_coverage", ["b12_model", "b12_table", "b10_replay"], runner = True)
    _library("b12_report", ["b12_model", "b10_report", "b12_coverage"], runner = True)
    _test("b12_model", ["b12_fit"])
    _test("b12_capacity", ["b12_model", "b12_table"])
    _test("b12_checks", ["b12_fit", "b09_metrics"], library = "b12_model")
    _test("b12_coverage")
    _test("b12_report")
    _test("b11_report")
    _test("b11_round", ["b11_fit"])
    _test("b11_view")
    _test("b11_tolerance", ["b09_metrics", "b03_feasibility"], library = "b11_model")
    _test("b09_audit", ["b09_replay", "b09_starts"])
    _test("b09_model", ["b06_search"])
    _test("b09_layout", ["b09_search"])
    _test("b09_fit")
    _test("b09_report")
    _test("b09_compression", library = "b09_replay")
    _browser_test("b09_browser_fixture_tests", {}, b09 = True)

def _b02_libraries():
    _library("b02_tone", ["f9_model"])
    _test("b02_tone", ["a02_highlights"])
    _library("b02_color", ["b02_tone"])
    _library("b02_model", ["b02_color", "b01_model"], visibility = [
        "//products/perceptual-grade-blender/tools/reports:tone_reference",
    ])
    _library("b02_screen", ["b02_model", "b01_fit", "b01_place"], runner = True)
    _test("b02_color", ["b02_model"])
    _library("b02_search", ["b02_screen"], runner = True)
    _test("b02_search")
    _library("b02_replay", ["b01_replay", "b02_model"], runner = True)
    native.python_library(
        name = "b02_html",
        srcs = {"b02_html.py": "src/b02_html.py"},
        resources = {"b02_browser.js": "src/b02_browser.js"},
        base_module = _PACKAGE,
    )
    _library("b02_report", ["b01_report", "b02_replay", "b02_html"], runner = True)
    _test("b02_report")
    _browser_test("b02_browser_fixture_tests", {}, b02 = True)

def _f9_libraries():
    _library("b01_tone", ["f9_model"])
    _library("b01_model", ["a02_highlights", "b01_tone"])
    _library("b01_loss", ["b01_model", "f9_place"])
    _library("b01_calibrate", ["a02_highlights", "f9_search"], runner = True)
    _library("b01_fit", ["b01_loss", "f9_search"], runner = True)
    _library("b01_place", ["b01_loss", "f9_search"], runner = True)
    _library("b01_replay", ["b01_model", "f9_replay", "a02_validation"])
    _library("b01_report", ["b01_replay", "f9_report"], runner = True)
    _library("b01_preview", ["b01_report"], runner = True)
    _test("b01_loss")
    _test("b01_fit", ["b01_place", "b01_calibrate"])
    _test("b01_report")
    native.python_test(
        name = "b01_tone_tests",
        srcs = ["tests/b01_tone_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [":b01_tone", ":a02_highlights", "//products/perceptual-grade-blender/tests:b01_trial"],
    )
    _library("a02_model", ["f9_layout"])
    _library("a02_highlights", ["a02_model", "a02_spec"], runner = True)
    _library("a02_validation", ["a02_highlights", "f9_collect", "f9_replay"], runner = True)
    _library("a02_recheck", ["a02_validation"], runner = True)
    _test("a02_validation", ["a02_final", "a02_recheck"])
    _library("a02_final", ["a02_highlights"])
    _library("a02_place", ["a02_model", "f9_search"], runner = True)
    _library("a02_round", ["a02_place", "f9_beam"], runner = True)
    _library("a02_portfolio", ["a02_model", "f9_collect"], runner = True)
    _library("a02_report", ["a02_model", "f9_report"], runner = True)
    _test("a02_report")
    _test("a02_portfolio", ["a02_round"])
    _library("f9_model", ["balance_model", "warp_pipeline", "warp_model"])
    _library("f9_fit", ["f9_model", "warp_fit"], runner = True)
    _library("f9_layout", ["f9_model", "hue_anchor_selection"])
    _library("f9_place", ["f9_layout", "alt_order_place", "alt_order_run"])
    _library("f9_checks", ["f9_model", "balance_checks", "a02_highlights"])
    _library("f9_html", ["f9_model", "alt_order_pool", "warp_model"], runner = True)
    _library("f9_search", ["f9_place", "f9_fit"], runner = True)
    _library("f9_beam", ["f9_place", "f9_layout", "f9_model"])
    _library("f9_axis", ["f9_model"])
    _library("f9_transition", ["f9_axis", "f9_place", "f9_checks", "balance_replay"])
    _library("f9_transition_run", ["f9_transition", "f9_search"], runner = True)
    _library("f9_transition_report", ["f9_selection", "f9_transition_run"], runner = True)
    _library("f9_replay", ["f9_search", "f9_checks", "balance_replay"])
    _library("f9_round", ["f9_search", "f9_beam"], runner = True)
    _library("f9_selection", ["f9_round", "warp_report"])
    _library("f9_score", ["f9_replay"], runner = True)
    _library("f9_collect", ["f9_selection"], runner = True)
    _library("f9_report", ["f9_collect", "warp_cost"], runner = True)
    _browser_test("f9_browser_fixture_tests", {})
    for name in ["f9_model", "f9_layout", "f9_place", "f9_checks", "f9_html", "f9_search", "f9_beam", "f9_replay", "f9_report", "f9_axis", "f9_transition", "f9_transition_report"]:
        _test(name)

def _inputs(grade, mode):
    return [
        "$(location :control-grade-shadow-" + grade + ")",
        mode,
        "$(location :alternatives-profile-" + grade + "[profile])" if mode == "aces" else "$(location :shadow_profile)",
    ]

def f9_study(targets, chart, validation_chart):
    # Refit the unmodified reference independently from any older selection.
    reference = {}
    for i, (grade, mode) in enumerate(targets):
        name = "f9-calibrate-" + grade
        path, _, profile = _inputs(grade, mode)
        generate(
            name = name,
            args = [
                "--chart", "$(location " + chart + ")",
                "--grade", path, "--mode", mode, "--profile", profile,
                "--batch", "0", "--refine", "--shard", str(i), "--lanes", str(len(targets)),
            ],
            outputs = {"result": "result.json"},
            tool = ":balance_fit_runner",
        )
        reference[grade + ".json"] = ":" + name + "[result]"
    source_tree(name = "f9-calibration", srcs = reference)

    _trials("screen", 41, chart, targets)
    _trials("final", 1, chart, targets)
    inputs = _chart(targets, chart)
    _a02_placements(inputs)
    generate(
        name = "f9-proposals",
        args = inputs + ["--trials", "$(location :f9-screen-trials)"],
        outputs = {"result": "result.json"},
        tool = ":f9_search_runner",
    )
    _jobs("place", 25, inputs, "f9-proposals", ":f9_search_runner", "f9-placements")
    generate(
        name = "f9-interior",
        args = ["--selection", "$(location :f9-proposals[result])", "--placements", "$(location :f9-placements)"],
        outputs = {"result": "result.json"},
        tool = ":f9_round_runner",
    )
    _jobs("round", 12, inputs, "f9-interior", ":f9_round_runner", "f9-rounds")
    generate(
        name = "f9-shortlist",
        args = ["--selection", "$(location :f9-interior[result])", "--rounds", "$(location :f9-rounds)"],
        outputs = {"result": "result.json"},
        tool = ":f9_round_runner",
    )
    # Reference and continuous control plus up to twelve nearest/grouped pairs.
    _trials("short", 26, chart, targets, "f9-shortlist")
    _scores("short", 26, inputs, "f9-shortlist")
    generate(
        name = "f9-finalists",
        args = ["--selection", "$(location :f9-shortlist[result])", "--scores", "$(location :f9-short-scores)"],
        outputs = {"result": "result.json", "scores": "scores.json"},
        tool = ":f9_collect_runner",
    )
    # At most twelve designs, each with up to two range reversions and a
    # safety-floor reversion. The reference already occupies slot zero.
    _trials("final", 44, chart, targets, "f9-finalists", offset = 1)
    validation = inputs + [
        "--validation", "$(location " + validation_chart + ")",
        "--validation-grades", "$(location :alternatives-validation-grades)",
        "--validation-profile", "$(location :weights-validation-chart[profile])",
    ]
    _scores("final", 45, validation, "f9-finalists")
    archive = read_root_config("lut_fit", "a02_frozen_report", "false") == "true"
    if archive:
        for key in ["report", "selected"]:
            native.export_file(
                name = "a02-archive-" + key,
                src = "results/control-study/a02-final-study/" + key + ".json",
                mode = "reference",
            )
    a02_report = ":a02-archive-report" if archive else ":a02-final-study[report]"
    selected = ":a02-archive-selected" if archive else ":a02-final-study[selected]"
    _a02_study(targets, chart, inputs, validation, a02_report, selected)
    _a02_highlights(targets, chart, validation, a02_report if archive else None)
    _b01_study(targets, chart, inputs, validation)
    _a02_recheck(validation, a02_report)
    _transitions(targets, chart, inputs, validation)
    generate(
        name = "f9-landmark-study",
        args = [
            "--selection", "$(location :f9-finalists[result])",
            "--shortlist", "$(location :f9-shortlist[result])",
            "--scores", "$(location :f9-final-scores)",
        ],
        outputs = {
            "report": "report.json", "summary": "summary.md",
            "retained": "retained.json", "leaders": "leaders.json",
        },
        tool = ":f9_report_runner",
    )
    # Optionally rebuild the historical UI from the completed reports. No
    # archived fits are inputs to the A02 search, scoring or decision.
    reports = []
    for study in ["f9-landmark-study", "f9-transition-study"]:
        report = study + "[report]"
        if read_root_config("lut_fit", "f9_frozen_reports", "false") == "true":
            report = study + "-archive"
            native.export_file(
                name = report,
                src = "results/control-study/" + study + "/report.json",
                mode = "reference",
            )
        reports.append("$(location :" + report + ")")
    generate(
        name = "f9-landmark-browser",
        args = ["--report", reports[0], "--transitions", reports[1]],
        outputs = {"html": "index.html"},
        tool = ":f9_html_runner",
    )
    generate(
        name = "f9-combined-browser",
        args = [
            "--historical", "$(location :balance-study-browser[html])",
            "--explorer", "$(location :f9-landmark-browser[html])",
        ],
        outputs = {"html": "index.html"},
        tool = ":f9_html_runner",
    )
    _browser_test("f9_browser_tests", {
        "F9_HTML": "$(location :f9-landmark-browser[html])",
        "F9_COMBINED": "$(location :f9-combined-browser[html])",
    })
    generate(
        name = "a02-final-browser",
        args = ["--report", "$(location " + a02_report + ")", "--a02"],
        outputs = {"html": "index.html"},
        tool = ":f9_html_runner",
    )
    generate(
        name = "a02-combined-browser",
        args = [
            "--historical", "$(location :balance-study-browser[html])",
            "--landmarks", "$(location :f9-landmark-browser[html])",
            "--explorer", "$(location :a02-final-browser[html])",
        ],
        outputs = {"html": "index.html"},
        tool = ":f9_html_runner",
    )
    _browser_test("a02_browser_tests", {
        "F9_HTML": "$(location :a02-final-browser[html])",
        "F9_COMBINED": "$(location :a02-combined-browser[html])",
    })

def _a02_highlights(targets, chart, validation, archive):
    # The fixed highlights fit has no dependency on any historical search.
    generate(
        name = "a02-1000-design",
        outputs = {"result": "result.json"},
        tool = ":a02_highlights_runner",
    )
    _trials("final", 1, chart, targets, "a02-1000-design", prefix = "a02-1000")
    _scores("final", 1, validation, "a02-1000-design", prefix = "a02-1000")
    frozen = read_root_config("lut_fit", "a02_frozen_1000", "false") == "true"
    if frozen:
        source_tree(name = "a02-1000-archive", srcs = {"0.json": "results/control-study/a02-1000-fits.json"})
    scores = ":a02-1000-archive" if frozen else ":a02-1000-final-scores"
    generate(
        name = "a02-1000-validation",
        args = ["--scores", "$(location " + scores + ")"] +
               (["--frozen"] if frozen else []) +
               (["--historical", "$(location " + archive + ")"] if archive else []) +
               (validation if archive or frozen else []),
        outputs = {"report": "report.json", "summary": "summary.md"},
        tool = ":a02_validation_runner",
    )
    native.python_test(
        name = "a02_1000_gate",
        srcs = ["tests/a02_1000_gate.py"],
        base_module = "",
        env = {
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
            "OPENBLAS_NUM_THREADS": "1",
            "REPORT": "$(location :a02-1000-validation[report])",
        },
        deps = [":a02_final", ":f9_model"],
    )

def _a02_recheck(validation, report):
    results = []
    codes = ["A02"] + ["A02-" + family + str(limit) for family in ["S", "I"] for limit in [2, 3, 4]]
    for i, code in enumerate(codes):
        name = "a02-recheck-" + code
        generate(
            name = name,
            args = validation + [
                "--historical", "$(location " + report + ")", "--code", code,
                "--slot", str(i), "--lanes", str(len(codes)),
            ],
            outputs = {"result": "result.json"},
            tool = ":a02_recheck_runner",
        )
        results.extend(["--result", "$(location :" + name + "[result])"])
    generate(
        name = "a02-numerical-review",
        args = results + [
            "--standard", "$(location :a02-1000-validation[report])",
            "--historical", "$(location " + report + ")",
        ],
        outputs = {"report": "report.json", "summary": "summary.md"},
        tool = ":a02_recheck_runner",
    )

def _b01_study(targets, chart, inputs, validation):
    if read_root_config("lut_fit", "a02_frozen_1000", "false") == "true":
        native.export_file(name = "b01-reference", src = "results/control-study/a02-1000-fits.json", mode = "reference")
        archive = ":b01-reference"
    else:
        archive = ":a02-1000-final-0-score[result]"
    generate(
        name = "b01-calibration",
        args = inputs + ["--archive", "$(location " + archive + ")"],
        outputs = {"result": "result.json"},
        tool = ":b01_calibrate_runner",
    )
    _b01_fits(targets, chart, "fixed")
    jobs = []
    for phase, count in [("seed", 8), ("refine", 2)]:
        previous = list(jobs)
        for slot in range(count):
            name = "b01-" + phase + "-" + str(slot)
            generate(
                name = name,
                args = inputs + [
                    "--calibration", "$(location :b01-calibration[result])",
                    "--slot", str(slot),
                ] + previous,
                outputs = {"result": "result.json"},
                tool = ":b01_place_runner",
            )
            jobs.extend(["--previous", "$(location :" + name + "[result])"])
    generate(
        name = "b01-selection",
        args = jobs,
        outputs = {"result": "result.json"},
        tool = ":b01_place_runner",
    )
    fixed = ":b01-fixed"
    continuous = ":b01-continuous"
    selection = ":b01-selection[result]"
    frozen = read_root_config("lut_fit", "b01_frozen", "false")
    root = "results/control-study/b01-trials/"
    if frozen in ("placement", "true"):
        native.export_file(name = "b01-archive-selection", src = root + "selection.json", mode = "reference")
        selection = ":b01-archive-selection"
    _b01_fits(targets, chart, "continuous", selection)
    if frozen == "true":
        # Replay completed runs without repeating placement or any local optimization.
        for label in ["fixed", "continuous"]:
            source_tree(name = "b01-archive-" + label, srcs = {
                grade + ".json": root + label + "/" + grade + ".json"
                for grade, _ in targets
            })
        fixed = ":b01-archive-fixed"
        continuous = ":b01-archive-continuous"
    generate(
        name = "b01-placement-report",
        args = ["--selection", "$(location " + selection + ")", "--grades"] + [g for g, _ in targets],
        outputs = {"summary": "placement.md"},
        tool = ":b01_preview_runner",
    )
    generate(
        name = "b01-study",
        args = validation + [
            "--archive", "$(location " + archive + ")",
            "--selection", "$(location " + selection + ")",
            "--fixed", "$(location " + fixed + ")",
            "--continuous", "$(location " + continuous + ")",
        ],
        outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html"},
        tool = ":b01_report_runner",
    )
    _browser_test("b01_browser_tests", {"B01_HTML": "$(location :b01-study[html])"})
    _b02_study(targets, chart, inputs, validation, selection, continuous)

def _b02_study(targets, chart, inputs, validation, b01, trials):
    lanes = 25
    placements = {}
    for i in range(98):
        name = "b02-screen-" + str(i)
        generate(
            name = name,
            args = inputs + [
                "--calibration", "$(location :b01-calibration[result])",
                "--selection", "$(location " + b01 + ")",
                "--trials", "$(location " + trials + ")",
                "--index", str(i), "--lanes", str(lanes),
            ] + (["--previous", "$(location :b02-screen-" + str(i - lanes) + "[result])"] if i >= lanes else []),
            outputs = {"result": "result.json"},
            tool = ":b02_screen_runner",
        )
        placements[str(i) + ".json"] = ":" + name + "[result]"
    source_tree(name = "b02-placements", srcs = placements)
    root = "results/control-study/b02/"
    frozen = read_root_config("lut_fit", "b02_frozen", "false")
    if frozen not in ("false", "placements", "trials", "replay"):
        fail("Unknown B02 replay phase")
    placed = ":b02-placements"
    if frozen != "false":
        source_tree(name = "b02-archived-placements", srcs = {k: root + "placements/" + k for k in placements})
        placed = ":b02-archived-placements"
    generate(
        name = "b02-selection",
        args = ["--placements", "$(location " + placed + ")", "--selection", "$(location " + b01 + ")"],
        outputs = {"result": "result.json"},
        tool = ":b02_search_runner",
    )
    selected = ["--selection", "$(location :b02-selection[result])"]
    generate(
        name = "b02-placement-report",
        args = selected,
        outputs = {"summary": "placement.md"},
        tool = ":b02_report_runner",
    )
    fitted = {}
    replay = {}
    for i in range(18):
        label = str(i)
        fit = "b02-fit-" + label
        args = selected + ["--index", label]
        generate(
            name = fit,
            args = inputs + args,
            outputs = {grade: grade + ".json" for grade, _ in targets},
            tool = ":b02_search_runner",
        )
        fitted[label] = ":" + fit
        folder = ":" + fit
        if frozen in ("trials", "replay"):
            folder = ":b02-archived-fit-" + label
            source_tree(name = folder[1:], srcs = {
                grade + ".json": root + "trials/" + label + "/" + grade + ".json"
                for grade, _ in targets
            })
        generate(
            name = "b02-replay-" + label,
            args = validation + args + ["--trials", "$(location " + folder + ")"],
            outputs = {"result": "result.json"},
            tool = ":b02_replay_runner",
        )
        replay[label + ".json"] = ":b02-replay-" + label + "[result]"
    source_tree(name = "b02-trials", srcs = fitted)
    source_tree(name = "b02-replay", srcs = replay)
    rows = ":b02-replay"
    if frozen == "replay":
        source_tree(name = "b02-archived-replay", srcs = {k: root + "replay/" + k for k in replay})
        rows = ":b02-archived-replay"
    generate(
        name = "b02-study",
        args = selected + ["--rows", "$(location " + rows + ")", "--archive", "$(location :b01-study[report])"],
        outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html"},
        tool = ":b02_report_runner",
    )
    _browser_test("b02_browser_tests", {"B02_HTML": "$(location :b02-study[html])"}, b02 = True)
    _b03_study(targets, inputs, validation, root, frozen)

def _b03_study(targets, inputs, validation, prior, b02_frozen):
    selection = ":b02-selection[result]"
    seeds = ":b02-trials"
    archive = ":b02-study[report]"
    if b02_frozen in ("trials", "replay"):
        source_tree(name = "b03-seeds", srcs = {str(i): ":b02-archived-fit-" + str(i) for i in range(18)})
        seeds = ":b03-seeds"
        native.export_file(name = "b03-prior", src = prior + "selection.json", mode = "reference")
        selection = ":b03-prior"
    if b02_frozen == "replay":
        native.export_file(name = "b03-archive", src = prior + "study/report.json", mode = "reference")
        archive = ":b03-archive"
    placements = {}
    for i in range(24):
        name = "b03-screen-" + str(i)
        generate(
            name = name,
            args = inputs + [
                "--calibration", "$(location :b01-calibration[result])",
                "--selection", "$(location " + selection + ")",
                "--trials", "$(location " + seeds + ")",
                "--index", str(i),
            ],
            outputs = {"result": "result.json"},
            tool = ":b03_screen_runner",
        )
        placements[str(i) + ".json"] = ":" + name + "[result]"
    source_tree(name = "b03-placements", srcs = placements)
    root = "results/control-study/b03/"
    frozen = read_root_config("lut_fit", "b03_frozen", "false")
    phases = ["false", "placements", "fits", "trials", "replay"]
    if frozen not in phases:
        fail("Unknown B03 checkpoint")
    placed = ":b03-placements"
    if frozen != "false":
        source_tree(name = "b03-archived-placements", srcs = {k: root + "placements/" + k for k in placements})
        placed = ":b03-archived-placements"
    generate(
        name = "b03-selection",
        args = ["--placements", "$(location " + placed + ")", "--selection", "$(location " + selection + ")"],
        outputs = {"result": "result.json"},
        tool = ":b03_search_runner",
    )
    selected = ["--selection", "$(location :b03-selection[result])"]
    generate(
        name = "b03-placement-report",
        args = selected,
        outputs = {"summary": "placement.md"},
        tool = ":b03_report_runner",
    )
    replay = {}
    groups = {"fits": {}, "trials": {}}
    for i in range(28):
        label = str(i)
        args = selected + ["--index", label]
        previous = []
        for phase, runner in [("fits", "search"), ("trials", "feasibility")]:
            name = "b03-" + phase + "-" + label
            generate(
                name = name,
                args = inputs + args + previous,
                outputs = {grade: grade + ".json" for grade, _ in targets},
                tool = ":b03_" + runner + "_runner",
            )
            groups[phase][label] = ":" + name
            if phases.index(frozen) >= phases.index(phase):
                name = "archived-" + name
                source_tree(name = name, srcs = {
                    grade + ".json": root + phase + "/" + label + "/" + grade + ".json"
                    for grade, _ in targets
                })
            previous = ["--trials", "$(location :" + name + ")"]
        generate(
            name = "b03-replay-" + label,
            args = validation + args + previous,
            outputs = {"result": "result.json"},
            tool = ":b03_replay_runner",
        )
        replay[label + ".json"] = ":b03-replay-" + label + "[result]"
    for phase, files in groups.items():
        source_tree(name = "b03-" + phase, srcs = files)
    source_tree(name = "b03-replay", srcs = replay)
    rows = ":b03-replay"
    if frozen == "replay":
        source_tree(name = "b03-archived-replay", srcs = {k: root + "replay/" + k for k in replay})
        rows = ":b03-archived-replay"
    generate(
        name = "b03-study",
        args = selected + ["--rows", "$(location " + rows + ")", "--archive", "$(location " + archive + ")"],
        outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html"},
        tool = ":b03_report_runner",
    )
    _browser_test("b03_browser_tests", {"B03_HTML": "$(location :b03-study[html])"}, b03 = True)
    _b04_study(targets, inputs, validation, root, frozen)

def _b04_study(targets, inputs, validation, prior, b03_frozen):
    seeds = ":b03-trials"
    selection = ":b03-selection[result]"
    archive = ":b03-study[report]"
    if b03_frozen in ("trials", "replay"):
        source_tree(name = "b04-seeds", srcs = {str(i): ":archived-b03-trials-" + str(i) for i in range(28)})
        seeds = ":b04-seeds"
        native.export_file(name = "b04-prior", src = prior + "selection.json", mode = "reference")
        selection = ":b04-prior"
    if b03_frozen == "replay":
        native.export_file(name = "b04-archive", src = prior + "study/report.json", mode = "reference")
        archive = ":b04-archive"
    training = inputs + ["--calibration", "$(location :b01-calibration[result])"]
    warm = ["--selection", "$(location " + selection + ")", "--trials", "$(location " + seeds + ")"]
    root = "results/control-study/b04/"
    frozen = read_root_config("lut_fit", "b04_frozen", "false")
    phases = ["false", "geometry", "responses", "placements", "fits", "trials", "replay", "guards"]
    if frozen not in phases:
        fail("Unknown B04 checkpoint")

    def checkpoint(phase, files):
        name = "b04-" + phase
        source_tree(name = name, srcs = files)
        if phases.index(frozen) >= phases.index(phase):
            name = "archived-" + name
            source_tree(name = name, srcs = {k: root + phase + "/" + k for k in files})
        return "$(location :" + name + ")"

    def batch(phase, count, args):
        files = {}
        for i in range(count):
            name = "b04-" + phase + "-" + str(i)
            generate(
                name = name,
                args = training + args + ["--index", str(i)],
                outputs = {"result": "result.json"},
                tool = ":b04_screen_runner",
            )
            files[str(i) + ".json"] = ":" + name + "[result]"
        return checkpoint(phase, files)

    geometry = batch("geometry", 24, warm)
    generate(
        name = "b04-parents",
        args = ["--geometry", geometry],
        outputs = {"result": "result.json"},
        tool = ":b04_search_runner",
    )
    responses = batch("responses", 24, warm + ["--parents", "$(location :b04-parents[result])"])
    generate(
        name = "b04-screen",
        args = ["--geometry", geometry, "--responses", responses],
        outputs = {"result": "result.json", "summary": "screen.md"},
        tool = ":b04_search_runner",
    )
    finalists = ["--finalists", "$(location :b04-screen[result])"]
    placements = batch("placements", 6, finalists)
    generate(
        name = "b04-selection",
        args = finalists + ["--selection", "$(location " + selection + ")", "--placements", placements],
        outputs = {"result": "result.json"},
        tool = ":b04_search_runner",
    )
    groups = {"fits": {}, "trials": {}}

    def replay_one(i, selected):
        label = str(i)
        args = selected + ["--index", label]
        previous = []
        for phase in ("fits", "trials"):
            name = "b04-" + phase + "-" + label
            generate(
                name = name,
                args = inputs + args + previous,
                outputs = {grade: grade + ".json" for grade, _ in targets},
                tool = ":b04_search_runner",
            )
            if i < 10:
                groups[phase][label] = ":" + name
            if i < 10 and phases.index(frozen) >= phases.index(phase):
                name = "archived-" + name
                source_tree(name = name, srcs = {
                    grade + ".json": root + phase + "/" + label + "/" + grade + ".json"
                    for grade, _ in targets
                })
            previous = ["--trials", "$(location :" + name + ")"]
        generate(
            name = "b04-replay-" + label,
            args = validation + args + previous,
            outputs = {"result": "result.json"},
            tool = ":b04_replay_runner",
        )
        return ":b04-replay-" + label + "[result]"

    selected = ["--selection", "$(location :b04-selection[result])"]
    replay = {str(i) + ".json": replay_one(i, selected) for i in range(10)}
    for phase, files in groups.items():
        source_tree(name = "b04-" + phase, srcs = files)
    rows = checkpoint("replay", replay)
    report = selected + ["--rows", rows, "--archive", "$(location " + archive + ")"]
    generate(
        name = "b04-comparison",
        args = report,
        outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html"},
        tool = ":b04_report_runner",
    )
    generate(
        name = "b04-guards",
        args = report + ["--select-guards"],
        outputs = {"result": "result.json"},
        tool = ":b04_report_runner",
    )
    guarded = ["--selection", "$(location :b04-guards[result])"]
    guards = {str(i) + ".json": replay_one(i, guarded) for i in (10, 11)}
    source_tree(name = "b04-guard-replays", srcs = guards)
    if frozen in ("replay", "guards"):
        replay = {key: root + "replay/" + key for key in replay}
    if frozen == "guards":
        guards = {key: root + "guards/" + key for key in guards}
    source_tree(name = "b04-all-replays", srcs = replay | guards)
    generate(
        name = "b04-study",
        args = guarded + ["--rows", "$(location :b04-all-replays)", "--archive", "$(location " + archive + ")"],
        outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html"},
        tool = ":b04_report_runner",
    )
    _browser_test("b04_browser_tests", {"B04_HTML": "$(location :b04-study[html])"}, b04 = True)
    _b05_study(targets, inputs, validation, training, warm, root, frozen)

def _b05_study(targets, inputs, validation, training, warm, prior, b04_frozen):
    archive = ":b04-study[report]"
    if b04_frozen == "guards":
        native.export_file(name = "b05-archive", src = prior + "study/report.json", mode = "reference")
        archive = ":b05-archive"
    root = "results/control-study/b05/"
    phases = ["false", "geometry", "placements", "fits", "trials", "replay"]
    frozen = phases.index(read_root_config("lut_fit", "b05_frozen", "false"))

    def batch(phase, count, args):
        files = {}
        for i in range(count):
            name = "b05-" + phase + "-" + str(i)
            generate(
                name = name,
                args = training + args + ["--index", str(i)],
                outputs = {"result": "result.json"},
                tool = ":b05_screen_runner",
            )
            files[str(i) + ".json"] = ":" + name + "[result]"
        return checkpoint(phase, files)

    def checkpoint(phase, files):
        name = "b05-" + phase
        source_tree(name = name, srcs = files)
        if frozen >= phases.index(phase):
            name = "archived-" + name
            source_tree(name = name, srcs = {k: root + phase + "/" + k for k in files})
        return "$(location :" + name + ")"

    geometry = batch("geometry", 8, warm)
    generate(
        name = "b05-screen",
        args = ["--geometry", geometry],
        outputs = {"result": "result.json", "summary": "screen.md"},
        tool = ":b05_search_runner",
    )
    finalists = ["--finalists", "$(location :b05-screen[result])"]
    placements = batch("placements", 6, finalists)
    generate(
        name = "b05-selection",
        args = finalists + ["--placements", placements],
        outputs = {"result": "result.json"},
        tool = ":b05_search_runner",
    )
    selected = ["--selection", "$(location :b05-selection[result])"]
    groups = {"fits": {}, "trials": {}}
    replay = {}
    for i in range(6):
        label = str(i)
        args = selected + ["--index", label]
        previous = []
        for phase in ("fits", "trials"):
            name = "b05-" + phase + "-" + label
            generate(
                name = name,
                args = inputs + args + previous,
                outputs = {grade: grade + ".json" for grade, _ in targets},
                tool = ":b05_search_runner",
            )
            groups[phase][label] = ":" + name
            if frozen >= phases.index(phase):
                name = "archived-" + name
                source_tree(name = name, srcs = {
                    grade + ".json": root + phase + "/" + label + "/" + grade + ".json"
                    for grade, _ in targets
                })
            previous = ["--trials", "$(location :" + name + ")"]
        generate(
            name = "b05-replay-" + label,
            args = validation + args + previous,
            outputs = {"result": "result.json"},
            tool = ":b05_replay_runner",
        )
        replay[label + ".json"] = ":b05-replay-" + label + "[result]"
    for phase, files in groups.items():
        source_tree(name = "b05-" + phase, srcs = files)
    rows = checkpoint("replay", replay)
    reference = ["--archive", "$(location " + archive + ")"]
    generate(
        name = "b05-diagnostics",
        args = inputs + reference + ["--geometry", geometry],
        outputs = {"result": "result.json"},
        tool = ":b05_diagnostics_runner",
    )
    generate(
        name = "b05-study",
        args = selected + reference + ["--rows", rows, "--diagnostics", "$(location :b05-diagnostics[result])"],
        outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html"},
        tool = ":b05_report_runner",
    )
    _browser_test("b05_browser_tests", {"B05_HTML": "$(location :b05-study[html])"}, b05 = True)
    _b06_study(targets, inputs, validation, training, root, frozen == phases.index("replay"))

def _b06_study(targets, inputs, validation, training, prior, archived):
    archive = ":b05-study[report]"
    if archived:
        native.export_file(name = "b06-archive", src = prior + "study/report.json", mode = "reference")
        archive = ":b06-archive"
    reference = ["--archive", "$(location " + archive + ")"]
    generate(
        name = "b06-history",
        args = inputs + reference,
        outputs = {"result": "result.json"},
        tool = ":b06_archive_runner",
    )
    root = "results/control-study/b06/"
    phases = ["false", "singles", "cross", "placements", "fits", "trials", "replay"]
    frozen = phases.index(read_root_config("lut_fit", "b06_frozen", "false"))

    def checkpoint(phase, files):
        name = "b06-" + phase
        source_tree(name = name, srcs = files)
        if frozen >= phases.index(phase):
            name = "archived-" + name
            source_tree(name = name, srcs = {k: root + phase + "/" + k for k in files})
        return "$(location :" + name + ")"

    def batch(phase, count, args):
        files = {}
        for i in range(count):
            name = "b06-" + phase + "-" + str(i)
            generate(
                name = name,
                args = training + args + ["--index", str(i)],
                outputs = {"result": "result.json"},
                tool = ":b06_screen_runner",
            )
            files[str(i) + ".json"] = ":" + name + "[result]"
        return checkpoint(phase, files)

    singles = ["--singles", batch("singles", 30, reference)]

    def choose(name, args):
        generate(
            name = name,
            args = args,
            outputs = {"result": "result.json"},
            tool = ":b06_search_runner",
        )
        return "$(location :" + name + "[result])"

    groups = choose("b06-groups", singles)
    crossed = batch("cross", 20, reference + ["--cross", groups])
    finalists = ["--finalists", choose("b06-screen", singles + ["--cross", crossed])]
    placements = batch("placements", 8, finalists)
    selection = choose("b06-selection", finalists + ["--placements", placements])
    selected = ["--selection", selection]
    groups = {"fits": {}, "trials": {}}
    replay = {}
    for i in range(8):
        label = str(i)
        args = selected + ["--index", label]
        previous = []
        for phase in ("fits", "trials"):
            name = "b06-" + phase + "-" + label
            generate(
                name = name,
                args = inputs + args + previous,
                outputs = {grade: grade + ".json" for grade, _ in targets},
                tool = ":b06_search_runner",
            )
            groups[phase][label] = ":" + name
            if frozen >= phases.index(phase):
                name = "archived-" + name
                source_tree(name = name, srcs = {
                    grade + ".json": root + phase + "/" + label + "/" + grade + ".json"
                    for grade, _ in targets
                })
            previous = ["--trials", "$(location :" + name + ")"]
        generate(
            name = "b06-replay-" + label,
            args = validation + args + previous,
            outputs = {"result": "result.json"},
            tool = ":b06_replay_runner",
        )
        replay[label + ".json"] = ":b06-replay-" + label + "[result]"
    for phase, files in groups.items():
        source_tree(name = "b06-" + phase, srcs = files)
    rows = checkpoint("replay", replay)
    generate(
        name = "b06-study",
        args = selected + reference + [
            "--rows", rows,
            "--history", "$(location :b06-history[result])",
            "--photos", "$(location :inputs-b06)",
        ],
        outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html"},
        tool = ":b06_report_runner",
    )
    _browser_test("b06_browser_tests", {"B06_HTML": "$(location :b06-study[html])"}, b06 = True)
    _b07_study(targets, inputs, validation, training, root, frozen == phases.index("replay"))

def _b07_study(targets, inputs, validation, training, prior, archived):
    archive = ":b06-study[report]"
    if archived:
        native.export_file(name = "b07-reference", src = prior + "study/report.json", mode = "reference")
        archive = ":b07-reference"
    reference = ["--archive", "$(location " + archive + ")"]
    generate(
        name = "b07-history",
        args = inputs + reference,
        outputs = {"result": "result.json"},
        tool = ":b07_archive_runner",
    )
    first = _b07_round(targets, inputs, validation, training, reference)
    common = reference + ["--history", "$(location :b07-history[result])"]
    generate(
        name = "b07-verdict",
        args = common + first,
        outputs = {"result": "result.json"},
        tool = ":b07_report_runner",
    )
    # Only the binary decision is visible to the training process.
    generate(
        name = "b07-trigger",
        args = ["--report", "$(location :b07-verdict[result])"],
        outputs = {"result": "result.json"},
        tool = ":b07_report_runner",
    )
    generate(
        name = "b07-proposals",
        args = first[:2] + ["--trigger", "$(location :b07-trigger[result])"],
        outputs = {"result": "result.json"},
        tool = ":b07_search_runner",
    )
    retry = _b07_round(targets, inputs, validation, training, reference, ["--proposals", "$(location :b07-proposals[result])"])
    generate(
        name = "b07-retry-verdict",
        args = common + first + retry,
        outputs = {"result": "result.json"},
        tool = ":b07_report_runner",
    )
    use_retry = read_root_config("lut_fit", "b07_adaptive", "false") == "true"
    verdict = "b07-retry-verdict" if use_retry else "b07-verdict"
    report = ["--report", "$(location :" + verdict + "[result])"]
    previews = []
    lanes = 6
    for i in range(lanes):
        name = "b07-preview-" + str(i)
        generate(
            name = name,
            args = report + ["--photos", "$(location :inputs-b06)", "--index", str(i), "--lanes", str(lanes)],
            outputs = {"result": "result.json"},
            tool = ":b07_report_runner",
        )
        previews.extend(["--preview", "$(location :" + name + "[result])"])
    generate(
        name = "b07-study",
        args = report + previews,
        outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html"},
        tool = ":b07_report_runner",
    )
    _browser_test("b07_browser_tests", {"B07_HTML": "$(location :b07-study[html])"}, b07 = True)
    _b08_study(targets, inputs, validation, training)

def _b08_study(targets, inputs, validation, training):
    prior = ":b07-study[report]"
    if read_root_config("lut_fit", "b07_frozen", "false") == "replay":
        native.export_file(name = "b08-reference", src = "results/control-study/b07/study/report.json", mode = "reference")
        prior = ":b08-reference"
    reference = ["--archive", "$(location " + prior + ")"]
    root = "results/control-study/b08/"
    phases = ["false", "screens", "placements", "fits", "trials", "replay", "long-fits", "long-trials", "long-replay"]
    frozen = phases.index(read_root_config("lut_fit", "b08_frozen", "false"))

    def checkpoint(phase, files):
        name = "b08-" + phase
        source_tree(name = name, srcs = files)
        if frozen >= phases.index(phase):
            name = "archived-" + name
            source_tree(name = name, srcs = {k: root + phase + "/" + k for k in files})
        return "$(location :" + name + ")"

    def batch(phase, count, args):
        files = {}
        for i in range(count):
            name = "b08-" + phase + "-" + str(i)
            generate(
                name = name,
                args = training + args + ["--index", str(i), "--lanes", str(count)],
                outputs = {"result": "result.json"},
                tool = ":b08_screen_runner",
            )
            files[str(i) + ".json"] = ":" + name + "[result]"
        return checkpoint(phase, files)

    def choose(label, args):
        name = "b08-" + label
        generate(
            name = name,
            args = args,
            outputs = {"result": "result.json"},
            tool = ":b08_search_runner",
        )
        return "$(location :" + name + "[result])"

    screens = batch("screens", 72, reference)
    finalists = ["--finalists", choose("shortlist", ["--screens", screens] + reference)]
    placements = batch("placements", 12, finalists)
    selection = choose("selection", finalists + ["--placements", placements])

    probes = {}
    for i in range(4):
        name = "b08-shadow-" + str(i)
        generate(
            name = name,
            args = inputs + reference + ["--selection", selection, "--index", str(i)],
            outputs = {"result": "result.json"},
            tool = ":b08_shadow_runner",
        )
        probes[str(i) + ".json"] = ":" + name + "[result]"
    source_tree(name = "b08-shadow", srcs = probes)

    def compare(prefix, selected, starts, lanes):
        groups = {"fits": {}, "trials": {}}
        replay = {}
        for i in range(lanes):
            label = str(i)
            args = ["--selection", selected, "--starts", str(starts), "--index", label, "--lanes", str(lanes)]
            previous = []
            for phase in ("fits", "trials"):
                name = "b08-" + prefix + phase + "-" + label
                generate(
                    name = name,
                    args = inputs + args + previous,
                    outputs = {grade: grade + ".json" for grade, _ in targets},
                    tool = ":b08_search_runner",
                )
                groups[phase][label] = ":" + name
                if frozen >= phases.index(prefix + phase):
                    name = "archived-" + name
                    source_tree(name = name, srcs = {
                        grade + ".json": root + prefix + phase + "/" + label + "/" + grade + ".json"
                        for grade, _ in targets
                    })
                previous = ["--trials", "$(location :" + name + ")"]
            name = "b08-" + prefix + "replay-" + label
            generate(
                name = name,
                args = validation + args + previous,
                outputs = {"result": "result.json"},
                tool = ":b08_replay_runner",
            )
            replay[label + ".json"] = ":" + name + "[result]"
        for phase, files in groups.items():
            source_tree(name = "b08-" + prefix + phase, srcs = files)
        return checkpoint(prefix + "replay", replay)

    rows = compare("", selection, 2, 13)
    generate(
        name = "b08-constants",
        args = training + reference,
        outputs = {"result": "result.json"},
        tool = ":b08_constants_runner",
    )
    common = reference + ["--selection", selection, "--rows", rows, "--constants", "$(location :b08-constants[result])"]
    generate(
        name = "b08-confirmation",
        args = common + ["--confirm"],
        outputs = {"result": "result.json"},
        tool = ":b08_report_runner",
    )
    confirmation = "$(location :b08-confirmation[result])"
    generate(
        name = "b08-a02-selection",
        args = inputs[:2],
        outputs = {"result": "result.json"},
        tool = ":b08_a02_runner",
    )
    a02 = ["--selection", "$(location :b08-a02-selection[result])"]
    for stage, data, outputs in [
        ("fits", inputs, {grade: grade + ".json" for grade, _ in targets}),
        ("trials", inputs, {grade: grade + ".json" for grade, _ in targets}),
        ("replay", validation, {"result": "result.json"}),
    ]:
        name = "b08-a02-" + stage
        generate(
            name = name,
            args = data + a02,
            outputs = outputs,
            tool = ":b08_a02_runner",
        )
        a02 = a02[:2] + ["--trials", "$(location :" + name + ")"]
    long_rows = compare("long-", confirmation, 4, 4)
    _b08_publish("short-", common, 7)
    _b08_publish("", common + [
        "--confirmation", confirmation, "--long-rows", long_rows,
        "--a02", "$(location :b08-a02-replay[result])", "--shadow", "$(location :b08-shadow)",
    ], 4)
    b09_study(targets, inputs, validation, training, reference)
    _browser_test("b11_browser_fixture_tests", {}, b11 = True)
    _browser_test("b11_browser_tests", {"B11_HTML": "$(location :b11-view[html])"}, b11 = True)
    _browser_test("b09_a02_browser_tests", {
        "B09_HTML": "$(location :b09-a02-comparison[html])",
        "B09_A02": "1",
    }, b09 = True)
    _browser_test("b09_short_browser_tests", {"B09_HTML": "$(location :b09-short-study[html])"}, b09 = True)
    _browser_test("b09_browser_tests", {"B09_HTML": "$(location :b09-study[html])"}, b09 = True)

def _b08_publish(label, args, lanes):
    prefix = "b08-" + label
    generate(
        name = prefix + "verdict",
        args = args,
        outputs = {"result": "result.json"},
        tool = ":b08_report_runner",
    )
    report = ["--report", "$(location :" + prefix + "verdict[result])"]
    previews = []
    for i in range(lanes):
        name = prefix + "preview-" + str(i)
        generate(
            name = name,
            args = report + ["--photos", "$(location :inputs-b06)", "--index", str(i), "--lanes", str(lanes)],
            outputs = {"result": "result.json"},
            tool = ":b08_report_runner",
        )
        previews.extend(["--preview", "$(location :" + name + "[result])"])
    generate(
        name = prefix + "study",
        args = report + previews,
        outputs = {"report": "report.json", "summary": "summary.md", "html": "index.html"},
        tool = ":b08_report_runner",
    )
    _browser_test("b08_" + ("short_" if label else "") + "browser_tests",
                  {"B08_HTML": "$(location :" + prefix + "study[html])"}, b08 = True)

def _b07_round(targets, inputs, validation, training, reference, proposals = []):
    root = "results/control-study/b07/" + ("retry/" if proposals else "")
    phases = ["false", "screens", "placements", "fits", "trials", "replay"]
    key = "b07_retry_frozen" if proposals else "b07_frozen"
    frozen = phases.index(read_root_config("lut_fit", key, "false"))
    prefix = "b07-retry-" if proposals else "b07-"
    lanes = 8 if proposals else 10

    def checkpoint(phase, files):
        name = prefix + phase
        source_tree(name = name, srcs = files)
        if frozen >= phases.index(phase):
            name = "archived-" + name
            source_tree(name = name, srcs = {k: root + phase + "/" + k for k in files})
        return "$(location :" + name + ")"

    def batch(phase, count, args):
        files = {}
        for i in range(count):
            name = prefix + phase + "-" + str(i)
            generate(
                name = name,
                args = training + args + ["--index", str(i), "--lanes", str(count)],
                outputs = {"result": "result.json"},
                tool = ":b07_screen_runner",
            )
            files[str(i) + ".json"] = ":" + name + "[result]"
        return checkpoint(phase, files)

    def choose(label, args):
        name = prefix + label
        generate(
            name = name,
            args = args + ["--lanes", str(lanes)],
            outputs = {"result": "result.json"},
            tool = ":b07_search_runner",
        )
        return "$(location :" + name + "[result])"

    screens = batch("screens", 24 if proposals else 40, reference + proposals)
    finalists = ["--finalists", choose("shortlist", ["--screens", screens] + proposals)]
    placements = batch("placements", lanes, finalists)
    selection = choose("selection", finalists + ["--placements", placements])
    selected = ["--selection", selection]
    groups = {"fits": {}, "trials": {}}
    replay = {}
    for i in range(lanes):
        label = str(i)
        args = selected + ["--index", label, "--lanes", str(lanes)]
        previous = []
        for phase in ("fits", "trials"):
            name = prefix + phase + "-" + label
            generate(
                name = name,
                args = inputs + args + previous,
                outputs = {grade: grade + ".json" for grade, _ in targets},
                tool = ":b07_search_runner",
            )
            groups[phase][label] = ":" + name
            if frozen >= phases.index(phase):
                name = "archived-" + name
                source_tree(name = name, srcs = {
                    grade + ".json": root + phase + "/" + label + "/" + grade + ".json"
                    for grade, _ in targets
                })
            previous = ["--trials", "$(location :" + name + ")"]
        generate(
            name = prefix + "replay-" + label,
            args = validation + args + previous,
            outputs = {"result": "result.json"},
            tool = ":b07_replay_runner",
        )
        replay[label + ".json"] = ":" + prefix + "replay-" + label + "[result]"
    for phase, files in groups.items():
        source_tree(name = prefix + phase, srcs = files)
    return selected + ["--rows", checkpoint("replay", replay)]

def _b01_fits(targets, chart, label, selection = None):
    files = {}
    fixed = label == "fixed"
    for i, (grade, mode) in enumerate(targets):
        name = "b01-" + label + "-" + grade
        generate(
            name = name,
            args = _chart([(grade, mode)], chart) + [
                "--slot", str(i), "--lanes", "17" if fixed else "9",
            ] + ([] if fixed else ["--selection", "$(location " + selection + ")"]),
            outputs = {"result": grade + ".json"},
            tool = ":b01_fit_runner",
        )
        files[grade + ".json"] = ":" + name + "[result]"
    source_tree(name = "b01-" + label, srcs = files)

def _a02_placements(inputs):
    files = {}
    for family in range(6):
        previous = []
        for phase, count in [("seed", 4), ("refine", 2)]:
            for slot in range(count):
                index = count * family + slot
                name = "a02-" + phase + "-" + str(index)
                generate(
                    name = name,
                    args = inputs + [
                        "--calibration", "$(location :f9-calibration)",
                        "--index", str(index), "--lanes", str(6 * count),
                    ] + (previous if phase == "refine" else []),
                    outputs = {"result": "result.json"},
                    tool = ":a02_place_runner",
                )
                if phase == "seed":
                    previous.extend(["--previous", "$(location :" + name + "[result])"])
                files[phase + "-" + str(index) + ".json"] = ":" + name + "[result]"
    source_tree(name = "a02-placements", srcs = files)

def _a02_study(targets, chart, inputs, validation, report, selected):
    # Eight rounding workers and 24 independent grade queues run together.
    # The first five full-budget designs are known before the holdout replay.
    rounds = {}
    for index in range(8):
        name = "a02-round-" + str(index)
        generate(
            name = name,
            args = inputs + [
                "--calibration", "$(location :f9-calibration)",
                "--selection", "$(location :a02-placements)",
                "--index", str(index), "--lanes", "32",
            ],
            outputs = {"result": "result.json"},
            tool = ":a02_round_runner",
        )
        rounds[str(index) + ".json"] = ":" + name + "[result]"
    source_tree(name = "a02-rounds", srcs = rounds)
    for name, args in [
        ("a02-fixed", []),
        ("a02-shortlist", ["--rounds", "$(location :a02-rounds)"]),
        ("a02-finalists", ["--selection", "$(location :a02-shortlist[result])", "--scores", "$(location :a02-short-scores)"]),
    ]:
        generate(
            name = name,
            args = args,
            outputs = {"result": "result.json"},
            tool = ":a02_portfolio_runner",
        )
    fixed = _trials("final", 5, chart, targets, "a02-fixed", prefix = "a02", first_lane = 8)
    _trials("short", 13, chart, targets, "a02-shortlist", prefix = "a02", previous = fixed)
    _scores("short", 13, inputs, "a02-shortlist", prefix = "a02")
    # Up to six finalists, plus 2 + 1 narrower boxes per highlight layout.
    _trials("final", 12, chart, targets, "a02-finalists", offset = 5, prefix = "a02")
    _scores("final", 17, validation, "a02-finalists", prefix = "a02")
    generate(
        name = "a02-final-study",
        args = ["--selection", "$(location :a02-finalists[result])", "--scores", "$(location :a02-final-scores)"],
        outputs = {
            "report": "report.json", "summary": "summary.md",
            "selected": "selected.json", "leaders": "leaders.json",
        },
        tool = ":a02_report_runner",
    )
    native.python_test(
        name = "a02_final_tests",
        srcs = ["tests/a02_final_test.py"],
        base_module = "",
        env = {
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
            "OPENBLAS_NUM_THREADS": "1",
            "SELECTED": "$(location " + selected + ")",
            "REPORT": "$(location " + report + ")",
        },
        deps = [":a02_model", ":f9_model"],
    )

def _transitions(targets, chart, inputs, validation):
    # Each family learns its own A against the same frozen F9-044 layout.
    # The warm placement fit only estimates A. Every surviving family then
    # gets its own independent fits of all open and display settings.
    tool = ":f9_transition_run_runner"
    results = []
    lanes = {}
    for i in range(11):
        prefix = "f9-transition-" + str(i)
        folder = "f9-calibration"
        selected = []
        if i:
            selection = prefix + "-placement"
            generate(
                name = selection,
                args = inputs + [
                    "--calibration", "$(location :f9-calibration)",
                    "--index", str(i - 1), "--slot", str(i - 1), "--lanes", "10",
                ],
                outputs = {"result": "result.json"},
                tool = tool,
            )
            selected = ["--selection", "$(location :" + selection + "[result])"]
            folder = prefix + "-trials"
            files = {}
            for grade, mode in targets:
                name = prefix + "-" + grade
                cost, slot = min([(lanes.get(j, (0, None))[0], j) for j in range(32)])
                args = _chart([(grade, mode)], chart) + selected + ["--slot", str(slot), "--lanes", "32"]
                if slot in lanes:
                    args.extend(["--previous", "$(location :" + lanes[slot][1] + "[done])"])
                generate(
                    name = name,
                    args = args,
                    outputs = {"result": grade + ".json", "done": "done"},
                    tool = tool,
                )
                lanes[slot] = (cost + (2 if mode == "aces" else 1), name)
                files[grade + ".json"] = ":" + name + "[result]"
            source_tree(name = folder, srcs = files)
        score = prefix + "-score"
        generate(
            name = score,
            args = validation + selected + ["--trials", "$(location :" + folder + ")", "--slot", str(i), "--lanes", "11"],
            outputs = {"result": "result.json"},
            tool = tool,
        )
        results.extend(["--result", "$(location :" + score + "[result])"])
    generate(
        name = "f9-transition-study",
        args = results,
        outputs = {"report": "report.json", "summary": "summary.md"},
        tool = ":f9_transition_report_runner",
    )

def _scores(phase, count, inputs, selection, prefix = "f9"):
    scores = {}
    for i in range(count):
        trials = prefix + "-" + phase + "-" + str(i)
        name = trials + "-score"
        generate(
            name = name,
            args = inputs + [
                "--phase", phase,
                "--trials", "$(location :" + trials + ")",
                "--selection", "$(location :" + selection + "[result])",
                "--index", str(i),
            ],
            outputs = {"result": "result.json"},
            tool = ":f9_score_runner",
        )
        scores[str(i) + ".json"] = ":" + name + "[result]"
    source_tree(name = prefix + "-" + phase + "-scores", srcs = scores)

def _jobs(prefix, count, inputs, selection, tool, collection):
    slots = {}
    for i in range(count):
        name = "f9-" + prefix + "-" + str(i)
        generate(
            name = name,
            args = inputs + [
                "--calibration", "$(location :f9-calibration)",
                "--selection", "$(location :" + selection + "[result])",
                "--index", str(i), "--lanes", str(count),
            ],
            outputs = {"result": "result.json"},
            tool = tool,
        )
        slots[str(i) + ".json"] = ":" + name + "[result]"
    source_tree(name = collection, srcs = slots)

def _library(name, deps, runner = False, visibility = []):
    native.python_library(
        name = name,
        srcs = {name + ".py": "src/" + name + ".py"},
        base_module = _PACKAGE,
        deps = [":" + d for d in deps],
        visibility = visibility,
    )
    if runner:
        native.python_binary(name = name + "_runner", main_module = _PACKAGE + "." + name, deps = [":" + name])

def _test(name, extra = [], library = None):
    native.python_test(
        name = name + "_tests",
        srcs = ["tests/" + name + "_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [":" + (library or name), ":warp_cost"] + [":" + dep for dep in extra],
    )

def _chart(targets, chart):
    return ["--chart", "$(location " + chart + ")"] + [
        v for grade, mode in targets for v in ["--input"] + _inputs(grade, mode)
    ]

def _trials(phase, count, chart, targets, selection = None, offset = 0, prefix = "f9", first_lane = 0, previous = None):
    # Share compiler work across short fits. Use separate CPU queues for
    # individual grades on the longer fits and spread the slower display jobs.
    screen = phase == "screen"
    display = [t for t in targets if t[1] == "aces"]
    groups = ([display[:3], display[3:5], display[5:], [t for t in targets if t[1] == "xyz"]]
              if screen else [[t] for t in targets])
    lanes = {}
    size = min(32, first_lane + count * len(groups))
    runs = {}
    for index in range(offset, offset + count):
        files = {}
        for k, group in enumerate(groups):
            name = prefix + "-" + phase + "-" + str(index) + "-" + str(k)
            cost, slot = min([(lanes.get(i, (0, None))[0], i) for i in range(first_lane, size)])
            args = _chart(group, chart) + [
                "--phase", phase, "--index", str(index),
                "--slot", str(slot), "--lanes", str(size),
            ]
            if selection:
                args.extend(["--selection", "$(location :" + selection + "[result])"])
            prior = lanes.get(slot) or (previous or {}).get(slot)
            if prior:
                args.extend(["--previous", "$(location :" + prior[1] + "[done])"])
            generate(
                name = name,
                args = args,
                outputs = {grade: grade + ".json" for grade, _ in group} | {"done": "done"},
                tool = ":f9_fit_runner",
            )
            for grade, _ in group:
                files[grade + ".json"] = ":" + name + "[" + grade + "]"
            lanes[slot] = (cost + (2 if group[0][1] == "aces" else 1) * len(group), name)
        group_name = prefix + "-" + phase + "-" + str(index)
        source_tree(name = group_name, srcs = files)
        runs[str(index)] = ":" + group_name
    source_tree(name = prefix + "-" + phase + ("-reference" if phase == "final" and not offset else "-trials"), srcs = runs)
    return lanes

def _browser_test(name, inputs, b02 = False, b03 = False, b04 = False, b05 = False, b06 = False, b07 = False, b08 = False, b09 = False, b11 = False, b12 = False):
    study = "b12" if b12 else "b11" if b11 else "b09" if b09 else "b08" if b08 else "b07" if b07 else "b06" if b06 else "b05" if b05 else "b04" if b04 else "b03" if b03 else "b02" if b02 else "f9"
    native.python_test(
        name = name,
        srcs = ["tests/" + study + "_browser_test.py"] + (["tests/b11_view_test.py"] if b11 else []),
        base_module = "",
        env = {
            "BROWSER": "$(location //tools/web-build:chromium)",
            "BROWSER_LIBS": "$(location :browser_libs[libraries])",
            "BROWSER_FONTS": "$(location //products/perceptual-grade-book/print:pdf_fonts)",
            "NODE": "$(location //tools/web-build:node[binary])",
            "NPM": "$(location //tools/web-build:npm)",
            "OPENBLAS_NUM_THREADS": "1",
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
        } | inputs,
        deps = [":b12_browser"] if b12 else [":" + study + "_view"] if b09 or b11 else [":" + study + "_report"] if study != "f9" else [":f9_html"],
    )
