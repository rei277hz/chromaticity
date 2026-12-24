"""F9-044 and A02 studies. Only frozen finalists access validation pixels."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"

def f9_libraries():
    _library("a02_model", ["f9_layout"])
    _library("a02_highlights", ["a02_model"], runner = True,
             visibility = ["//products/perceptual-grade-dctl/tests:a02_reference"])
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

def _test(name, extra = []):
    native.python_test(
        name = name + "_tests",
        srcs = ["tests/" + name + "_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [":" + name, ":warp_cost"] + [":" + dep for dep in extra],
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

def _browser_test(name, inputs):
    native.python_test(
        name = name,
        srcs = ["tests/f9_browser_test.py"],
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
        deps = [":f9_html"],
    )
