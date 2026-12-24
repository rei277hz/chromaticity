"""Opt-in comparisons around F9-044 with one Toning pass."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load("//build_defs:web.bzl", "static_site")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"

_BROWSER = {
    "BROWSER": "$(location //tools/web-build:chromium)",
    "BROWSER_LIBS": "$(location :browser_libs[libraries])",
    "BROWSER_FONTS": "$(location //products/perceptual-grade-book/print:pdf_fonts)",
    "NODE": "$(location //tools/web-build:node[binary])",
    "NPM": "$(location //tools/web-build:npm)",
}

def _module(name, deps, test = False, binary = False):
    native.python_library(
        name = name,
        srcs = {name + ".py": "src/" + name + ".py"},
        base_module = _PACKAGE,
        deps = [":" + d for d in deps],
    )
    if test:
        native.python_test(
            name = name + "_tests",
            srcs = ["tests/" + name + "_test.py"],
            base_module = "",
            env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
            deps = [":" + name, ":alt_order_pool", ":warp_cost"],
        )
    if binary:
        native.python_binary(name = name + "_runner", main_module = _PACKAGE + "." + name, deps = [":" + name])

def balance_libraries():
    _module("balance_pipeline", ["warp_pipeline", "warp_kernels", "alt_warp_angle"])
    _module("balance_model", ["balance_pipeline", "warp_model"], test = True)

    _module("balance_fit", ["balance_model", "warp_fit"], binary = True)
    _module("balance_integrated", ["balance_model", "warp_fit"], test = True, binary = True)
    _module("balance_batch", ["balance_integrated", "balance_model", "warp_fit"], binary = True)
    _module("balance_checks", ["balance_model", "warp_checks"], test = True)
    _module("balance_table", ["warp_cost", "warp_pipeline", "alt_model"], test = True)
    _module("balance_collect", ["balance_report", "balance_integrated"], test = True, binary = True)
    _module("balance_replay", ["balance_checks", "balance_fit", "warp_replay", "warp_cost"], binary = True)
    _module("balance_lookup", ["balance_replay", "balance_integrated", "balance_table"], test = True, binary = True)
    _module("balance_arithmetic", ["balance_lookup"], binary = True)
    _module("balance_combine", ["balance_collect", "balance_lookup", "balance_replay", "warp_fit"], test = True, binary = True)
    _module("balance_report", ["warp_report"], test = True)
    _module("balance_curves", ["balance_collect", "balance_table"], test = True, binary = True)
    _module("balance_snapshot", [])
    _module("balance_html", ["balance_snapshot"], binary = True)
    _browser("balance_html_tests", {})
    results = []
    for i in range(6):
        name = "balance-arithmetic-" + str(i)
        generate(
            name = name,
            args = ["--shard", str(i)],
            outputs = {"result": "result.json"},
            tool = ":balance_arithmetic_runner",
        )
        results.extend(["--result", "$(location :" + name + "[result])"])
    generate(
        name = "balance-arithmetic",
        args = results,
        outputs = {"result": "result.json"},
        tool = ":balance_arithmetic_runner",
    )

def balance_study(targets, chart, validation_chart):
    finals = []
    refine_lanes = {}
    reduction_lanes = {}
    for family, prefix in [("exact", "balance"), ("integrated", "balance-integrated")]:
        orders, singles, finalists = prefix + "-orders", prefix + "-singles", prefix + "-finalists"
        _fits(prefix + "-order", chart, targets, 24)
        source_tree(
            name = prefix + ("-order-trials" if family == "exact" else "-trials"),
            srcs = {str(i): ":" + prefix + "-order-" + str(i) for i in range(24)},
        )
        scores = _replay(prefix + "-order", 24, targets, chart)
        if family == "integrated":
            scores.extend(["--result", "$(location :balance-order-score-0[result])"])
        _collect(orders, "orders", scores, family)
        parents = "$(location :" + orders + "[selection])"
        _reductions(prefix + "-single", chart, targets, parents, reduction_lanes)
        cuts = _replay(prefix + "-single", 88, targets, chart, parents)
        _collect(singles, "singles", cuts, family, orders)
        combinations = []
        for i in range(4):
            name = prefix + "-combine-" + str(i)
            generate(
                name = name,
                args = _chart_args(targets, chart) + [
                    "--batch", str(i),
                    "--selection", parents,
                    "--prior", "$(location :" + singles + "[report])",
                ],
                outputs = {"result": "result.json"},
                tool = ":balance_combine_runner",
            )
            combinations.extend(["--result", "$(location :" + name + "[result])"])
        _collect(finalists, "finalists", combinations, family, singles)
        selected = "$(location :" + finalists + "[selection])"
        _fits(prefix + "-refine", chart, targets, 12, selected, refined = True, lanes = refine_lanes)
        finals.extend(_replay(prefix + "-refine", 12, targets, chart, selected, validation_chart))
    _collect("balance-study", "study", finals)
    generate(
        name = "balance-study-curves",
        args = ["--report", "$(location :balance-study[report])"],
        outputs = {"curves": "curves.json"},
        tool = ":balance_curves_runner",
    )
    generate(
        name = "balance-study-browser",
        args = [
            "--report", "$(location :balance-study[report])",
            "--curves", "$(location :balance-study-curves[curves])",
            "--node", _BROWSER["NODE"],
            "--npm", _BROWSER["NPM"],
            "--browser", _BROWSER["BROWSER"],
            "--libs", _BROWSER["BROWSER_LIBS"],
            "--fonts", _BROWSER["BROWSER_FONTS"],
        ],
        outputs = {"html": "index.html"},
        tool = ":balance_html_runner",
    )
    _browser("balance_study_browser_tests", {"BALANCE_REPORT": "$(location :balance-study-browser[html])"})
    _publication()

def _publication():
    # Only the rendered explorer crosses the publication boundary. Keep the
    # full report, optimizer logs and private input charts out of the archive.
    archive = "lut-fit.zip"
    generate(
        name = "study_bundle",
        args = [
            "page",
            "--index", "$(location :a02-combined-browser[html])",
            "--archive-name", archive,
        ],
        outputs = {},
        tool = "//tools/web-build:builder",
    )
    static_site(
        name = "site",
        archive_name = archive,
        bundle = ":study_bundle",
        visibility = ["PUBLIC"],
    )
    native.python_library(
        name = "publish_code",
        base_module = "lut_fit_publish",
        srcs = {"publish.py": "tools/publish.py"},
        resources = {
            archive: ":site",
            "manifest.json": ":site[manifest]",
        },
        deps = ["//tools/web-build:site_publish"],
    )
    native.python_binary(
        name = "publish",
        main_module = "lut_fit_publish.publish",
        visibility = ["PUBLIC"],
        deps = [":publish_code"],
    )
    native.python_test(
        name = "publish_test",
        srcs = ["tests/test_publish.py"],
        base_module = "",
        env = {"STUDY_HTML": "$(location :a02-combined-browser[html])"},
        deps = [":publish_code"],
    )

def _collect(name, phase, results, family = None, prior = None):
    args = ["--phase", phase] + results
    if family:
        args.extend(["--family", family])
    if prior:
        args.extend(["--prior", "$(location :" + prior + "[report])"])
    generate(
        name = name,
        args = args,
        outputs = {"report": "report.json", "summary": "summary.md", "selection": "selection.json"},
        tool = ":balance_collect_runner",
    )

def _inputs(chart, grade, mode):
    return [
        "--chart", "$(location " + chart + ")",
        "--grade", "$(location :control-grade-shadow-" + grade + ")",
        "--mode", mode,
        "--profile", "$(location :alternatives-profile-" + grade + "[profile])" if mode == "aces" else "$(location :shadow_profile)",
    ]

def _reductions(prefix, chart, targets, selection, lanes):
    # Within each grading mode, reuse JIT executables across two or three
    # grades. Shorter open fits fill the remaining gaps in each CPU queue.
    display = [t for t in targets if t[1] == "aces"]
    groups = [display[:3], display[3:5], display[5:], [t for t in targets if t[1] == "xyz"]]
    for batch in range(88):
        trials = {}
        for index, group in enumerate(groups):
            name = prefix + "-" + str(batch) + "-" + str(index)
            cost, slot = min([(lanes.get(i, (0, None))[0], i) for i in range(32)])
            args = _chart_args(group, chart) + ["--selection", selection, "--batch", str(batch), "--shard", str(slot)]
            if slot in lanes:
                args.extend(["--previous", "$(location :" + lanes[slot][1] + "[done])"])
            generate(
                name = name,
                args = args,
                outputs = {grade: grade + ".json" for grade, _ in group} | {"done": "done"},
                tool = ":balance_batch_runner",
            )
            for grade, _ in group:
                trials[grade + ".json"] = ":" + name + "[" + grade + "]"
            lanes[slot] = (cost + (2 if group[0][1] == "aces" else 1) * len(group), name)
        source_tree(name = prefix + "-" + str(batch), srcs = trials)

def _fits(prefix, chart, targets, count, selection = None, refined = False, lanes = None):
    # Balance longer display fits and shorter open fits across disjoint CPU sets.
    if lanes == None:
        lanes = {}
    for batch in range(count):
        trials = {}
        for grade, mode in targets:
            name = prefix + "-" + str(batch) + "-" + grade
            cost, slot = min([(lanes.get(i, (0, None))[0], i) for i in range(32)])
            args = _inputs(chart, grade, mode) + ["--batch", str(batch), "--shard", str(slot)]
            if selection:
                args.extend(["--selection", selection])
            if refined:
                args.append("--refine")
            if slot in lanes:
                args.extend(["--previous", "$(location :" + lanes[slot][1] + "[done])"])
            generate(
                name = name,
                args = args,
                outputs = {"result": "result.json", "done": "done"},
                tool = ":balance_integrated_runner" if "integrated" in prefix else ":balance_fit_runner",
            )
            trials[grade + ".json"] = ":" + name + "[result]"
            lanes[slot] = (cost + (2 if mode == "aces" else 1), name)
        source_tree(name = prefix + "-" + str(batch), srcs = trials)

def _browser(name, inputs):
    native.python_test(
        name = name,
        srcs = ["tests/balance_html_test.py"],
        base_module = "",
        env = _BROWSER | inputs,
        deps = [":balance_html"],
    )

def _chart_args(targets, chart, validation = None):
    args = ["--chart", "$(location " + chart + ")"]
    for grade, mode in targets:
        inputs = _inputs(chart, grade, mode)
        args.extend(["--input", inputs[3], mode, inputs[7]])
    if validation:
        args.extend([
            "--validation", "$(location " + validation + ")",
            "--validation-grades", "$(location :alternatives-validation-grades)",
            "--validation-profile", "$(location :weights-validation-chart[profile])",
        ])
    return args

def _replay(prefix, count, targets, chart, selection = None, validation = None):
    inputs = _chart_args(targets, chart, validation)
    results = []
    integrated = "integrated" in prefix
    for batch in range(count + (1 if validation and not integrated else 0)):
        historical = batch == count
        name = prefix + "-score-" + str(batch)
        trials = "warp-refine-0" if historical else prefix + "-" + str(batch)
        args = inputs + ["--trials", "$(location :" + trials + ")", "--batch", str(batch)]
        if historical:
            args.append("--historical")
        elif selection:
            args.extend(["--selection", selection])
        generate(
            name = name,
            args = args,
            outputs = {"result": "result.json"},
            tool = ":balance_lookup_runner" if integrated else ":balance_replay_runner",
        )
        results.extend(["--result", "$(location :" + name + "[result])"])
    return results
