"""Independent per-pixel cost and late-Exposure fit study."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"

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
            deps = [":" + name, ":alt_interleave", ":alt_select", ":warp_cost"],
        )
    if binary:
        native.python_binary(name = name + "_runner", main_module = _PACKAGE + "." + name, deps = [":" + name])

def warp_libraries():
    _module("warp_cost", ["model"], test = True)
    _module("warp_pipeline", ["alt_order_knots", "alt_tone_checks", "alt_toning", "alt_appearance"], test = True)
    _module("warp_kernels", ["alt_warp_checks"])
    _module("warp_model", ["warp_pipeline", "warp_kernels", "alt_interleave", "alt_output"], test = True)
    _module("warp_screen", ["warp_model", "alt_order_run"], binary = True)
    _module("warp_fit", ["warp_model", "alt_order_run"], binary = True)
    _module("warp_report", ["warp_cost", "warp_model", "alt_order_summary"], test = True)
    _module("warp_checks", ["warp_model"], test = True)
    _module("warp_arithmetic", ["warp_cost", "warp_model", "alt_order_run"], binary = True)
    _module("warp_select", ["warp_model", "alt_order_run"], binary = True)
    _module("warp_replay", ["alt_order_report", "warp_checks", "warp_select"], test = True, binary = True)
    _module("warp_collect", ["alt_order_run", "warp_report"], binary = True)
    _module("warp_html", [], binary = True)
    _browser("warp_html_tests", {})
    _costs()

def _browser(name, inputs):
    native.python_test(
        name = name,
        srcs = ["tests/warp_html_test.py"],
        base_module = "",
        env = {
            "BROWSER": "$(location //tools/web-build:chromium)",
            "BROWSER_LIBS": "$(location :browser_libs[libraries])",
            "BROWSER_FONTS": "$(location //products/perceptual-grade-book/print:pdf_fonts)",
            "NODE": "$(location //tools/web-build:node[binary])",
            "NPM": "$(location //tools/web-build:npm)",
        } | inputs,
        deps = [":warp_html"],
    )

def _costs():
    results = []
    for i, family in enumerate(["split", "together", "f9", "hybrid-split", "hybrid-together", "exact-split", "exact-together"]):
        name = "warp-arithmetic-" + family
        generate(
            name = name,
            args = ["--family", family, "--shard", str(i)],
            outputs = {"result": "result.json"},
            tool = ":warp_arithmetic_runner",
        )
        results.extend(["--result", "$(location :" + name + "[result])"])
    generate(
        name = "warp-arithmetic",
        args = results,
        outputs = {"result": "result.json"},
        tool = ":warp_arithmetic_runner",
    )

def warp_study(targets, chart, validation_chart):
    families = ["split", "together", "f9", "hybrid-split", "hybrid-together"]
    screens = {}
    for family in families:
        for grade, mode in targets:
            name = "warp-screen-" + family + "-" + grade
            generate(
                name = name,
                args = _inputs(chart, grade, mode) + ["--family", family, "--shard", str(len(screens))],
                outputs = {"result": "result.json"},
                tool = ":warp_screen_runner",
            )
            screens[name + ".json"] = ":" + name + "[result]"
    source_tree(name = "warp-screens", srcs = screens)
    generate(
        name = "warp-screen",
        args = ["--screens", "$(location :warp-screens)", "--costs", "$(location :warp-arithmetic[result])"],
        outputs = {"selection": "selection.json", "report": "report.json", "summary": "summary.md"},
        tool = ":warp_select_runner",
    )
    screen = "$(location :warp-screen[selection])"
    placed = "$(location :warp-placed[selection])"
    if read_root_config("lut_fit", "warp_frozen_selection", "false") == "true":
        # Resume the long refinement in another isolation directory. Only
        # the selected designs and placements cross the checkpoint boundary.
        native.export_file(
            name = "warp-frozen-selection",
            src = "results/control-study/warp-placed/selection.json",
            mode = "reference",
        )
        placed = "$(location :warp-frozen-selection)"
    _fits(chart, targets, 67, False, screen)
    _fits(chart, targets, 27, True, placed)
    _reports(chart, targets, 67, None, screen)
    _reports(chart, targets, 27, validation_chart, placed)
    _browser("warp_study_browser_tests", {"WARP_REPORT": "$(location :warp-study-browser[html])"})

def _inputs(chart, grade, mode):
    return [
        "--chart", "$(location " + chart + ")",
        "--grade", "$(location :control-grade-shadow-" + grade + ")",
        "--mode", mode,
        "--profile", "$(location :alternatives-profile-" + grade + "[profile])" if mode == "aces" else "$(location :shadow_profile)",
    ]

def _fits(chart, targets, count, refined, selection):
    # Put the longest solves first, then assign to the lightest queue. Each
    # queue shares a CPU partition with all the starts of its current action.
    prefix = "warp-refine" if refined else "warp-fit"
    lanes = {}
    for batch in range(count):
        trials = {}
        for grade, mode in targets:
            name = prefix + "-" + str(batch) + "-" + grade
            cost, slot = min([(lanes.get(i, (0, None))[0], i) for i in range(32)])
            args = _inputs(chart, grade, mode) + ["--batch", str(batch), "--shard", str(slot)]
            if batch >= 7:
                args.extend(["--selection", selection])
            if refined:
                args.append("--refine")
            if slot in lanes:
                args.extend(["--previous", "$(location :" + lanes[slot][1] + "[done])"])
            generate(
                name = name,
                args = args,
                outputs = {"result": "result.json", "done": "done"},
                tool = ":warp_fit_runner",
            )
            trials[grade + ".json"] = ":" + name + "[result]"
            lanes[slot] = (cost + (2 if mode == "aces" else 1), name)
        source_tree(name = prefix + "-" + str(batch), srcs = trials)

def _reports(chart, targets, count, validation, selection):
    name = "warp-study" if validation else "warp-placed"
    trials = "warp-refine" if validation else "warp-fit"
    shared = ["--selection", selection]
    inputs = ["--chart", "$(location " + chart + ")"]
    for grade, mode in targets:
        args = _inputs(chart, grade, mode)
        inputs.extend(["--input", args[3], mode, args[7]])
    if validation:
        inputs.extend([
            "--validation", "$(location " + validation + ")",
            "--validation-grades", "$(location :alternatives-validation-grades)",
            "--validation-profile", "$(location :weights-validation-chart[profile])",
        ])
    results = []
    for batch in range(count):
        item = name + "-" + str(batch)
        generate(
            name = item,
            args = inputs + (shared if validation or batch >= 7 else []) + [
                "--batch", str(batch),
                "--trials", "$(location :" + trials + "-" + str(batch) + ")",
            ],
            outputs = {"result": "result.json"},
            tool = ":warp_replay_runner",
        )
        results.extend(["--result", "$(location :" + item + "[result])"])
    generate(
        name = name,
        args = results + shared + ["--costs", "$(location :warp-arithmetic[result])"],
        outputs = {"report": "report.json", "summary": "summary.md", "selection": "selection.json"},
        tool = ":warp_collect_runner",
    )
    generate(
        name = name + "-browser",
        args = ["--report", "$(location :" + name + "[report])"],
        outputs = {"html": "index.html"},
        tool = ":warp_html_runner",
    )
