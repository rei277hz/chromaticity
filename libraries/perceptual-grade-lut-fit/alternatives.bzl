"""Remote-only opt-in control experiments. Keep searches independent of reports and private EXRs scoped to one grade."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":order_study.bzl", "order_study")
load(":warp_study.bzl", "warp_libraries", "warp_study")
load(":balance_study.bzl", "balance_libraries", "balance_study")
load(":f9_study.bzl", "f9_libraries", "f9_study")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"
_ENV = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}
_COUNTS = {"reference": 1, "output": 14, "black": 14, "tone": 22, "warp": 19, "toning": 12, "appearance": 38}
_STAGES = [s for s in _COUNTS if s != "reference"]
_EXTRA = {"tone_sources": 2, "warp_controls": 36, "output_controls": 10}
_ALL = _STAGES + _EXTRA.keys() + ["split_warp", "split_appearance"]
_DIRECT = "ev0-2383fix"

def _library(name, modules, deps):
    native.python_library(
        name = name,
        srcs = {m + ".py": "src/" + m + ".py" for m in modules},
        base_module = _PACKAGE,
        deps = deps,
    )

def _binary(name, module, deps):
    native.python_binary(name = name, main_module = _PACKAGE + "." + module, deps = deps)

def _test(name, deps):
    native.python_test(
        name = name + "_tests",
        srcs = ["tests/" + name + "_test.py"],
        base_module = "",
        env = _ENV,
        deps = deps,
    )

def _bootstrap(stage, count, targets, chart, lanes):
    prefix = "alternatives-" + stage
    runner = prefix + "-runner"
    deps = [":alt_output"] if stage == "output" else []
    _binary(runner, "alt_search", [":alt_model"] + deps)
    sources = {}
    for batch in range(count):
        for i, (grade, mode) in enumerate(targets):
            if stage == "output" and mode == "xyz":
                continue
            name = prefix + "-" + grade + "-" + str(batch)
            # Interleave slow display and faster open grades across the same
            # 16 CPU partitions as the solver. Keep each grade's EXR private.
            slot = (batch * len(targets) + i) % 16
            args = [
                "--chart", "$(location " + chart + ")",
                "--grade", "$(location :control-grade-shadow-" + grade + ")",
                "--profile", "$(location :alternatives-profile-" + grade + "[profile])" if mode == "aces" else "$(location :shadow_profile)",
                "--stage", stage,
                "--mode", mode,
                "--batch", str(batch),
                "--count", str(count),
                "--shard", str(slot),
            ]
            if slot in lanes:
                args.extend(["--previous", "$(location :" + lanes[slot] + "[done])"])
            generate(
                name = name,
                args = args,
                outputs = {"search": "search.json", "done": "done"},
                tool = ":" + runner,
            )
            lanes[slot] = name
            sources[grade + "-" + str(batch) + ".json"] = ":" + name + "[search]"
    source_tree(name = prefix + "-trials", srcs = sources)

def _search(stage, count, targets, chart, lanes, selection = None, start = 0, stop = None):
    prefix = "alternatives-" + stage
    runner = prefix + "-runner"
    selected = {
        "orders": ["split_appearance", "split_warp"],
        "shared": ["tone", "black"],
        "reductions": ["output"],
    }
    deps = [":alt_" + s for s in selected.get(stage, _ALL)] if selection else [":alt_" + stage]
    if not start:
        _binary(runner, "alt_batch", [":alt_batch"] + deps)
    groups = []
    for mode in ["aces", "xyz"]:
        if mode == "xyz" and stage in ("output_controls", "reductions"):
            continue
        grades = [g for g, m in targets if m == mode]
        parts = len(grades) if stage == "refine" else (3 if mode == "aces" else 1)
        groups.extend([(mode, grades[i::parts]) for i in range(parts)])
    sources = {}
    for batch in range(count if stop == None else stop):
        for mode, grades in groups:
            name = prefix + "-" + grades[0] + "-" + str(batch)
            for grade in grades:
                sources[grade + "-" + str(batch) + ".json"] = ":" + name + "[" + grade + "]"
            if batch < start:
                continue
            # Open grades take about half as long as display grades. Assign
            # the next group to the lightest queue, including across stages.
            cost, slot = min([(lanes[i][0], i) if i in lanes else (0, i) for i in range(32)])
            args = [
                "--chart", "$(location " + chart + ")",
                "--stage", stage,
                "--mode", mode,
                "--batch", str(batch),
                "--count", str(count),
                "--shard", str(slot),
                "--shards", "32",
            ]
            if selection:
                args.extend(["--selection", "$(location :" + selection + "[selection])"])
            if slot in lanes:
                args.extend(["--previous", "$(location :" + lanes[slot][1] + "[done])"])
            outputs = {"done": "done"}
            for grade in grades:
                args.extend([
                    "--input", "$(location :control-grade-shadow-" + grade + ")",
                    "$(location :alternatives-profile-" + grade + "[profile])" if mode == "aces" else "$(location :shadow_profile)",
                ])
                outputs[grade] = grade + ".json"
            generate(name = name, args = args, outputs = outputs, tool = ":" + runner)
            lanes[slot] = (cost + len(grades) * (2 if mode == "aces" else 1), name)
    if stop == None:
        source_tree(name = prefix + "-trials", srcs = sources)

def control_alternatives(targets, chart, validation_chart, photos):
    warp_libraries()
    balance_libraries()
    f9_libraries()
    for name, deps in {
        "alt_order_pool": [":alt_orders"],
        "alt_creative_pool": [":alt_order_pool"],
        "alt_order_summary": [":alt_orders"],
        "alt_uniform_audit": [":alt_report"],
        "alt_interleave": [":alt_order_knots", ":alt_orders", ":alt_diagnostics"],
        "alt_order_run": [":alt_interleave", ":alt_creative_pool", ":alt_dataset"],
        "alt_order_place": [":alt_interleave", ":three_anchor_selection"],
    }.items():
        _library(name, [name], deps)
        _test(name, [":" + name])
    _library("alt_order_knots", ["alt_order_knots"], [":alt_black"])
    _binary("alt_uniform_audit_runner", "alt_uniform_audit", [":alt_uniform_audit"])
    _binary("alt_order_run_runner", "alt_order_run", [":alt_order_run"])
    _library("alt_order_report", ["alt_order_report"], [":alt_order_run", ":alt_order_place", ":alt_order_summary"])
    _binary("alt_order_report_runner", "alt_order_report", [":alt_order_report"])
    _test("alt_order_report", [":alt_order_report"])
    _library("alt_final_fit", ["alt_final_fit"], [":alt_batch", ":alt_select", ":alt_order_run"])
    _binary("alt_final_fit_runner", "alt_final_fit", [":alt_final_fit"])
    _test("alt_final_fit", [":alt_final_fit"])
    _library("alt_final_summary", ["alt_final_summary"], [":alt_order_summary"])
    _test("alt_final_summary", [":alt_final_summary"])
    _library("alt_final_report", ["alt_final_report"], [":alt_final_summary", ":alt_order_report", ":alt_validate"])
    _binary("alt_final_report_runner", "alt_final_report", [":alt_final_report"])
    _test("alt_final_report", [":alt_final_report"])
    _library("alt_model", ["alt_model", "alt_search"], [":hue_anchor_model", ":curvature"])
    _library("alt_batch", ["alt_batch"], [":alt_model"])
    _test("alt_batch", [":alt_batch"])
    for name in ["alt_saturation", "alt_compression"]:
        _library(name, [name], [":alt_model"])
        _test(name, [":" + name])
    for name in ["alt_warp_angle", "alt_warp_gain"]:
        _library(name, [name], [":alt_warp_checks"])
        _test(name, [":" + name])
    for stage in _STAGES:
        name = "alt_" + stage
        extra = [":alt_saturation", ":alt_compression"] if stage == "appearance" else []
        _library(name, [name], [":alt_model"] + extra)
        check_deps = {"appearance": [":slope_replay"], "toning": [":toning_selection"]}
        _library(name + "_checks", [name + "_checks"], [":" + name] + check_deps.get(stage, []))
        _test(name, [":" + name + "_checks"])
    for module, stage in [("tone_sources", "tone"), ("warp_controls", "warp"), ("output_controls", "output"),
                          ("split_warp", "warp")]:
        name = "alt_" + module
        extra = [":alt_warp_angle", ":alt_warp_gain"] if module == "warp_controls" else []
        _library(name, [name], [":alt_" + stage + "_checks"] + extra)
        _test(name, [":" + name])
    _library("alt_split_appearance", ["alt_split_appearance"], [":alt_model", ":slope_replay"])
    _test("alt_split_appearance", [":alt_split_appearance", ":alt_appearance"])
    _library("alt_shared", ["alt_shared"], [":alt_tone", ":alt_black", ":landmark_selection"])
    _test("alt_shared", [":alt_shared"])
    _library("alt_dataset", ["alt_dataset"], [":model"])
    _binary("alt_dataset_runner", "alt_dataset", [":alt_dataset"])
    _library("alt_grades", ["alt_grades"], [":alt_dataset"])
    _binary("alt_grades_runner", "alt_grades", [":alt_grades"])
    _library("alt_chart_audit", ["alt_chart_audit"], [":slope_replay"])
    _binary("alt_chart_audit_runner", "alt_chart_audit", [":alt_chart_audit"])
    _test("alt_chart_audit", [":alt_chart_audit"])
    _library("alt_place", ["alt_place"], [":alt_shared", ":alt_dataset"])
    _library("alt_orders", ["alt_orders"], [":alt_split_appearance", ":alt_split_warp", ":toning_selection"])
    _binary("alt_orders_runner", "alt_orders", [":alt_orders"])
    _test("alt_orders", [":alt_orders"])
    _binary("alt_place_runner", "alt_place", [":alt_place"])
    _library("alt_select", ["alt_select"], [":alt_dataset", ":toning_selection"] + [":alt_" + s for s in _ALL])
    _binary("alt_select_runner", "alt_select", [":alt_select"])
    _library("alt_replay", ["alt_replay"], [":alt_select", ":alt_diagnostics", ":toning_replay"])
    _binary("alt_replay_runner", "alt_replay", [":alt_replay"])
    _library("alt_report", ["alt_report"], [":alt_html", ":alt_replay", ":alt_place", ":alt_orders"])
    _binary("alt_report_runner", "alt_report", [":alt_report"])
    _test("alt_study", [":alt_report"])
    _library("alt_validate", ["alt_validate"], [":alt_select", ":slope_replay"])
    _binary("alt_validate_runner", "alt_validate", [":alt_validate"])
    _test("alt_validate", [":alt_validate"])
    _library("alt_diagnostics", ["alt_diagnostics"], [":alt_" + s + "_checks" for s in _STAGES] +
             [":alt_" + s for s in _ALL if s not in _STAGES])
    _test("alt_diagnostics", [":alt_diagnostics"])
    _library("alt_html", ["alt_html"], [])
    _test("alt_html", [":alt_html"])
    inputs = ["--chart", "$(location " + chart + ")", "--profile", "$(location :shadow_profile)"]
    direct = "grades/shadow-256/" + _DIRECT + ".exr"
    if not targets or not native.glob([direct]):
        return
    native.export_file(name = "control-grade-shadow-" + _DIRECT, src = direct, mode = "reference")
    targets = targets + [(_DIRECT, "aces")]
    profiles = {}
    coverage = {}
    for grade, mode in targets:
        if mode == "aces":
            name = "alternatives-profile-" + grade
            generate(
                name = name,
                args = inputs + ["--grade", "$(location :control-grade-shadow-" + grade + ")"],
                outputs = {"profile": "rec709.npz", "coverage": "coverage.json"},
                tool = ":alt_dataset_runner",
            )
            profiles[grade + ".npz"] = ":" + name + "[profile]"
            coverage[grade + ".json"] = ":" + name + "[coverage]"
    source_tree(name = "alternatives-display-profiles", srcs = profiles)
    source_tree(name = "alternatives-coverage", srcs = coverage)
    source_tree(
        name = "alternatives-grades",
        srcs = {name + ".exr": ":control-grade-shadow-" + name for name, _ in targets},
    )
    common = inputs + [
        "--grades", "$(location :alternatives-grades)",
        "--display-profiles", "$(location :alternatives-display-profiles)",
    ] + [arg for name, mode in targets for arg in ["--target", name, mode]]
    lanes = {}
    initial = _COUNTS | _EXTRA
    bootstrap = {}
    for stage, count in initial.items():
        if stage in ("reference", "output"):
            _bootstrap(stage, count, targets, chart, bootstrap)
            for i, last in bootstrap.items():
                lanes[2 * i] = (0, last)
        else:
            # Append the expanded Appearance catalog after the initial curve
            # screen so it does not reassign every Warp and Output CPU slot.
            _search(stage, count, targets, chart, lanes, stop = 7 if stage == "appearance" else None)
    _search("appearance", initial["appearance"], targets, chart, lanes, start = 7)
    source_tree(
        name = "alternatives-initial",
        srcs = {stage: ":alternatives-" + stage + "-trials" for stage in initial},
    )
    placements = []
    for i in range(4):
        name = "alternatives-place-" + str(i)
        generate(
            name = name,
            args = ["fit"] + common + ["--family", str(i), "--trials", "$(location :alternatives-reference-trials)"],
            outputs = {"placement": "selection.json"},
            tool = ":alt_place_runner",
        )
        placements.extend(["--placement", "$(location :" + name + "[placement])"])
    generate(
        name = "alternatives-place",
        args = ["collect"] + placements,
        outputs = {"selection": "selection.json"},
        tool = ":alt_place_runner",
    )
    _search("shared", 4, targets, chart, lanes, selection = "alternatives-place")
    _orders(targets, chart)
    _search("orders", 48, targets, chart, lanes, selection = "alternatives-order-short")
    source_tree(
        name = "alternatives-screen",
        srcs = {"initial": ":alternatives-initial", "shared": ":alternatives-shared-trials"},
    )
    selections = {"shared": "alternatives-place", "orders": "alternatives-order-short"}
    counts = dict(initial, shared = 4, orders = 48)
    for phase, count in [("reductions", 5), ("families", 41), ("combined", 20)]:
        parent = "alternatives-select-" + phase
        previous = ["reference", "output"] if phase == "reductions" else [
            s for s in counts if s != "orders" or phase == "combined"
        ]
        generate(
            name = parent,
            args = common + ["--phase", phase] + _rounds(previous, selections),
            outputs = {"selection": "selection.json"},
            tool = ":alt_select_runner",
        )
        _search(phase, count, targets, chart, lanes, selection = parent)
        counts[phase] = count
        selections[phase] = parent
    source_tree(
        name = "alternatives-all-trials",
        srcs = {stage: ":alternatives-" + stage + "-trials" for stage in counts} |
               {stage + ".json": ":" + name + "[selection]" for stage, name in selections.items()},
    )
    _report(common, counts, selections, "alternatives-study-shadow")
    generate(
        name = "alternatives-finalists",
        args = ["refine", "$(location :alternatives-study-shadow[report])"],
        outputs = {"selection": "selection.json"},
        tool = ":alt_select_runner",
    )
    _search("refine", 9, targets, chart, {}, selection = "alternatives-finalists")
    _report(common, {"refine": 9}, {"refine": "alternatives-finalists"}, "alternatives-refined")
    validation = {name + ".exr": "grades/validation-512/" + name + ".exr" for name, _ in targets}
    present = native.glob(["grades/validation-512/*.exr"])
    if all([path in present for path in validation.values()]):
        source_tree(name = "alternatives-validation-grades", srcs = validation)
        generate(
            name = "validation-grade-audit",
            args = [
                "--chart", "$(location " + validation_chart + ")",
                "--shadow", "$(location " + chart + ")",
                "--grades", "$(location :alternatives-validation-grades)",
                "--previous", "$(location :alternatives-grades)",
            ] + [arg for name, mode in targets for arg in ["--target", name, mode]],
            outputs = {"report": "grades.json"},
            tool = ":alt_grades_runner",
        )
        if not photos:
            return
        order_study(targets, chart, validation_chart)
        warp_study(targets, chart, validation_chart)
        balance_study(targets, chart, validation_chart)
        f9_study(targets, chart, validation_chart)
        for name, report in [("alternatives-validation", "alternatives-study-shadow"),
                             ("alternatives-refined-validation", "alternatives-refined")]:
            generate(
                name = name,
                args = [
                    "--chart", "$(location " + validation_chart + ")",
                    "--grades", "$(location :alternatives-validation-grades)",
                    "--profile", "$(location :weights-validation-chart[profile])",
                    "--report", "$(location :" + report + "[report])",
                ],
                outputs = {"report": "validation.json", "summary": "validation.md"},
                tool = ":alt_validate_runner",
            )

def _orders(targets, chart):
    previous = []
    for phase in ["sweep", "short"]:
        prefix = "alternatives-order-" + phase
        collect = []
        for i, (grade, mode) in enumerate(targets):
            name = prefix + "-" + grade
            generate(
                name = name,
                args = previous + [
                    "--chart", "$(location " + chart + ")",
                    "--grade", "$(location :control-grade-shadow-" + grade + ")",
                    "--profile", "$(location :alternatives-profile-" + grade + "[profile])" if mode == "aces" else "$(location :shadow_profile)",
                    "--trials", "$(location :alternatives-reference-trials)",
                    "--mode", mode,
                    "--shard", str(i),
                ],
                outputs = {"result": "selection.json"},
                tool = ":alt_orders_runner",
            )
            collect.extend(["--result", "$(location :" + name + "[result])"])
        generate(
            name = prefix,
            args = previous + collect,
            outputs = {"selection": "selection.json"},
            tool = ":alt_orders_runner",
        )
        previous = ["--selection", "$(location :" + prefix + "[selection])"]

def _rounds(stages, selections):
    args = []
    for stage in stages:
        args.extend(["--round", stage, "$(location :alternatives-" + stage + "-trials)"])
        if stage in selections:
            args.extend(["--selection", stage, "$(location :" + selections[stage] + "[selection])"])
    return args

def _report(common, counts, selections, target):
    collect = []
    shard = 0
    for phase, count in counts.items():
        phases = []
        if phase in selections:
            path = "$(location :" + selections[phase] + "[selection])"
            phases = ["--selection", path]
            collect.extend(["--selection", phase, path])
        for offset in range(0, count, 4):
            name = "alternatives-replay-" + phase + "-" + str(offset)
            generate(
                name = name,
                args = common + phases + [
                    "--phase", phase,
                    "--trials", "$(location :alternatives-" + phase + "-trials)",
                    "--offset", str(offset),
                    "--count", "4",
                    "--shard", str(shard),
                ],
                outputs = {"metrics": "metrics.json"},
                tool = ":alt_replay_runner",
            )
            collect.extend(["--round", "$(location :" + name + ")"])
            shard += 1
    generate(
        name = target,
        args = collect,
        outputs = {"report": "report.json", "html": "index.html"},
        tool = ":alt_report_runner",
    )
