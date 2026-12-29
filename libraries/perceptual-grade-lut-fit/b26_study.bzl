"""B26 controlled refits and joint Precision study."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":b26_domain.bzl", "b26_domain")
load(":b26_fixed.bzl", "b26_fixed")
load(":b26_groups.bzl", "b26_groups")
load(":b26_support.bzl", "b26_support")
load(":b26_transfer.bzl", "b26_transfer")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"
_DCTL_TESTS = ["//libraries/perceptual-grade-lut-fit/dctl/tests:"]
_HOST = "$(exe //libraries/perceptual-grade-lut-fit/b19_opendrt:host)"
_GRADES = ["ev0-rgc-5219", "ev0-rgc-8547"]
_DESIGNS = [
    "original", "absolute", "relative", "knee", "relative-knee", "root",
    "adaptive", "geometric", "adaptive-taper", "adaptive-knee",
    "exposure", "linear", "precision", "linear-exposure", "precision-exposure",
    "precision-knee", "linear-knee", "precision-root", "linear-root", "precision-adaptive",
]

def _module(name, deps, tests = False, runner = True, visibility = []):
    native.python_library(
        name = name,
        srcs = {name + ".py": "src/" + name + ".py"},
        base_module = _PACKAGE,
        deps = [":" + dep for dep in deps],
        visibility = visibility,
    )
    if runner:
        native.python_binary(name = name + "_runner", main_module = _PACKAGE + "." + name, deps = [":" + name])
    if tests:
        native.python_test(
            name = name + "_tests",
            srcs = ["tests/" + name + "_test.py"],
            base_module = "",
            env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
            deps = [":" + name],
        )

def _result(name):
    return "$(location :" + name + "[result])"

def _generate(name, tool, args, outputs = {}):
    generate(
        name = name,
        tool = ":" + tool + "_runner",
        args = args,
        outputs = {"result": "result.json"} | outputs,
    )

def _pair(grade, validation):
    return [
        "--grade", "$(location :control-grade-shadow-" + grade + ")",
        "--reference", _result("b22-fit-" + grade),
        "--validation-chart", "$(location " + validation + ")",
        "--validation-grade", "$(location :b22-validation-" + grade + ")",
    ]

def _plot_test(prefix, name, extra):
    native.python_test(
        name = name,
        srcs = ["tests/" + prefix + "_plot_test.py"],
        base_module = "",
        env = {
            "BROWSER": "$(location //tools/web-build:chromium)",
            "BROWSER_LIBS": "$(location :browser_libs[libraries])",
            "BROWSER_FONTS": "$(location //products/perceptual-grade-book/print:pdf_fonts)",
            "NODE": "$(location //tools/web-build:node[binary])",
            "NPM": "$(location //tools/web-build:npm)",
        } | extra,
        deps = [":" + prefix + "_plot"],
    )

def _plot_tests(prefix, target):
    _plot_test(prefix, prefix + "_plot_tests", {})
    _plot_test(prefix, prefix + "_page_tests", {"REAL_HTML": "$(location :" + target + "[plot])"})

def b26_models():
    # Public evaluators and both previews work without the private study charts.
    _module("b26_model", ["b25_dynamic", "b25_saturation_model"], tests = True, runner = False, visibility = _DCTL_TESTS)
    _module("b26_spec", ["a02_spec", "b16_spec"], runner = False, visibility = ["//libraries/perceptual-grade-lut-fit/dctl:b15_spec"])
    _module("b26_frozen", ["b26_spec", "b25_dynamic", "b26_model"], runner = False, visibility = _DCTL_TESTS)
    _module("b26_opendrt", ["b26_model"], runner = False)
    _module("b26_white_model", ["b26_opendrt", "b26_model"], runner = False, visibility = _DCTL_TESTS)

def b26_study(common, validation, targets):
    b26_support(common, validation)
    b26_domain(common, validation)
    b26_fixed(common, validation)
    b26_groups(common, validation)
    b26_transfer(common, validation)
    _module("b26_bridge", ["b25_effective", "b25_follow_model"], tests = True)
    cells = {}
    for cell in range(20):
        for grade in _GRADES:
            tag = str(cell) + "-" + grade
            name = "b26-bridge-" + tag
            _generate(name, "b26_bridge", common + _pair(grade, validation) + [
                "--selection", _result("b25-continuous"), "--cell", str(cell),
            ])
            cells[tag + ".json"] = ":" + name + "[result]"
    source_tree(name = "b26-bridge", srcs = cells)
    _module("b26_attribution", [], tests = True)
    _generate("b26-attribution", "b26_attribution", [
        "--bridge", "$(location :b26-bridge)",
        "--support", _result("b26-support"),
        "--support-summary", "$(location :b26-support[summary])",
        "--groups", _result("b26-groups"),
        "--groups-summary", "$(location :b26-groups[summary])",
        "--study", _result("b25-lgg-study"),
    ] + [
        v
        for section in ["domain", "transfer", "fixed"]
        for v in ["--analysis", section, _result("b26-" + section), "$(location :b26-" + section + "[summary])"]
    ], {"summary": "summary.md"})
    _module("b26_plot", [], runner = False)
    _plot_tests("b26", "b26-study")

    _module("b26_curves", ["b26_model", "b25_effective"], tests = True, runner = False)
    _module("b26_audit", ["b26_model", "b25_audit", "b25_saturation_diagnostics"], tests = True, runner = False)
    _module("b26_place", ["b25_follow_place", "b25_place", "b25_saturation_fit", "b26_model", "b26_view"], tests = True)
    _module("b26_fit", ["b26_model", "b25_fit"])
    _module("b26_display", ["b26_fit", "b25_replay", "b25_a02", "b25_audit"], tests = True)
    _module("b26_confirm", ["b26_support", "b26_fit"], tests = True)
    _module("b26_replay", ["b26_fit", "b26_curves", "b26_audit", "b25_replay"])
    _generate("b26-references", "b26_replay", ["--study", _result("b25-lgg-study")])
    scores = []
    for i, variant in enumerate(_DESIGNS):
        _place(variant, common)
        name = "b26-" + variant
        args = common + ["--layout", _result(name + "-layout"), "--validation-chart", "$(location " + validation + ")", "--lane", str(i)]
        for j, grade in enumerate(_GRADES):
            _fit(name + "-fit-" + grade, name + "-layout", grade, "xyz", common, 2 * i + j)
            args.extend(["--input", "$(location :control-grade-shadow-" + grade + ")", "$(location :b22-validation-" + grade + ")", _result(name + "-fit-" + grade)])
        _generate(name + "-replay", "b26_replay", args)
        scores.extend(["--score", _result(name + "-replay")])
    summary = {"summary": "summary.md"}
    _module("b26_search", ["b26_attribution"], tests = True)
    _generate("b26-search", "b26_search", ["--references", _result("b26-references")] + scores, summary)
    final = common + ["--selection", _result("b26-search"), "--validation-chart", "$(location " + validation + ")"]
    _generate("b26-confirm", "b26_confirm", final + ["--study", _result("b25-lgg-study")] + [
        v
        for g in _GRADES
        for v in ["--input", "$(location :control-grade-shadow-" + g + ")", "$(location :b22-validation-" + g + ")"]
    ], summary)
    display = []
    for i, (grade, mode) in enumerate(targets):
        if mode == "aces":
            name = "b26-display-" + grade
            _fit(name, "b26-search", grade, mode, common, i)
            display.extend(["--input", "$(location :control-grade-shadow-" + grade + ")", "$(location :b22-validation-" + grade + ")", _result(name)])
    _generate("b26-display", "b26_display", final + [
        "--a02-replay", _result("b25-a02-replay"), "--a02-validation", _result("b25-a02-validation"),
    ] + display, summary)
    _module("b26_study", ["b26_plot"])
    _generate("b26-study", "b26_study", [
        v
        for section in ["search", "confirm", "display", "attribution"]
        for v in ["--section", section, _result("b26-" + section), "$(location :b26-" + section + "[summary])"]
    ], summary | {"plot": "comparison.html"})
    _nine(common, validation, targets)
    _opendrt(common, validation, targets)
    _rounding(common, validation, targets)

def _rounding(common, validation, targets):
    native.python_test(
        name = "b26_spec_tests",
        srcs = ["tests/b26_spec_test.py"],
        base_module = "",
        env = {
            "SELECTED": "$(location :b26-round-study[selected])",
            "GENERATED": "$(location :b26-round-freeze[spec])",
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
            "OPENBLAS_NUM_THREADS": "1",
        },
        deps = [":b26_frozen", ":b26_place"],
    )
    _place("precision", common, targets, opendrt = True, rounding = True)
    _module("b26_round_fit", ["b26_place", "b26_view"], tests = True)
    _module("b26_round", ["b25_grid", "b25_round", "b26_place", "b26_view"], tests = True)
    _module("b26_round_report", ["b25_report", "b26_round_fit", "b26_place", "b26_round", "b26_display"], tests = True)
    _module("b26_round_replay", ["b26_round_fit", "b25_replay", "b26_host", "b26_display", "b26_place"], tests = True)
    _module("b26_sensitivity", ["b25_sensitivity", "b25_replay", "b26_round", "b26_round_fit", "b26_view"], tests = True)
    inputs = common + [
        v
        for grade, mode in targets
        for v in ["--input", "$(location :control-grade-shadow-" + grade + ")", mode, _round_pilot(grade, mode)]
    ]
    training = inputs + ["--continuous", _result("b26-round-layout")]
    replay = common + ["--host", _HOST] + [
        v
        for grade, mode in targets
        for v in ["--input", "$(location :control-grade-shadow-" + grade + ")", mode]
    ]
    independent = ["--chart", "$(location " + validation + ")", "--profile", "$(location :current_profile)", "--host", _HOST] + [
        v
        for grade, mode in targets
        for v in ["--input", "$(location :b22-validation-" + grade + ")", mode]
    ]
    _anchors(common, targets, replay, independent)
    for model in ("a02", "continuous"):
        selection = "b26-round-layout" if model == "continuous" else None
        _round_fits("b26-round-" + model, common, targets, replay, independent, model, selection)
    for tag, prefix in (("B26", "b26-round"), ("B26R", "b26-round-refined")):
        refine = ["--refine", _result("b26-round-decision")] if tag == "B26R" else []
        studies = []
        for index in range(2):
            name = prefix + "-grid-" + str(index)
            _generate(name, "b26_round", training + ["--index", str(index)] + refine)
            studies.extend(["--study", _result(name)])
        shortlist = prefix + "-shortlist"
        _generate(shortlist, "b26_round", training + studies)
        rows = ["b26-round-a02", "b26-round-continuous"]
        for i in range(6):
            name = prefix + "-" + str(i)
            _round_fits(name, common, targets, replay, independent, "rounded", shortlist, i)
            rows.append(name)
        _generate(prefix + "-decision", "b26_round_report", [
            "--shortlist", _result(shortlist), "--placement", _result("b26-round-layout"), "--prefix", tag,
        ] + [v for row in rows for v in ["--row", _result(row + "-replay")]])
        _generate(prefix + "-sensitivity", "b26_sensitivity", inputs + [
            "--decision", _result(prefix + "-decision"),
        ], {"summary": "summary.md"})
        _generate(prefix + "-study", "b26_round_report", [
            "--decision", _result(prefix + "-decision"),
        ] + [v for row in rows for v in ["--row", _result(row + "-validation")]], {
            "summary": "summary.md",
            "selected": "selected.json",
        })
        generate(
            name = prefix + "-freeze",
            tool = ":b25_freeze_runner",
            args = ["--precision", "--selected", "$(location :" + prefix + "-study[selected])"],
            outputs = {"spec": "b26_spec.py"},
        )

def _anchors(common, targets, replay, independent):
    _module("b26_anchor_model", ["b26_model", "b26_view", "b26_opendrt"], tests = True, runner = False)
    _module("b26_anchors", ["b26_anchor_model", "b26_frozen", "b26_round_fit"], tests = True)
    _module("b26_anchor_replay", ["b26_anchors", "b26_round_replay", "b26_white"], tests = True)
    _module("b26_anchor_report", ["b26_anchors", "b26_round_report"], tests = True)
    _module("b26_anchor_plot", ["a02_spec"])
    layouts = "b26-anchor-layouts"
    _generate(layouts, "b26_anchors", ["--reference", _result("b26-round-decision")])
    xyz = [t for t in targets if t[1] == "xyz"]
    display = [t for t in targets if t[1] == "aces"]
    fixed = [0, 1, 2, 15, 16, 17, 21, 22, 23]
    comparison = ["--layouts", _result(layouts), "--reference", _result("b26-round-decision")]
    validation = []
    for long, count in [(False, 24), (True, 15)]:
        prefix = "b26-anchor-" + ("full" if long else "short")
        chunks = [[t] for t in targets] if long else [xyz, display[:3], display[3:]]
        files = {}
        rows = []
        for i in range(count):
            name = prefix + "-" + str(i)
            index = fixed[i] if long and i < len(fixed) else i
            bank = "b26-anchor-screen" if long and i >= len(fixed) else layouts
            options = ["--layouts", _result(bank), "--index", str(index)] + (["--long"] if long else [])
            fit_args = []
            # The original B26-003 result already has the full budget.
            for lane, chunk in enumerate([] if long and index == 1 else chunks):
                job = name + "-fit-" + str(lane)
                _generate(job, "b26_anchors", common + options + [
                    "--lane", str(i * len(chunks) + lane), "--lanes", str(count * len(chunks)),
                ] + [
                    v
                    for g, mode in chunk
                    for v in ["--input", "$(location :control-grade-shadow-" + g + ")", mode, _round_pilot(g, mode)]
                ])
                files[job + ".json"] = ":" + job + "[result]"
                fit_args.extend(["--fit", _result(job)])
            _generate(name + "-replay", "b26_anchor_replay", replay + options + fit_args + [
                "--reference", _result("b26-round-decision"),
            ])
            rows.extend(["--row", _result(name + "-replay")])
            if long:
                _generate(name + "-validation", "b26_anchor_replay", independent + [
                    "--replay", _result(name + "-replay"), "--index", str(i),
                ])
                validation.extend(["--row", _result(name + "-validation")])
        source_tree(name = prefix + "-fits", srcs = files)
        if long:
            _generate("b26-anchor-decision", "b26_anchor_report", comparison + [
                "--confirm", _result("b26-anchor-screen"),
            ] + rows)
        else:
            _generate("b26-anchor-screen", "b26_anchor_report", comparison + ["--screen"] + rows,
                      {"summary": "summary.md"})
    _generate("b26-anchor-study", "b26_anchor_report", [
        "--layouts", _result(layouts), "--reference", _result("b26-round-study"),
        "--decision", _result("b26-anchor-decision"),
    ] + validation, {"summary": "summary.md"})
    generate(
        name = "b26-anchor-plot",
        tool = ":b26_anchor_plot_runner",
        args = ["--study", _result("b26-anchor-study"), "--screen", _result("b26-anchor-screen")],
        outputs = {"plot": "comparison.html"},
    )
    _plot_tests("b26_anchor", "b26-anchor-plot")
    _white(common, targets, replay, independent, layouts)

def _white(common, targets, replay, independent, layouts):
    _module("b26_white", ["b26_anchors", "b26_white_model"], tests = True)
    _module("b26_white_report", ["b26_white", "b26_anchor_report"], tests = True)
    files = {}
    rows = []
    validation = []
    for i in range(24, 30):
        name = "b26-white-" + str(i)
        options = ["--layouts", _result(layouts), "--index", str(i)]
        fit_args = []
        for lane, (grade, mode) in enumerate(targets):
            job = name + "-fit-" + str(lane)
            _generate(job, "b26_white", common + options + [
                "--grade", "$(location :control-grade-shadow-" + grade + ")", "--mode", mode,
                "--reference", _round_pilot(grade, mode), "--lane", str((i - 24) * len(targets) + lane),
            ])
            files[job + ".json"] = ":" + job + "[result]"
            fit_args.extend(["--fit", _result(job)])
        _generate(name + "-replay", "b26_anchor_replay", replay + options + fit_args + [
            "--reference", _result("b26-round-decision"), "--long",
        ])
        rows.extend(["--row", _result(name + "-replay")])
        _generate(name + "-validation", "b26_anchor_replay", independent + [
            "--replay", _result(name + "-replay"), "--index", str(i),
        ])
        validation.extend(["--row", _result(name + "-validation")])
    source_tree(name = "b26-white-fits", srcs = files)
    _generate("b26-white-decision", "b26_white_report", [
        "--layouts", _result(layouts), "--reference", _result("b26-round-decision"),
        "--anchors", _result("b26-anchor-decision"),
    ] + rows)
    _generate("b26-white-study", "b26_white_report", [
        "--layouts", _result(layouts), "--reference", _result("b26-round-study"),
        "--anchors", _result("b26-anchor-study"), "--decision", _result("b26-white-decision"),
    ] + validation, {"summary": "summary.md"})
    generate(
        name = "b26-white-plot",
        tool = ":b26_anchor_plot_runner",
        args = ["--study", _result("b26-white-study"), "--screen", _result("b26-anchor-screen")],
        outputs = {"plot": "comparison.html"},
    )
    _plot_test("b26_anchor", "b26_white_page_tests", {"REAL_HTML": "$(location :b26-white-plot[plot])"})

def _round_pilot(grade, mode):
    return _result(("b26-opendrt-pilot-" if mode == "aces" else "b22-fit-") + grade)

def _round_fits(prefix, common, targets, replay, independent, model, selection = None, index = 0):
    layout = ["--selection", _result(selection)] if selection else []
    files = {}
    for i, (grade, mode) in enumerate(targets):
        name = prefix + "-fit-" + grade
        _generate(name, "b26_round_fit", common + [
            "--grade", "$(location :control-grade-shadow-" + grade + ")",
            "--mode", mode, "--model", model, "--reference", _round_pilot(grade, mode),
            "--index", str(index), "--lane", str(index * len(targets) + i),
            "--lanes", "54" if model == "rounded" else "9",
        ] + layout)
        files[grade + ".json"] = ":" + name + "[result]"
    source_tree(name = prefix + "-fits", srcs = files)
    _generate(prefix + "-replay", "b26_round_replay", replay + layout + [
        "--fits", "$(location :" + prefix + "-fits)", "--model", model, "--index", str(index),
    ])
    _generate(prefix + "-validation", "b26_round_replay", independent + [
        "--replay", _result(prefix + "-replay"), "--index", str(index),
    ])

def _opendrt(common, validation, targets):
    _module("b26_host", ["b22_fit"], runner = False)
    _module("b26_view", ["b26_opendrt", "b26_fit", "b25_a02"], tests = True)
    _module("b26_view_replay", ["b26_view", "b26_host", "b26_display", "b26_nine"])
    _module("b26_opendrt_report", ["b26_nine"], tests = True)
    _place("precision", common, targets, opendrt = True)
    for i, (grade, mode) in enumerate(targets):
        if mode == "xyz":
            _fit("b26-opendrt-retrained-fit-" + grade, "b26-opendrt-layout", grade, mode, common, i)
            continue
        args = common + ["--grade", "$(location :control-grade-shadow-" + grade + ")", "--lane", str(i)]
        pilot = "b26-opendrt-pilot-" + grade
        _generate(pilot, "b26_view", args + ["--model", "pilot"])
        for model in ["a02", "fixed", "retrained"]:
            layout = "b26-nine-layout" if model == "fixed" else "b26-opendrt-layout"
            _generate("b26-opendrt-" + model + "-fit-" + grade, "b26_view", args + [
                "--model", model, "--reference", _result(pilot),
            ] + ([] if model == "a02" else ["--selection", _result(layout)]))
    replay = common + ["--validation-chart", "$(location " + validation + ")"]
    _generate("b26-opendrt-open", "b26_replay", replay + ["--layout", _result("b26-opendrt-layout")] + [
        arg
        for g in _GRADES
        for arg in _replay_args(g, "b26-opendrt-retrained-fit-" + g)
    ])
    for model in ["a02", "fixed", "retrained"]:
        prefix = "b26-opendrt-" + model
        opened = "b26-nine-open" if model == "fixed" else "b26-opendrt-open"
        _generate(prefix, "b26_view_replay", replay + [
            "--model", model, "--host", _HOST,
        ] + ([] if model == "a02" else [
            "--a02", _result("b26-opendrt-a02"), "--open", _result(opened),
            "--references", _result("b26-references"),
        ]) + [
            arg
            for g, mode in targets
            if mode == "aces"
            for arg in _replay_args(g, prefix + "-fit-" + g)
        ])
    _generate("b26-opendrt-study", "b26_opendrt_report", [
        "--aces", _result("b26-nine-study"),
        "--fixed", _result("b26-opendrt-fixed"),
        "--retrained", _result("b26-opendrt-retrained"),
    ], {"summary": "summary.md"})
    native.python_test(
        name = "b26_opendrt_tests",
        srcs = ["tests/b26_opendrt_test.py"],
        base_module = "",
        env = {
            "OPENDRT_HOST": _HOST,
            "CHART": common[1],
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
            "OPENBLAS_NUM_THREADS": "1",
        },
        deps = [":b26_host", ":b26_opendrt"],
    )

def _replay_args(grade, fit):
    return [
        "--input", "$(location :control-grade-shadow-" + grade + ")",
        "$(location :b22-validation-" + grade + ")", _result(fit),
    ]

def _nine(common, validation, targets):
    _place("precision", common, targets)
    inputs = {"xyz": [], "aces": []}
    for i, (grade, mode) in enumerate(targets):
        name = "b26-nine-fit-" + grade
        _fit(name, "b26-nine-layout", grade, mode, common, i)
        inputs[mode].extend(_replay_args(grade, name))
    replay = common + ["--validation-chart", "$(location " + validation + ")"]
    _generate("b26-nine-open", "b26_replay", replay + ["--layout", _result("b26-nine-layout")] + inputs["xyz"])
    _generate("b26-nine-display", "b26_display", replay + [
        "--selection", _result("b26-nine-layout"),
        "--a02-replay", _result("b25-a02-replay"), "--a02-validation", _result("b25-a02-validation"),
    ] + inputs["aces"])
    _module("b26_nine", ["b26_search"], tests = True)
    _generate("b26-nine-study", "b26_nine", [
        "--open", _result("b26-nine-open"), "--display", _result("b26-nine-display"),
        "--references", _result("b26-references"),
    ], {"summary": "summary.md"})

def _fit(name, selection, grade, mode, common, lane):
    _generate(name, "b26_fit", common + [
        "--grade", "$(location :control-grade-shadow-" + grade + ")",
        "--reference", _result("b22-fit-" + grade),
        "--mode", mode, "--selection", _result(selection), "--lane", str(lane),
    ])

def _place(variant, common, targets = None, opendrt = False, rounding = False):
    prefix = "b26-nine" if targets else "b26-" + variant
    scope = ["--all-grades"] if targets else []
    if opendrt:
        prefix = "b26-opendrt"
        scope.append("--opendrt")
    if rounding:
        prefix = "b26-round"
        scope.append("--rounding")
    training = targets or [(grade, "xyz") for grade in _GRADES]
    previous = []
    for tag in ("initial", "layout"):
        name = prefix + "-" + tag
        trials = []
        for i in range(4):
            job = name + "-" + str(i)
            _generate(job, "b26_place", common + scope + [
                "--variant", variant, "--index", str(i), "--continuous", _result("b25-continuous"),
            ] + [
                v
                for g, mode in training
                for v in ["--input", "$(location :control-grade-shadow-" + g + ")", mode,
                          _round_pilot(g, mode) if opendrt else _result("b22-fit-" + g)]
            ] + previous)
            trials.extend(["--trial", _result(job)])
        _generate(name, "b26_place", scope + trials + previous)
        previous = ["--retry", _result(name)]
