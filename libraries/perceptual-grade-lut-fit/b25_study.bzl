"""B25 training, layout selection and independent replay."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":b26_study.bzl", "b26_models", "b26_study")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"
_VISIBILITY = ["//libraries/perceptual-grade-lut-fit/dctl:", "//libraries/perceptual-grade-lut-fit/dctl/tests:"]
_ENV = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}

def _library(name, deps, visible = False):
    native.python_library(
        name = name,
        srcs = {name + ".py": "src/" + name + ".py"},
        base_module = _PACKAGE,
        deps = [":" + d for d in deps],
        visibility = _VISIBILITY if visible else [],
    )

def _runner(name, extra = [], runner = None):
    native.python_binary(
        name = (runner or name) + "_runner",
        main_module = _PACKAGE + "." + name,
        deps = [":" + name] + [":" + d for d in extra],
    )

def _test(name, deps):
    native.python_test(
        name = name + "_tests",
        srcs = ["tests/" + name + "_test.py"],
        base_module = "",
        env = _ENV,
        deps = [":" + d for d in deps],
    )

def _result(target):
    return "$(location :" + target + "[result])"

def _generate(name, runner, args, extra = {}):
    generate(
        name = name,
        tool = ":" + runner + "_runner",
        args = args,
        outputs = {"result": "result.json"} | extra,
    )

def _fits(prefix, targets, common, selection = None, count = 1):
    for i in range(count):
        files = {}
        label = prefix if count == 1 else prefix + "-" + str(i)
        for j, (grade, mode) in enumerate(targets):
            name = label + "-" + grade
            args = common + [
                "--grade", "$(location :control-grade-shadow-" + grade + ")",
                "--mode", mode, "--reference", _result("b22-fit-" + grade),
                "--lane", str(i * len(targets) + j), "--lanes", str(count * len(targets)),
            ]
            if selection:
                args += ["--selection", _result(selection), "--index", str(i)]
            _generate(name, "b25_fit", args)
            files[grade + ".json"] = ":" + name + "[result]"
        source_tree(name = label, srcs = files)

def _fit_a02(targets, common):
    files = {}
    for j, (grade, mode) in enumerate(targets):
        name = "b25-a02-fit-" + grade
        _generate(name, "b25_a02", common + [
            "--grade", "$(location :control-grade-shadow-" + grade + ")",
            "--mode", mode, "--reference", _result("b22-fit-" + grade),
            "--lane", str(j), "--lanes", str(len(targets)), "fit",
        ])
        files[grade + ".json"] = ":" + name + "[result]"
    source_tree(name = "b25-a02-fits", srcs = files)

def _follow_fits(prefix, targets, common, selection, fixed = False):
    files = {}
    for i, (grade, mode) in enumerate(targets):
        name = prefix + "-" + grade
        _generate(name, "b25_follow_fit", common + [
            "--grade", "$(location :control-grade-shadow-" + grade + ")",
            "--mode", mode, "--reference", _result("b22-fit-" + grade),
            "--lane", str(i), "--lanes", str(len(targets)), "--selection", _result(selection),
        ] + (["--fixed"] if fixed else []))
        files[grade + ".json"] = ":" + name + "[result]"
    source_tree(name = prefix, srcs = files)

def _follow_placements(prefix, training, retry = None):
    retry_args = ["--retry", _result(retry)] if retry else []
    trials = []
    for i in range(4):
        name = prefix + "-" + str(i)
        _generate(name, "b25_follow_place", training + ["--index", str(i)] + retry_args)
        trials += ["--trial", _result(name)]
    _generate(prefix, "b25_follow_place", trials + retry_args)

def _saturation_study(targets, common, validation, external):
    grades = ["ev0-rgc-5219", "ev0-rgc-8547"]
    if any([(g, "xyz") not in targets or "grades/validation-512/" + g + ".exr" not in external for g in grades]):
        return
    train_grades = [v for g in grades for v in ["--grade", "$(location :control-grade-shadow-" + g + ")"]]
    test_grades = [v for g in grades for v in ["--grade", "$(location :b22-validation-" + g + ")"]]
    independent = ["--chart", "$(location " + validation + ")", "--profile", "$(location :current_profile)"]
    report = {}
    for variant in ("a02", "original", "legacy-pivot", "rational-ja", "rational-hk", "lgg-ja"):
        tag = "b25-saturation-" + variant
        files = {}
        for g in grades:
            if variant == "a02":
                fit = "b25-a02-fit-" + g
            elif variant == "original":
                fit = "b25-reference-" + g
            else:
                fit = tag + "-fit-" + g
                _generate(fit, "b25_saturation_fit", common + [
                    "--grade", "$(location :control-grade-shadow-" + g + ")",
                    "--reference", _result("b22-fit-" + g),
                    "--selection", _result("b25-continuous"),
                    "--variant", variant,
                ])
            files[g + ".json"] = ":" + fit + "[result]"
        source_tree(name = tag + "-fits", srcs = files)
        _generate(tag + "-replay", "b25_saturation_replay", common + train_grades + [
            "--variant", variant, "--fits", "$(location :" + tag + "-fits)",
        ] + ([] if variant == "a02" else ["--selection", _result("b25-continuous")]))
        _generate(tag + "-validation", "b25_saturation_replay", independent + test_grades + [
            "--variant", variant, "--replay", _result(tag + "-replay"),
        ])
        row = ["--row", _result(tag + "-replay"), "--validation", _result(tag + "-validation")]
        if variant != "a02":
            _generate(tag + "-diagnostics", "b25_saturation_replay", common + train_grades + [
                "--variant", variant, "--replay", _result(tag + "-replay"),
                "--validation", _result(tag + "-validation"), "--validation-chart", "$(location " + validation + ")",
            ] + [v for g in grades for v in ["--validation-grade", "$(location :b22-validation-" + g + ")"]])
            row += ["--diagnostics", _result(tag + "-diagnostics")]
        report[variant] = row
    outputs = {"summary": "summary.md", "plot": "saturation.html"}
    _generate("b25-saturation-study", "b25_saturation_report", [
        arg
        for variant in ("a02", "original", "legacy-pivot", "rational-ja", "rational-hk")
        for arg in report[variant]
    ], outputs)
    _generate("b25-lgg-study", "b25_saturation_report", ["--lgg"] + [
        arg
        for variant in ("a02", "original", "lgg-ja")
        for arg in report[variant]
    ], outputs)
    for grade in grades:
        _generate("b25-effective-" + grade, "b25_effective", common + [
            "--study", _result("b25-lgg-study"),
            "--grade", "$(location :control-grade-shadow-" + grade + ")",
            "--validation-chart", "$(location " + validation + ")",
            "--validation-grade", "$(location :b22-validation-" + grade + ")",
        ])
    _generate("b25-effective-saturation-study", "b25_effective_report", [
        arg
        for grade in grades
        for arg in ["--grade", _result("b25-effective-" + grade)]
    ], outputs)
    b26_study(common, validation, targets)
    native.python_test(
        name = "b25_effective_plot_tests",
        srcs = ["tests/b25_effective_plot_test.py"],
        base_module = "",
        env = {
            "REAL_HTML": "$(location :b25-effective-saturation-study[plot])",
            "BROWSER": "$(location //tools/web-build:chromium)",
            "BROWSER_LIBS": "$(location :browser_libs[libraries])",
            "BROWSER_FONTS": "$(location //products/perceptual-grade-book/print:pdf_fonts)",
            "NODE": "$(location //tools/web-build:node[binary])",
            "NPM": "$(location //tools/web-build:npm)",
        },
        deps = [":b25_effective_plot"],
    )

def b25_study(targets, chart, validation):
    _library("b25_spec", ["a02_spec", "b16_spec"], visible = True)
    # The search starts from B22. Publishing its result cannot change its inputs.
    native.python_library(
        name = "b25_dynamic",
        srcs = {"b25_model.py": "src/b25_model.py"},
        base_module = _PACKAGE,
        deps = [":b22_model", ":b15_model", ":control_model"],
    )
    native.python_library(
        name = "b25_model",
        deps = [":b25_dynamic", ":b25_spec"],
        visibility = _VISIBILITY,
    )
    _library("b25_grid", ["b25_layout", "b09_layout"])
    _library("b25_report", ["b25_grid", "alt_order_run", "a02_highlights"])
    _library("b25_freeze", [])
    _runner("b25_freeze")
    _test("b25_freeze", ["b25_freeze"])
    _runner("b25_report")
    _test("b25_grid", ["b25_grid"])
    _library("b25_audit", ["b25_layout", "b09_layout", "b15_report"])
    _test("b25_audit", ["b25_audit"])
    _library("b25_replay", ["b25_audit", "b25_fit"])
    _runner("b25_replay")
    _library("b25_a02", ["a02_highlights", "a02_reference", "b25_fit"])
    _runner("b25_a02")
    _test("b25_a02", ["b25_a02"])
    _library("b25_layout", ["b25_dynamic", "f9_layout", "b09_layout"])
    _test("b25_model", ["b25_model", "b25_layout", "alt_order_knots", "f9_place"])
    _library("b25_fit", ["b22_fit", "b13_fit", "b10_fit"])
    _runner("b25_fit", ["b25_dynamic"])
    _library("b25_place", ["b25_layout", "b25_fit", "f9_place"])
    _library("b25_continuous", ["b25_place"])
    _runner("b25_continuous")
    _test("b25_continuous", ["b25_continuous"])
    _test("b25_report", ["b25_report", "b25_place"])
    _library("b25_follow_model", ["b25_dynamic"])
    _test("b25_follow_model", ["b25_follow_model"])
    _library("b25_follow_fit", ["b25_follow_model", "b25_place"])
    _runner("b25_follow_fit")
    _library("b25_follow_place", ["b25_follow_fit"])
    _runner("b25_follow_place")
    _test("b25_follow_place", ["b25_follow_place"])
    _library("b25_follow_replay", ["b25_follow_fit", "b25_replay"])
    _runner("b25_follow_replay")
    _library("b25_follow_shape", ["b25_follow_model"])
    _library("b25_follow_report", ["b25_follow_shape", "b25_follow_place", "b25_report"])
    _runner("b25_follow_report")
    _test("b25_follow_report", ["b25_follow_report"])
    _library("b25_saturation_model", ["b25_dynamic"])
    _test("b25_saturation_model", ["b25_saturation_model"])
    _library("b25_saturation_fit", ["b25_saturation_model", "b25_fit"])
    _runner("b25_saturation_fit")
    _library("b25_saturation_diagnostics", ["b25_saturation_model"])
    _test("b25_saturation_diagnostics", ["b25_saturation_diagnostics"])
    _library("b25_saturation_replay", ["b25_saturation_fit", "b25_saturation_diagnostics", "b25_a02", "b25_replay"])
    _runner("b25_saturation_replay")
    _library("b25_saturation_report", ["b25_saturation_replay", "b25_report"])
    _runner("b25_saturation_report")
    _test("b25_saturation_report", ["b25_saturation_report"])
    _library("b25_effective_model", ["b25_a02", "b25_saturation_diagnostics"])
    _test("b25_effective_model", ["b25_effective_model"])
    _library("b25_effective_metrics", ["b25_saturation_diagnostics"])
    _test("b25_effective_metrics", ["b25_effective_metrics"])
    _library("b25_effective", ["b25_effective_model", "b25_effective_metrics", "b25_saturation_replay"])
    _runner("b25_effective")
    _test("b25_effective", ["b25_effective"])
    _library("b25_effective_plot", [])
    _library("b25_effective_report", ["b25_effective_plot"])
    _runner("b25_effective_report")
    b26_models()
    if not targets or not native.glob(["grades/shadow-256/ev0-2383fix.exr"]) or not native.glob(["b22_photo_weights.npz"]):
        return
    targets = targets + [("ev0-2383fix", "aces")]
    common = ["--chart", "$(location " + chart + ")", "--profile", "$(location :current_profile)"]
    _fit_a02(targets, common)
    _runner("b25_place")
    _library("b25_sensitivity", ["b25_place", "b25_grid"])
    _runner("b25_sensitivity")
    training = common + [v for grade, mode in targets for v in [
        "--input", "$(location :control-grade-shadow-" + grade + ")", mode, _result("b22-fit-" + grade),
    ]]
    trials = []
    for i in range(4):
        name = "b25-place-" + str(i)
        _generate(name, "b25_place", training + ["--index", str(i)])
        trials += ["--trial", _result(name)]
    _generate("b25-continuous", "b25_continuous", trials)
    _fits("b25-reference", targets, common, "b25-continuous")
    _follow_fits("b25-follow-fixed-fits", targets, common, "b25-continuous", fixed = True)
    follow_training = training + [
        "--continuous", _result("b25-continuous"),
        "--fits", "$(location :b25-follow-fixed-fits)",
    ]
    _follow_placements("b25-follow-initial", follow_training)
    _follow_placements("b25-follow-continuous", follow_training, retry = "b25-follow-initial")
    _follow_fits("b25-follow-refitted-fits", targets, common, "b25-follow-continuous")
    _library("b25_round", ["b25_place", "b25_grid"])
    _runner("b25_round")
    screen = training + ["--continuous", _result("b25-continuous")]
    for name in ("b25", "b25-refined"):
        grids = []
        for i in range(2):
            target = name + "-grid-" + str(i)
            args = screen + ["--index", str(i)]
            if name == "b25-refined":
                args += ["--refine", _result("b25-decision")]
            _generate(target, "b25_round", args)
            grids += ["--study", _result(target)]
        _generate(name + "-shortlist", "b25_round", screen + grids)
        _fits(name + "-finalist", targets, common, name + "-shortlist", 6)
    external = native.glob(["grades/validation-512/*.exr"])
    _saturation_study(targets, common, validation, external)
    if any(["grades/validation-512/" + g + ".exr" not in external for g, _m in targets]):
        return
    replay = common + [v for g, mode in targets for v in [
        "--input", "$(location :control-grade-shadow-" + g + ")", mode,
    ]]
    independent = ["--chart", "$(location " + validation + ")", "--profile", "$(location :current_profile)"] + [
        v for g, mode in targets for v in ["--input", "$(location :b22-validation-" + g + ")", mode]
    ]
    _generate("b25-a02-replay", "b25_a02", replay + ["--fits", "$(location :b25-a02-fits)", "replay"])
    _generate("b25-a02-validation", "b25_a02", independent + ["--replay", _result("b25-a02-replay"), "validate"])
    for tag, layout, fixed, lane in [
        ("b25-follow-fixed", "b25-continuous", True, "0"),
        ("b25-follow-refitted", "b25-follow-continuous", False, "1"),
    ]:
        _generate(tag + "-replay", "b25_follow_replay", replay + [
            "--fits", "$(location :" + tag + "-fits)",
            "--selection", _result(layout), "--lane", lane,
        ] + (["--fixed"] if fixed else []))
        _generate(tag + "-validation", "b25_follow_replay", independent + [
            "--replay", _result(tag + "-replay"), "--lane", lane,
        ])
    for name, fits, selection, i in [
        ("b25-placed", "b25-reference", "b25-continuous", 0),
    ] + [
        (prefix + "-" + str(i), prefix + "-finalist-" + str(i), prefix + "-shortlist", i)
        for prefix in ("b25", "b25-refined")
        for i in range(6)
    ]:
        args = replay + ["--fits", "$(location :" + fits + ")", "--index", str(i)]
        if selection:
            args += ["--selection", _result(selection)]
        _generate(name + "-replay", "b25_replay", args)
        _generate(name + "-validation", "b25_replay", independent + ["--replay", _result(name + "-replay"), "--index", str(i)])
    _generate("b25-follow-study", "b25_follow_report", ["--placement", _result("b25-follow-continuous")] + [
        v
        for row in ("b25-a02", "b25-placed", "b25-follow-fixed", "b25-follow-refitted")
        for v in ["--row", _result(row + "-replay"), "--validation", _result(row + "-validation")]
    ], {"summary": "summary.md", "plot": "follow.html"})
    for prefix in ("b25", "b25-refined"):
        rows = ["b25-a02", "b25-placed"] + [prefix + "-" + str(i) for i in range(6)]
        _generate(prefix + "-decision", "b25_report", [
            "--shortlist", _result(prefix + "-shortlist"), "--prefix", prefix.upper(),
        ] + [v for r in rows for v in ["--row", _result(r + "-replay")]])
        _generate(prefix + "-study", "b25_report", [
            "--decision", _result(prefix + "-decision"),
        ] + [v for r in rows for v in ["--row", _result(r + "-validation")]], {
            "summary": "summary.md",
            "selected": "selected.json",
        })
        generate(
            name = prefix + "-freeze",
            tool = ":b25_freeze_runner",
            args = ["--selected", "$(location :" + prefix + "-study[selected])"],
            outputs = {"spec": "b25_spec.py"},
        )
        _generate(prefix + "-sensitivity", "b25_sensitivity", training + [
            "--decision", _result(prefix + "-decision"),
        ], {"summary": "summary.md"})
