"""Standard solver and independent replay, with explicit historical targets."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":pg01_examples.bzl", "pg01_example_tools", "pg01_examples")
load(":review.bzl", "review_runner")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"
_ENV = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}

def _result(target):
    return "$(location :" + target + "[result])"

def _action(name, runner, args):
    generate(name = name, args = args, outputs = {"result": "result.json"}, tool = ":" + runner + "_runner")
    return _result(name)

def _study_tools():
    for name, deps in [
        ("pg01_pivot", [":b22_fit", ":pg01_model", ":f9_place", ":b25_place"]),
        ("pg01_round", [":b22_fit", ":pg01_model", ":pg01_pivot"]),
    ]:
        native.python_library(
            name = name,
            srcs = {name + ".py": "src/" + name + ".py"},
            base_module = _PACKAGE,
            deps = deps,
        )
        native.python_binary(name = name + "_runner", main_module = _PACKAGE + "." + name, deps = [":" + name])
        native.python_test(
            name = name + "_tests",
            srcs = ["tests/" + name + "_test.py"],
            base_module = "",
            env = _ENV,
            deps = [":" + name],
        )

def _pivot_study(targets, chart, validation, external):
    common = ["--chart", "$(location " + chart + ")", "--profile", "$(location :current_profile)"]
    rows = []
    inputs = []
    for index, (grade, mode) in enumerate(targets):
        path = "$(location :control-grade-shadow-" + grade + ")"
        args = common + ["--grade", path, "--mode", mode, "--lane", str(index)]
        pilot = _action("pg01-pilot-" + grade, "pg01_pivot", args)
        inputs += ["--input", path, mode, pilot]
        rows.append((grade, args + ["--pilot", pilot]))
    trials = []
    for i in range(4):
        trial = _action("pg01-place-" + str(i), "pg01_pivot", common + inputs + ["--lane", str(i)])
        trials += ["--trial", trial]
    search = _action("pg01-pivot-search", "pg01_pivot", trials)
    fits = {}
    results = []
    for grade, args in rows:
        name = "pg01-rounded-" + grade
        fits[grade] = _action(name, "pg01_round", ["fit", "--search", search] + args)
        results += ["--result", fits[grade]]
    selection = _action("pg01-pivot-selection", "pg01_round", ["select", "--search", search] + results)
    if not all(["grades/validation-512/" + grade + ".exr" in external for grade in fits]):
        return
    outputs = {"search.json": ":pg01-pivot-search[result]", "selection.json": ":pg01-pivot-selection[result]"}
    for grade, fit in fits.items():
        name = "pg01-pivot-validation-" + grade
        _action(name, "pg01_round", [
            "validate", "--selection", selection, "--validation", "$(location " + validation + ")",
            "--validation-grade", "$(location :b22-validation-" + grade + ")",
            "--profile", "$(location :current_profile)", "--result", fit,
        ])
        outputs["validation/" + grade + ".json"] = ":" + name + "[result]"
        outputs["fits/" + grade + ".json"] = ":pg01-rounded-" + grade + "[result]"
    source_tree(name = "pg01-pivot-study", srcs = outputs)

def b22_fit(targets, chart, validation, pg01_steps, corpus):
    _study_tools()
    pg01_example_tools()
    review_runner("pg01_range", [":b22_fit"])
    review_runner("pg01_linear_report", [":pg01_matrix"])
    for name, deps in [
        ("pg01_matrix", [":pg01_linear", ":pg01_model"]),
        ("pg01_solver", [":pg01_matrix", ":b10_fit"]),
    ]:
        native.python_library(
            name = name,
            srcs = {name + ".py": "src/" + name + ".py"},
            base_module = _PACKAGE,
            deps = deps,
        )
    for name in ["pg01_matrix", "pg01_solver", "pg01_search", "pg01_range"]:
        native.python_test(
            name = name + "_tests",
            srcs = ["tests/" + name + "_test.py"],
            base_module = "",
            env = _ENV,
            deps = [":pg01_range", ":pg01_linear_report"] if name == "pg01_range" else [":b22_fit"],
        )
    native.python_library(
        name = "b22_model",
        srcs = {"b22_model.py": "src/b22_model.py"},
        base_module = _PACKAGE,
        deps = [":b16_model", ":b22_capacity", ":b22_spec"],
        visibility = ["//libraries/perceptual-grade-lut-fit/dctl/tests:"],
    )
    native.python_test(
        name = "b22_model_tests",
        srcs = ["tests/b22_model_test.py"],
        base_module = "",
        env = _ENV,
        deps = [":b22_model"],
    )
    native.python_library(
        name = "b22_fit",
        srcs = {"b22_fit.py": "src/b22_fit.py"},
        base_module = _PACKAGE,
        deps = [":alt_dataset", ":alt_order_run", ":b10_fit", ":b22_model", ":b22_weights", ":pg01_reference", ":pg01_solver"],
    )
    native.python_binary(name = "b22_fit_runner", main_module = _PACKAGE + ".b22_fit", deps = [":b22_fit"])
    native.python_binary(name = "pg01_fit_runner", main_module = _PACKAGE + ".b22_fit", deps = [":b22_fit"])
    review_runner("pg012_fit", [":pg012_reference", ":pg013_reference", ":pg014_reference", ":ok_score"])
    # Only the experimental runner needs the HK table and audit.
    native.python_binary(name = "b24_fit_runner", main_module = _PACKAGE + ".b22_fit", deps = [":b22_fit", ":b24_model"])
    native.python_test(
        name = "b22_fit_tests",
        srcs = ["tests/b22_fit_test.py"],
        base_module = "",
        env = _ENV,
        deps = [":b22_fit", ":b24_model", ":pg01_model"],
    )

    # Private grades are optional. Model tests and profile regeneration can
    # run without them or the 26 photographs used in historical studies.
    direct = "ev0-2383fix"
    if not targets or not native.glob(["grades/shadow-256/" + direct + ".exr"]):
        return
    targets = targets + [(direct, "aces")]
    if not native.glob(["b22_photo_weights.npz"]):
        return
    external = native.glob(["grades/validation-512/*.exr"])
    for grade, _ in targets:
        path = "grades/validation-512/" + grade + ".exr"
        if path in external:
            native.export_file(name = "b22-validation-" + grade, src = path, mode = "reference")
    if len(targets) == 9:
        _pivot_study(targets, chart, validation, external)
    for version, objective, smoke in [
        ("pg014", "photo", False),
        ("pg014", "photo", True),
        ("pg013", "photo", False),
        ("pg013", "photo", True),
        ("pg012", "photo", False),
        ("pg012", "photo", True),
        ("pg01", "photo", False),
        ("pg01", "photo", True),
        ("pg01-xy", "photo", False),
        ("pg01-slider", "photo", False),
        ("b22", "photo", False),
        ("b22", "uniform", False),
        ("b22", "photo", True),
        ("b24", "photo", False),
        ("b24", "photo", True),
    ]:
        prefix = version + ("-smoke" if smoke else "-uniform" if objective == "uniform" else "")
        runner = "pg012" if version in ("pg013", "pg014") else "pg01" if version.startswith("pg01-") else version
        steps = "2" if smoke else pg01_steps if runner in ("pg01", "pg012") else ""
        fits = {}
        scores = {}
        for i, (grade, mode) in enumerate(targets):
            if smoke and grade not in ("ev0-rgc-5219", direct):
                continue
            common = [
                "--model", version,
                "--chart", "$(location " + chart + ")",
                "--grade", "$(location :control-grade-shadow-" + grade + ")",
                "--profile", "$(location :current_profile)",
                "--mode", mode,
            ] + ([] if runner == "pg012" else ["--objective", objective]) + ["--lane", str(i)]
            fit = prefix + "-fit-" + grade
            generate(
                name = fit,
                args = common + ["fit"] + (["--steps", steps] if steps else []),
                outputs = {"result": "result.json"},
                tool = ":" + runner + "_fit_runner",
            )
            fits[grade + ".json"] = ":" + fit + "[result]"
            if runner == "pg01" and not smoke and len(targets) == 9:
                for limit in ["25", "100"]:
                    fixed = prefix + "-fixed-" + limit + "-" + grade
                    if (steps or "25") == limit:
                        native.alias(name = fixed, actual = ":" + fit)
                    else:
                        _action(fixed, "pg01_fit", common + ["fit", "--steps", limit])
            path = "grades/validation-512/" + grade + ".exr"
            if path not in external:
                continue
            score = prefix + "-score-" + grade
            generate(
                name = score,
                args = common + [
                    "score", "--result", "$(location :" + fit + "[result])",
                    "--validation", "$(location " + validation + ")",
                    "--validation-grade", "$(location :b22-validation-" + grade + ")",
                ],
                outputs = {"result": "result.json"},
                tool = ":" + runner + "_fit_runner",
            )
            scores[grade + ".json"] = ":" + score + "[result]"
        source_tree(name = prefix + "-fit", srcs = fits)
        if prefix == "pg014":
            native.alias(name = "fit", actual = ":pg014-fit")
        if len(scores) == len(fits):
            source_tree(name = prefix if smoke else prefix + "-score", srcs = scores)
            if prefix == "pg014":
                native.alias(name = "score", actual = ":pg014-score")
    if len(targets) == 9 and all(["grades/validation-512/" + grade + ".exr" in external for grade, _ in targets]):
        review_runner("pg014_compare", [":pg013_reference", ":pg014_reference"])
        generate(
            name = "pg014-comparison",
            tool = ":pg014_compare_runner",
            args = [
                "--pair", "$(location :pg013-fit)", "$(location :pg013-score)",
                "--pair", "$(location :pg014-fit)", "$(location :pg014-score)",
            ],
            outputs = {"json": "comparison.json", "summary": "summary.md"},
        )
        _linear_study(targets, chart, validation, corpus)

def _linear_study(targets, chart, validation, corpus):
    outputs = {}
    for i, (grade, mode) in enumerate(targets):
        name = "pg01-linear-match-" + grade
        args = [
            "--chart", "$(location " + chart + ")",
            "--grade", "$(location :control-grade-shadow-" + grade + ")",
            "--profile", "$(location :current_profile)",
            "--mode", mode, "--lane", str(i),
            "--validation", "$(location " + validation + ")",
            "--validation-grade", "$(location :b22-validation-" + grade + ")",
        ]
        for limit in ["25", "100"]:
            args.extend(["--budget", limit] + [
                _result(version + "-fixed-" + limit + "-" + grade)
                for version in ["pg01-xy", "pg01-slider", "pg01"]
            ])
        _action(name, "pg01_range", args)
        outputs[grade + ".json"] = ":" + name + "[result]"
    source_tree(name = "pg01-linear-trials", srcs = outputs)
    generate(
        name = "pg01-linear-report",
        args = ["--trials", "$(location :pg01-linear-trials)"],
        outputs = {"result": "result.json", "summary": "summary.md"},
        tool = ":pg01_linear_report_runner",
    )
    pg01_examples(corpus, validation, targets)
    source_tree(name = "pg01-linear-study", srcs = {
        "examples": ":pg01-linear-examples",
        "report.json": ":pg01-linear-report[result]",
        "summary.md": ":pg01-linear-report[summary]",
        "trials": ":pg01-linear-trials",
    })
