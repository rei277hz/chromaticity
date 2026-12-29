"""PG 0.1 solver and independent replay, with explicit historical targets."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"
_ENV = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}

def b22_fit(targets, chart, validation):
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
        deps = [":alt_dataset", ":alt_order_run", ":b10_fit", ":b13_fit", ":b22_model", ":b22_weights", ":pg01_model"],
    )
    native.python_binary(name = "b22_fit_runner", main_module = _PACKAGE + ".b22_fit", deps = [":b22_fit"])
    native.python_binary(name = "pg01_fit_runner", main_module = _PACKAGE + ".b22_fit", deps = [":b22_fit"])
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
    for version, objective, smoke in [
        ("pg01", "photo", False),
        ("pg01", "photo", True),
        ("b22", "photo", False),
        ("b22", "uniform", False),
        ("b22", "photo", True),
        ("b24", "photo", False),
        ("b24", "photo", True),
    ]:
        prefix = version + ("-smoke" if smoke else "-uniform" if objective == "uniform" else "")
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
                "--mode", mode, "--objective", objective, "--lane", str(i),
            ]
            fit = prefix + "-fit-" + grade
            generate(
                name = fit,
                args = common + ["fit"] + (["--steps", "2"] if smoke else []),
                outputs = {"result": "result.json"},
                tool = ":" + version + "_fit_runner",
            )
            fits[grade + ".json"] = ":" + fit + "[result]"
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
                tool = ":" + version + "_fit_runner",
            )
            scores[grade + ".json"] = ":" + score + "[result]"
        source_tree(name = prefix + "-fit", srcs = fits)
        if prefix == "pg01":
            native.alias(name = "fit", actual = ":pg01-fit")
        if len(scores) == len(fits):
            source_tree(name = prefix if smoke else prefix + "-score", srcs = scores)
            if prefix == "pg01":
                native.alias(name = "score", actual = ":pg01-score")
