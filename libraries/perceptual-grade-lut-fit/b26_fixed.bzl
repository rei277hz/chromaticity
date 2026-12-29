"""Warp coordinate diagnostics on the frozen nine-grade B25 layout."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")

def b26_fixed(common, validation):
    package = "color_tools.perceptual_grade_lut_fit"
    native.python_library(
        name = "b26_fixed",
        srcs = {"b26_fixed.py": "src/b26_fixed.py"},
        base_module = package,
        deps = [":b25_effective", ":b26_model"],
    )
    native.python_binary(
        name = "b26_fixed_runner",
        main_module = package + ".b26_fixed",
        deps = [":b26_fixed"],
    )
    native.python_test(
        name = "b26_fixed_tests",
        srcs = ["tests/b26_fixed_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [":b26_fixed"],
    )
    args = ["--study", "$(location :b25-lgg-study[result])"]
    for grade in ("ev0-rgc-5219", "ev0-rgc-8547"):
        for variant in ("precision", "exposure", "precision-exposure"):
            name = "b26-fixed-" + variant + "-" + grade
            generate(
                name = name,
                tool = ":b26_fixed_runner",
                args = common + [
                    "--variant", variant,
                    "--selection", "$(location :b25-continuous[result])",
                    "--grade", "$(location :control-grade-shadow-" + grade + ")",
                    "--reference", "$(location :b22-fit-" + grade + "[result])",
                    "--validation-chart", "$(location " + validation + ")",
                    "--validation-grade", "$(location :b22-validation-" + grade + ")",
                ],
                outputs = {"result": "result.json"},
            )
            args.extend(["--row", "$(location :" + name + "[result])"])
    generate(
        name = "b26-fixed",
        tool = ":b26_fixed_runner",
        args = args,
        outputs = {"result": "result.json", "summary": "summary.md"},
    )
