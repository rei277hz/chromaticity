"""B26 chart support and solver sensitivity for frozen native open grades."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"

def b26_support(common, validation):
    native.python_library(
        name = "b26_support",
        srcs = {"b26_support.py": "src/b26_support.py"},
        base_module = _PACKAGE,
        deps = [":b25_effective"],
    )
    native.python_binary(
        name = "b26_support_runner",
        main_module = _PACKAGE + ".b26_support",
        deps = [":b26_support"],
    )
    native.python_test(
        name = "b26_support_tests",
        srcs = ["tests/b26_support_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [":b26_support"],
    )
    generate(
        name = "b26-support",
        tool = ":b26_support_runner",
        args = common + [
            "--study", "$(location :b25-lgg-study[result])",
            "--validation-chart", "$(location " + validation + ")",
        ] + [
            arg
            for grade in ("ev0-rgc-5219", "ev0-rgc-8547")
            for arg in [
                "--grade", "$(location :control-grade-shadow-" + grade + ")",
                "--validation-grade", "$(location :b22-validation-" + grade + ")",
            ]
        ],
        outputs = {"result": "result.json", "summary": "summary.md"},
    )
