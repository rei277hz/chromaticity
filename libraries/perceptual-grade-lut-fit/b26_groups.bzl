"""Matched B25 continuation fits and paired open-stage traces."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")

def b26_groups(common, validation):
    package = "color_tools.perceptual_grade_lut_fit"
    native.python_library(
        name = "b26_groups",
        srcs = {"b26_groups.py": "src/b26_groups.py"},
        base_module = package,
        deps = [":b25_effective"],
    )
    native.python_binary(
        name = "b26_groups_runner",
        main_module = package + ".b26_groups",
        deps = [":b26_groups"],
    )
    native.python_test(
        name = "b26_groups_tests",
        srcs = ["tests/b26_groups_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [":b26_groups"],
    )
    args = []
    for grade in ("ev0-rgc-5219", "ev0-rgc-8547"):
        name = "b26-groups-" + grade
        generate(
            name = name,
            tool = ":b26_groups_runner",
            args = common + [
                "--study", "$(location :b25-lgg-study[result])",
                "--grade", "$(location :control-grade-shadow-" + grade + ")",
                "--validation-chart", "$(location " + validation + ")",
                "--validation-grade", "$(location :b22-validation-" + grade + ")",
            ],
            outputs = {"result": "result.json"},
        )
        args += ["--row", "$(location :" + name + "[result])"]
    generate(
        name = "b26-groups",
        tool = ":b26_groups_runner",
        args = args,
        outputs = {"result": "result.json", "summary": "summary.md"},
    )
