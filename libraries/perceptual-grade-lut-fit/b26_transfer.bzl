"""B26 warm transfer into the native 8547 open Grade."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"

def b26_transfer(common, validation):
    native.python_library(
        name = "b26_transfer",
        srcs = {"b26_transfer.py": "src/b26_transfer.py"},
        base_module = _PACKAGE,
        deps = [":b26_bridge"],
    )
    native.python_binary(
        name = "b26_transfer_runner",
        main_module = _PACKAGE + ".b26_transfer",
        deps = [":b26_transfer"],
    )
    native.python_test(
        name = "b26_transfer_tests",
        srcs = ["tests/b26_transfer_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [":b26_transfer"],
    )
    generate(
        name = "b26-transfer",
        tool = ":b26_transfer_runner",
        args = common + [
            "--grade", "$(location :control-grade-shadow-ev0-rgc-8547)",
            "--validation-chart", "$(location " + validation + ")",
            "--validation-grade", "$(location :b22-validation-ev0-rgc-8547)",
            "--study", "$(location :b25-lgg-study[result])",
            "--source", "$(location :b26-bridge-18-ev0-rgc-8547[result])",
        ],
        outputs = {"result": "result.json", "summary": "summary.md"},
    )
