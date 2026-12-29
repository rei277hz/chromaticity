"""Independent 8547 control-domain tests at fixed A02_1000 pixel laws."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"

def b26_domain(common, validation):
    native.python_library(
        name = "b26_domain",
        srcs = {"b26_domain.py": "src/b26_domain.py"},
        base_module = _PACKAGE,
        deps = [":b26_bridge"],
    )
    native.python_binary(
        name = "b26_domain_runner",
        main_module = _PACKAGE + ".b26_domain",
        deps = [":b26_domain"],
    )
    native.python_test(
        name = "b26_domain_tests",
        srcs = ["tests/b26_domain_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [":b26_domain"],
    )
    rows = []
    for bits in (0, 1, 2, 4, 8, 14, 13, 11, 7, 15, 16, 32, 45, 29):
        name = "b26-domain-" + str(bits)
        endpoint = {
            0: ["--endpoint", "$(location :b25-a02-fit-ev0-rgc-8547[result])"],
            15: ["--endpoint", "$(location :b26-bridge-0-ev0-rgc-8547[result])"],
        }.get(bits, [])
        generate(
            name = name,
            tool = ":b26_domain_runner",
            args = common + [
                "--grade", "$(location :control-grade-shadow-ev0-rgc-8547)",
                "--reference", "$(location :b22-fit-ev0-rgc-8547[result])",
                "--validation-chart", "$(location " + validation + ")",
                "--validation-grade", "$(location :b22-validation-ev0-rgc-8547)",
                "--bits", str(bits),
            ] + endpoint,
            outputs = {"result": "result.json"},
        )
        rows.extend(["--row", "$(location :" + name + "[result])"])
    generate(
        name = "b26-domain",
        tool = ":b26_domain_runner",
        args = rows,
        outputs = {"result": "result.json", "summary": "summary.md"},
    )
