"""Full positive-weight confirmation for frozen JMh shadow controls."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":review.bzl", "review_runner")

def trio_census(common, validation):
    review_runner("jmh_trio_census", [":jmh_trio_study"])
    generate(
        name = "jmh-trio-census",
        tool = ":jmh_trio_census_runner",
        args = common + [
            "--primary-grades", "$(location :jmh-primary-grades)",
            "--validation", "$(location " + validation + ")",
            "--validation-grades", "$(location :jmh-validation-grades)",
            "--decision", "$(location :jmh-trio-decision[data])",
        ],
        outputs = {"data": "result.json"},
    )
    native.python_test(
        name = "jmh_trio_census_tests",
        srcs = ["tests/jmh_trio_census_test.py"],
        base_module = "",
        deps = [":jmh_trio_census"],
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
    )
