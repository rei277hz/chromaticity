"""Three-way shadow independence, conditional refits and frozen replay."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":review.bzl", "review_runner")
load(":trio_census.bzl", "trio_census")
load(":trio_refit.bzl", "trio_refit")
load(":trio_report.bzl", "trio_report")
load(":trio_review.bzl", "trio_review")

def _job(name, tool, args):
    generate(name = name, tool = ":" + tool + "_runner", args = args, outputs = {"data": "result.json"})
    return "$(location :" + name + "[data])"

def trio(targets, common, validation, browser):
    trio_refit(targets, common, validation)
    native.python_library(
        name = "jmh_trio",
        srcs = {"jmh_trio.py": "src/jmh_trio.py"},
        base_module = "color_tools.perceptual_grade_lut_fit",
        deps = [":jmh_joint", ":jmh_trio_model", ":jmh_control_study"],
    )
    review_runner("jmh_trio_study", [":jmh_trio", ":jmh_control_study"])
    source = common + [
        "--primary-grades", "$(location :jmh-primary-grades)",
        "--validation", "$(location " + validation + ")",
        "--validation-grades", "$(location :jmh-validation-grades)",
    ]
    exact = _job("jmh-trio-exact", "jmh_trio_study", ["exact"] + source)
    parts = []
    fits = ["--fits", "$(location :jmh-trio-short[data])"]
    for i in range(16):
        parts += ["--part", _job("jmh-trio-probe-" + str(i), "jmh_trio_study", [
            "part", "--slot", str(i),
        ] + fits + source)]
    screen = _job("jmh-trio-screen", "jmh_trio_study", ["screen"] + fits + parts)
    review_runner("jmh_trio_decision", [":jmh_trio_study"])
    decision = _job("jmh-trio-decision", "jmh_trio_decision", [
        "--exact", exact, "--screen", screen, "--short", "$(location :jmh-trio-short[data])",
        "--fits", "$(location :jmh-trio-full[data])",
        "--replay", "$(location :jmh-trio-refit-replay[data])",
    ] + source)
    trio_report(browser)
    trio_review(browser, decision)
    trio_census(common, validation)
    native.python_test(
        name = "jmh_trio_tests",
        srcs = ["tests/jmh_trio_test.py"],
        base_module = "",
        deps = [":jmh_trio_decision"],
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
    )
    native.test_suite(
        name = "jmh-trio-tests",
        tests = [
            ":jmh_trio_tests",
            ":jmh_trio_model_tests",
            ":jmh_trio_census_tests",
            ":jmh_trio_report_unit_tests",
            ":jmh_trio_report_tests",
            ":jmh_trio_scenes_tests",
            ":jmh_trio_blind_tests",
            ":jmh_trio_browser_tests",
            ":jmh-trio-packet-tests",
        ],
    )
