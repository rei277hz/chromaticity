"""Offline explorer and numerical report for the JMh shadow study."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":review.bzl", "review_runner")

def trio_report(browser):
    review_runner("jmh_trio_report", [":jmh_trio", ":jmh_controls", ":jmh_trio_study"])
    native.export_file(name = "jmh-trio-template", src = "src/jmh_trio_report.html")
    generate(
        name = "pg01-jmh-trio",
        tool = ":jmh_trio_report_runner",
        args = [
            "--decision", "$(location :jmh-trio-decision[data])",
            "--census", "$(location :jmh-trio-census[data])",
            "--examples", "$(location :jmh-trio-examples)",
            "--template", "$(location :jmh-trio-template)",
        ],
        outputs = {"html": "index.html", "report": "report.json", "summary": "summary.md"},
    )
    for name, inputs in {
        "jmh_trio_report_unit_tests": {"TEMPLATE": "$(location :jmh-trio-template)"},
        "jmh_trio_report_tests": {"STUDY": "$(location :pg01-jmh-trio)"},
    }.items():
        native.python_test(
            name = name,
            srcs = ["tests/jmh_trio_report_test.py"],
            base_module = "",
            env = browser | inputs | {
                "JAX_ENABLE_X64": "1",
                "JAX_PLATFORMS": "cpu",
                "OPENBLAS_NUM_THREADS": "1",
            },
            deps = [":jmh_trio_report", ":jmh_control_study", "//third_party:pillow"],
        )
