"""Offline curve explorer for the two-control JMh study."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":review.bzl", "review_runner")

def duo_report(browser):
    review_runner("jmh_black_toe_summary", [":jmh_duo_probe"])
    review_runner("jmh_duo_report", [":jmh_black_toe_model", ":jmh_trio", ":jmh_control_study", ":jmh_black_toe_summary"])
    native.export_file(name = "jmh-duo-template", src = "src/jmh_duo_report.html")
    tests = {"jmh_duo_report_unit_tests": {"TEMPLATE": "$(location :jmh-duo-template)"}}
    for study in ("duo", "black-toe"):
        name = "pg01-jmh-" + study
        decision = "$(location :jmh-" + study + "-decision[data])"
        generate(
            name = name,
            tool = ":jmh_duo_report_runner",
            args = [
                "--decision", decision,
                "--template", "$(location :jmh-duo-template)",
            ] + (["--toe"] if study == "black-toe" else []),
            outputs = {"html": "index.html"} | ({"summary": "summary.md"} if study == "black-toe" else {}),
        )
        tests["jmh_" + study.replace("-", "_") + "_report_tests"] = {
            "STUDY": "$(location :" + name + "[html])",
            "DECISION": decision,
            "CONTROL": study,
        }
    for name, data in tests.items():
        native.python_test(
            name = name,
            srcs = ["tests/jmh_duo_report_test.py"],
            base_module = "",
            env = browser | data | {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
            deps = [":jmh_duo_report"],
        )
