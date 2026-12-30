"""Numerical safety and finite photographic edits with Toe Lift 36 J."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":b22_weights.bzl", "b22_reserve")
load(":review.bzl", "review_runner")
load(":six_review.bzl", "six_review")

def _job(name, runner, args):
    generate(name = name, tool = ":jmh_six_" + runner + "_runner", args = args, outputs = {"data": "result.json"})
    return "$(location :" + name + "[data])"

def six(targets, common, validation, browser):
    review_runner("jmh_six_freeze", [])
    _job("jmh-six-freeze", "freeze", [
        "--decision", "$(location :jmh-black-toe-decision[data])",
        "--short", "$(location :jmh-black-toe-short[data])",
    ])
    native.export_file(name = "jmh-six-original", src = "pg01_jmh_toe_005.json", mode = "reference")
    original = "$(location :jmh-six-original)"
    measure = common + [
        "--validation", "$(location " + validation + ")",
        "--primary-grades", "$(location :jmh-primary-grades)",
        "--validation-grades", "$(location :jmh-validation-grades)",
    ]
    review_runner("jmh_six_precision", [":jmh_duo_study", ":jmh_six_model"])
    precision = _job("jmh-six-precision", "precision", ["--decision", original] + measure)
    review_runner("jmh_six_model", [":jmh_black_toe_model"])
    review_runner("jmh_six_base", [":jmh_six_model", ":jmh_duo_probe"])
    base = _job("jmh-six-base", "base", ["--decision", original] + measure)
    review_runner("jmh_six_scenes", [":jmh_trio_scenes", ":jmh_duo_probe", ":jmh_six_model", ":ok_pair"])
    original_scenes = _scenes("base", base, ["--model", "toe-lift-36"])
    review_runner("jmh_six_fit", [":jmh_six_model", ":jmh_trial"])
    short = _fits(targets, common, "short")
    review_runner("jmh_six_collect", [":jmh_six_model", ":jmh_shadow_select"])
    screen = _job("jmh-six-screen", "collect", ["--original", original, "--parts", short])
    parts = _fits(targets, common, "full", screen)
    full = _job("jmh-six-full", "collect", ["--original", original, "--parts", parts, "--screen", screen])
    review_runner("jmh_six_response", [":jmh_six_precision", ":jmh_duo_probe"])
    response = _job("jmh-six-response", "response", ["--decision", base, "--fits", full] + measure)
    review_runner("jmh_six_evaluate", [":jmh_six_model", ":jmh_duo_study"])
    review_runner("jmh_six_decision", [":jmh_six_model", ":jmh_result", ":jmh_shadow_select"])
    records = []
    for i, key in enumerate(("toe-lift-36", "continuous", "tail-pivot", "tail-wide")):
        result = _job("jmh-six-evaluate-" + key, "evaluate", [
            "--base", base, "--key", key, "--lane", str(i),
        ] + measure + (["--fits", full] if i >= 2 else []))
        records += ["--part", result]
    charts = _job("jmh-six-charts", "decision", records)
    scenes = _scenes("variants", charts, ["--variants-only"])
    decision = _job("jmh-six-decision", "decision", [
        "--charts", charts, "--base", base, "--original-scenes", original_scenes, "--variants", scenes,
    ])
    six_review(browser)
    review_runner("jmh_six_report", [":jmh_six_precision", ":jmh_duo_report"])
    generate(
        name = "pg01-jmh-six",
        tool = ":jmh_six_report_runner",
        args = [
            "--template", "$(location :jmh-duo-template)", "--decision", decision,
            "--precision", precision, "--screen", screen, "--response", response,
            "--original", "$(location :jmh-six-scenes-base)", "--variants", "$(location :jmh-six-scenes-variants)",
            "--inventory", "$(location :jmh-six-inventory[summary])",
        ],
        outputs = {"html": "index.html", "report": "report.json", "summary": "summary.md"},
    )
    native.python_test(
        name = "jmh_six_model_tests",
        srcs = ["tests/jmh_six_model_test.py"],
        base_module = "",
        deps = [":jmh_six_decision"],
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "PRECISION": precision},
    )
    for mod in ("scenes", "precision", "response"):
        native.python_test(
            name = "jmh_six_" + mod + "_tests",
            srcs = ["tests/jmh_six_" + mod + "_test.py"],
            base_module = "",
            deps = [":jmh_six_" + mod],
            env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        )

def _scenes(suffix, decision, flags):
    args = ["--decision", decision] + flags
    parts = []
    for lane, (index, _, digest, cohort, _) in enumerate(b22_reserve()):
        name = "jmh-six-frame-" + suffix + "-" + str(index)
        _job(name, "scenes", args + [
            "--frame", "$(location :b21-frame-" + str(index) + "-exr)", digest, cohort,
            "--lane", str(lane), "--color", "$(location :b19-color)",
        ])
        parts += ["--part", "$(location :" + name + ")"]
    return _job("jmh-six-scenes-" + suffix, "scenes", args + parts)

def _fits(targets, common, budget, screen = None):
    folder = "jmh-six-" + budget + "-parts"
    parts = {}
    for slot, key in enumerate(("tail-pivot", "tail-wide")):
        for lane, (grade, mode) in enumerate(targets):
            name = "jmh-six-" + budget + "-" + key + "-" + grade
            _job(name, "fit", common + [
                "--grade", "$(location :control-grade-shadow-" + grade + ")",
                "--mode", mode, "--budget", budget, "--key", key, "--lane", str(18 + 9 * slot + lane),
            ] + (["--screen", screen] if screen else []))
            parts[name + ".json"] = ":" + name + "[data]"
    source_tree(name = folder, srcs = parts)
    return "$(location :" + folder + ")"
