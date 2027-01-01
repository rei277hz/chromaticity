"""Conditional JMh low-curve refits and independent 512 replay."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":review.bzl", "review_runner")

def _job(name, tool, args):
    generate(name = name, tool = ":" + tool + "_runner", args = args, outputs = {"data": "result.json"})
    return "$(location :" + name + "[data])"

def _fit(targets, common, mode, selection):
    name = "jmh-trio-" + mode
    chosen = _job(name + "-ids", "jmh_trio_refit_merge", ["--budget", mode, "--selection", selection])
    slots = 4 if mode == "short" else 3
    parts = {}
    for batch in range(slots):
        for i, (grade, chart_mode) in enumerate(targets):
            key = name + "-" + str(batch) + "-" + grade
            args = common + [
                "--grade", "$(location :control-grade-shadow-" + grade + ")", "--mode", chart_mode,
                "--selection", chosen, "--batch", str(batch), "--lane", str(9 * batch + i),
                "--budget", mode,
            ]
            _job(key, "jmh_trio_refit", args)
            parts[key + ".json"] = ":" + key + "[data]"
    source_tree(name = name + "-parts", srcs = parts)
    return _job(name, "jmh_trio_refit_merge", [
        "--fits", "$(location :" + name + "-parts)", "--selection", chosen, "--budget", mode,
    ])

def trio_refit(targets, common, validation):
    native.python_library(
        name = "jmh_trio_model",
        base_module = "color_tools.perceptual_grade_lut_fit",
        srcs = {"jmh_trio_model.py": "src/jmh_trio_model.py"},
        deps = [":jmh_controls"],
    )
    review_runner("jmh_trio_refit", [":jmh_trio_model", ":jmh_trial"])
    review_runner("jmh_trio_refit_merge", [":jmh_trio_refit", ":jmh_shadow_select"])
    _fit(targets, common, "short", "$(location :jmh-trio-exact[data])")
    full = _fit(targets, common, "full", "$(location :jmh-trio-screen[data])")
    replay = common + ["--decision", full, "--validation", "$(location " + validation + ")"]
    for grade, _ in targets:
        replay += ["--grades", "$(location :control-grade-shadow-" + grade + ")", "$(location :b22-validation-" + grade + ")"]
    review_runner("jmh_trio_refit_replay", [":jmh_trio_refit_merge", ":jmh_shadow_replay", ":jmh_result", ":jmh_shadow_decision"])
    paths = []
    for i in range(3):
        paths += ["--replay", _job("jmh-trio-refit-replay-" + str(i), "jmh_trio_refit_replay",
                                   replay + ["--slot", str(i), "--lane", str(i)])]
    _job("jmh-trio-refit-replay", "jmh_trio_refit_replay", ["--decision", full] + paths)
    native.python_test(
        name = "jmh_trio_model_tests",
        srcs = ["tests/jmh_trio_model_test.py"],
        base_module = "",
        deps = [":jmh_trio_refit_merge", ":jmh_trio_refit_replay"],
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
    )
