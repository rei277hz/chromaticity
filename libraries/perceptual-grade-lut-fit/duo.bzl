"""Matched LUT-fit studies of Black Level with Shadow Brightness or Toe."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":duo_report.bzl", "duo_report")
load(":review.bzl", "review_runner")

def _job(name, runner, args):
    generate(name = name, tool = ":" + runner + "_runner", args = args, outputs = {"data": "result.json"})
    return "$(location :" + name + "[data])"

def _fit(targets, common, budget, args, stride, suffix = "", toe = False):
    name = ("jmh-black-toe-" if toe else "jmh-duo-") + budget + suffix
    runner = "jmh_black_toe_refit" if toe else "jmh_duo_refit"
    ids = _job(name + "-ids", "jmh_duo_fit_data", ["--budget", budget] + args + (["--toe"] if toe else []))
    parts = {}
    for slot in range(stride):
        for lane, (grade, mode) in enumerate(targets):
            key = name + "-" + str(slot) + "-" + grade
            _job(key, runner, common + [
                "--grade", "$(location :control-grade-shadow-" + grade + ")",
                "--mode", mode, "--budget", budget, "--selection", ids,
                "--stride", str(stride), "--slot", str(slot), "--lane", str(slot * 9 + lane),
            ])
            parts[key + ".json"] = ":" + key + "[data]"
    source_tree(name = name + "-parts", srcs = parts)
    return _job(name, "jmh_duo_fit_data", [
        "--budget", budget, "--selection", ids, "--fits", "$(location :" + name + "-parts)",
        "--reference", "$(location :jmh-trio-" + budget + "[data])",
    ])

def duo(targets, common, validation, browser):
    review_runner("jmh_duo_model", [":jmh_trio_model", ":jmh_controls"])
    review_runner("jmh_black_toe_model", [":jmh_duo_model"])
    review_runner("jmh_black_toe_refit", [":jmh_black_toe_model", ":jmh_trial"])
    review_runner("jmh_duo_refit", [":jmh_duo_model", ":jmh_trial"])
    review_runner("jmh_duo_fit_data", [":jmh_duo_refit", ":jmh_shadow_select", ":jmh_black_toe_model"])
    short = _fit(targets, common, "short", [], 4)
    review_runner("jmh_duo_probe", [":jmh_black_toe_model", ":jmh_trio_census"])
    review_runner("jmh_duo_study", [
        ":jmh_duo_probe", ":jmh_duo_fit_data", ":jmh_shadow_replay",
        ":jmh_shadow_decision", ":jmh_result",
    ])
    measure = common + [
        "--validation", "$(location " + validation + ")",
        "--primary-grades", "$(location :jmh-primary-grades)",
        "--validation-grades", "$(location :jmh-validation-grades)",
    ]
    parts = []
    for lane in range(11):
        part = _job("jmh-duo-measure-" + str(lane), "jmh_duo_study", [
            "short", "--fits", short, "--lane", str(lane),
        ] + measure)
        parts += ["--part", part]
    screen = _job("jmh-duo-screen", "jmh_duo_study", ["screen", "--fits", short] + parts)
    full = _fit(targets, common, "full", ["--screen", screen], 2)
    alternate = _fit(targets, common, "full", ["--screen", screen, "--falloff"], 1, "-falloff")
    comparison = _job("jmh-duo-full-comparison", "jmh_duo_fit_data", [
        "--budget", "full", "--combine", full, alternate,
    ])
    confirmed = []
    for i in range(4):
        part = _job("jmh-duo-confirm-" + str(i), "jmh_duo_study", [
            "full", "--fits", comparison, "--lane", str(i),
        ] + measure)
        confirmed += ["--part", part]
    _job("jmh-duo-decision", "jmh_duo_study", [
        "final", "--fits", comparison, "--screen", screen,
    ] + confirmed)
    _toe(targets, common, measure)
    duo_report(browser)
    for mod, deps in {
        "jmh_duo_probe": [":jmh_duo_probe"],
        "jmh_duo_model": [":jmh_duo_model", ":jmh_duo_study"],
        "jmh_black_toe_model": [":jmh_black_toe_model", ":jmh_duo_study"],
    }.items():
        native.python_test(
            name = mod + "_tests",
            srcs = ["tests/" + mod + "_test.py"],
            base_module = "",
            deps = deps,
            env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        )

def _toe(targets, common, measure):
    short = _fit(targets, common, "short", [], 4, toe = True)
    parts = []
    for i in range(11):
        part = _job("jmh-black-toe-measure-" + str(i), "jmh_duo_study", [
            "short", "--toe", "--fits", short, "--lane", str(i),
        ] + measure)
        parts += ["--part", part]
    screen = _job("jmh-black-toe-screen", "jmh_duo_study", ["screen", "--toe", "--fits", short] + parts)
    full = _fit(targets, common, "full", ["--screen", screen], 3, toe = True)
    confirmed = []
    for i in range(4):
        part = _job("jmh-black-toe-confirm-" + str(i), "jmh_duo_study", [
            "full", "--toe", "--fits", full, "--lane", str(i),
        ] + measure)
        confirmed += ["--part", part]
    decision = _job("jmh-black-toe-decision", "jmh_duo_study", [
        "final", "--toe", "--fits", full, "--screen", screen,
        "--brightness", "$(location :jmh-duo-decision[data])",
    ] + confirmed)
    review_runner("jmh_black_toe_sensitivity", [":jmh_duo_probe"])
    _job("jmh-black-toe-sensitivity", "jmh_black_toe_sensitivity", ["--decision", decision] + measure)
