"""Reuse the matched shadow review for Toe Lift comparison candidates."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":b22_weights.bzl", "b22_reserve")
load(":review.bzl", "review_runner")

def six_review(browser):
    review_runner("jmh_six_review", [":jmh_six_model", ":jmh_trio_blind", ":jmh_trio_scenes"])
    tool = ":jmh_six_review_runner"
    decision = ["--decision", "$(location :jmh-six-decision[data])"]
    template = "$(location :jmh-trio-review-template)"
    replays = []
    for lane, (index, _, digest, cohort, _) in enumerate(b22_reserve()):
        target = "jmh-six-render-" + str(index)
        generate(
            name = target,
            tool = tool,
            args = ["render"] + decision + [
                "--color", "$(location :b19-color)",
                "--lane", str(lane),
                "--frame", "$(location :b21-frame-" + str(index) + "-exr)", digest, cohort,
            ],
            outputs = {"data": "replay.json"},
        )
        replays += ["--replay", "$(location :" + target + ")"]
    generate(
        name = "jmh-six-inventory",
        tool = tool,
        args = ["finalize"] + decision + replays,
        outputs = {"key": "key.json", "summary": "summary.json", "cases": "cases.json"},
    )
    key = "$(location :jmh-six-inventory[key])"
    generate(
        name = "jmh-six-review",
        tool = tool,
        args = ["package", "--key", key, "--template", template] + replays,
        outputs = {},
    )
    scores = native.glob(["scores/JMh-Shadows-006-scores.json"])
    if scores:
        native.export_file(name = "jmh-six-scores", src = scores[0], mode = "reference")
        generate(
            name = "jmh-six-votes",
            tool = tool,
            args = ["report", "--key", key, "--scores", "$(location :jmh-six-scores)"],
            outputs = {"analysis": "analysis.json", "judgments": "judgments.json"},
        )
    env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}
    native.python_test(
        name = "jmh_six_review_tests",
        srcs = ["tests/jmh_six_review_test.py"],
        base_module = "",
        env = env | {"JMH_TEMPLATE": template},
        deps = [":jmh_six_review"],
    )
    native.python_test(
        name = "jmh-six-packet-tests",
        srcs = ["tests/jmh_six_review_test.py"],
        base_module = "",
        env = env | {"JMH_REVIEW": "$(location :jmh-six-review)", "JMH_KEY": key},
        deps = [":jmh_six_review"],
    )
    native.python_test(
        name = "jmh-six-gesture-tests",
        srcs = ["tests/jmh_six_gesture_test.py"],
        base_module = "",
        env = browser | {"STUDY": "$(location :pg01-jmh-six[html])"},
    )
    native.test_suite(
        name = "jmh-six-review-tests",
        tests = [
            ":jmh_six_review_tests",
            ":jmh_trio_blind_tests",
            ":jmh_trio_browser_tests",
            ":jmh_trio_scenes_tests",
        ],
    )
