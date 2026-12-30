"""Matched single-side judgments and an anonymous comparison for the third JMh round."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":b22_weights.bzl", "b22_reserve")
load(":review.bzl", "review_runner")

_ENV = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}

def _test(name, module, env):
    native.python_test(
        name = name,
        srcs = ["tests/" + module + "_test.py"],
        base_module = "",
        env = _ENV | env,
        deps = [":jmh_trio_scenes" if module == "jmh_trio_scenes" else ":jmh_trio_blind"],
    )

def trio_review(browser, decision):
    review_runner("jmh_trio_blind", [":jmh_joint_blind"])
    review_runner("jmh_trio_scenes", [":jmh_trio_model", ":jmh_trio_blind", ":jmh_joint_float"])
    native.export_file(name = "jmh-trio-review-template", src = "src/jmh_trio_review/index.html")
    template = "$(location :jmh-trio-review-template)"
    source = ["--decision", decision, "--color", "$(location :b19-color)"]
    examples = source + ["--examples"]
    replays = []
    for lane, (index, name, digest, cohort, _) in enumerate(b22_reserve()):
        target = "jmh-trio-render-" + str(index)
        frame = ["--frame", "$(location :b21-frame-" + str(index) + "-exr)", digest, cohort]
        # One source from each camera cohort. These downsized previews do not select pairs.
        if name in ("ACES_OT_VWG_SampleFrames.0053.exr", "SRIC_arri_alexa35.01033.exr"):
            examples += frame
        generate(
            name = target,
            tool = ":jmh_trio_scenes_runner",
            args = source + frame + ["--lane", str(lane)],
            outputs = {"data": "replay.json"},
        )
        replays += ["--replay", "$(location :" + target + ")"]
    generate(
        name = "jmh-trio-examples",
        tool = ":jmh_trio_scenes_runner",
        args = examples,
        outputs = {"data": "examples.json"},
    )
    generate(
        name = "jmh-trio-inventory",
        tool = ":jmh_trio_blind_runner",
        args = ["finalize", "--decision", decision] + replays,
        outputs = {"key": "key.json", "summary": "summary.json", "cases": "cases.json"},
    )
    key = "$(location :jmh-trio-inventory[key])"
    generate(
        name = "jmh-trio-review",
        tool = ":jmh_trio_blind_runner",
        args = ["package", "--key", key, "--template", template] + replays,
        outputs = {},
    )
    scores = native.glob(["scores/JMh-Shadows-003-scores.json"])
    if scores:
        native.export_file(name = "jmh-trio-scores", src = scores[0], mode = "reference")
        generate(
            name = "jmh-trio-report",
            tool = ":jmh_trio_blind_runner",
            args = ["report", "--key", key, "--scores", "$(location :jmh-trio-scores)"],
            outputs = {"analysis": "analysis.json", "judgments": "judgments.json"},
        )
    _test("jmh-trio-packet-tests", "jmh_trio_blind", {
        "JMH_REVIEW": "$(location :jmh-trio-review)",
        "JMH_KEY": key,
    })
    _test("jmh_trio_scenes_tests", "jmh_trio_scenes", {"JMH_COLOR": "$(location :b19-color)"})
    _test("jmh_trio_blind_tests", "jmh_trio_blind", {})
    _test("jmh_trio_browser_tests", "jmh_trio_browser", browser | {"JMH_TEMPLATE": template})
    native.test_suite(
        name = "jmh-trio-review-tests",
        tests = [":jmh_trio_blind_tests", ":jmh_trio_browser_tests", ":jmh_trio_scenes_tests"],
    )
