"""Matched Tone reviews across charts and within JMh."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":b22_weights.bzl", "b22_reserve")
load(":review.bzl", "review_runner")

_MODEL = ["--model", "$(location :pg012-modcam16-rounded)"]
_ENV = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}

def _job(name, args):
    generate(
        name = name,
        tool = ":pg012_tone_scenes_runner",
        args = args,
        outputs = {"data": "result.json"},
    )
    return "$(location :" + name + "[data])"

def pg012_tone(browser):
    native.python_library(
        name = "pg012_tone",
        srcs = {"pg012_tone.py": "src/pg012_tone.py"},
        base_module = "color_tools.perceptual_grade_lut_fit",
        deps = [":pg012_chart"],
    )
    review_runner("pg012_tone_scenes", [":pg012_tone", ":jmh_density_scenes"])
    _job("pg012-tone-audit", ["audit"] + _MODEL)
    _job("pg012-tone-hk-audit", ["audit", "--hk"] + _MODEL)
    previous = "$(location :pg012-tone-inventory[key])"
    previews, replays, followups = [], [], []
    for i, frame in enumerate(b22_reserve()):
        index, _, digest, cohort, _title = frame
        args = _MODEL + [
            "--lane", str(i), "--color", "$(location :b19-color)",
            "--opendrt", "$(exe //libraries/perceptual-grade-lut-fit/b19_opendrt:host)",
            "--frame", str(index), "$(location :b21-frame-" + str(index) + "-exr)", digest, cohort,
        ]
        name = "pg012-tone-scene-" + str(i)
        previews += ["--shard", _job(name, ["preview"] + args)]
        _job(name + "-native", ["replay"] + args + ["--selection", "$(location :pg012-tone-selection[data])"])
        replays += ["--replay", "$(location :" + name + "-native)"]
        _job(name + "-hk", ["replay", "--hk"] + args + [
            "--selection", previous, "--previous", "$(location :" + name + "-native)",
        ])
        followups += ["--replay", "$(location :" + name + "-hk)"]
    _job("pg012-tone-selection", ["select"] + previews)
    native.python_test(
        name = "pg012_tone_tests",
        srcs = ["tests/pg012_tone_test.py"],
        base_module = "",
        env = _ENV | {"MODEL": "$(location :pg012-modcam16-rounded)"},
        deps = [":pg012_tone"],
    )
    review_runner("pg012_tone_review", [":pg012_tone_scenes", ":jmh_blind"])
    _review(browser, "pg012-tone", "PG-Tone-001", replays, "$(location :pg012-tone-selection[data])")
    _review(browser, "pg012-tone-hk", "PG-Tone-002", followups, previous, hk = True)

def _review(browser, prefix, label, replays, selection, hk = False):
    runner = ":pg012_tone_review_runner"
    flag = ["--hk"] if hk else []
    module = prefix.replace("-", "_")
    generate(
        name = prefix + "-inventory",
        tool = runner,
        args = [
            "finalize",
            "--selection", selection,
            "--audit", "$(location :" + prefix + "-audit[data])",
        ] + flag + replays,
        outputs = {"key": "key.json", "summary": "summary.json"},
    )
    key = "$(location :" + prefix + "-inventory[key])"
    generate(
        name = prefix + "-review",
        tool = runner,
        args = ["package", "--key", key, "--static", "$(location :jmh-toe-template)"] + flag + replays,
        outputs = {"html": "index.html"},
    )
    packet = {"JMH_REVIEW": "$(location :" + prefix + "-review)", "JMH_KEY": key}
    if hk:
        packet["PREVIOUS_TONE_KEY"] = selection
    native.python_test(
        name = module + "_review_tests",
        srcs = ["tests/pg012_tone_review_test.py"],
        base_module = "",
        env = _ENV | packet,
        deps = [":pg012_tone_review"],
    )
    native.python_test(
        name = module + "_browser_tests",
        srcs = ["tests/jmh_blind_browser_test.py"],
        base_module = "",
        env = browser | packet,
    )
    native.test_suite(
        name = prefix + "-tests",
        tests = [":pg012_tone_tests", ":" + module + "_review_tests", ":" + module + "_browser_tests"],
    )
    scores = native.glob(["scores/" + label + "-scores.json"])
    if scores:
        native.export_file(name = prefix + "-scores", src = scores[0], mode = "reference")
        generate(
            name = prefix + "-votes",
            tool = runner,
            args = ["analyze", "--key", key, "--scores", "$(location :" + prefix + "-scores)"] + flag,
            outputs = {"analysis": "analysis.json", "judgments": "judgments.json"},
        )
