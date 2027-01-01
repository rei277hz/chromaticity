"""Frozen JMh reparameterization, independent confirmation and anonymous Toe review."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":b22_weights.bzl", "b22_reserve")
load(":review.bzl", "review_runner")

_ENV = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}

def _test(module, env = {}, suffix = ""):
    native.python_test(
        name = module + suffix + "_tests",
        srcs = ["tests/" + module + "_test.py"],
        base_module = "",
        env = _ENV | env,
        deps = [] if module.endswith("_browser") else [":" + module],
    )

def _job(name, module, args, outputs = {}):
    generate(name = name, tool = ":" + module + "_runner", args = args, outputs = outputs)
    return "$(location :" + name + ")"

def jmh_review_tools():
    native.python_library(
        name = "jmh_controls",
        srcs = {"jmh_controls.py": "src/jmh_controls.py"},
        base_module = "color_tools.perceptual_grade_lut_fit",
        deps = [":jmh_shadow"],
    )
    review_runner("jmh_control_scenes", [":jmh_scenes", ":jmh_controls", ":b20_short"])
    review_runner("jmh_blind", [":b21_selection", ":b20_short", ":b21_render", "//third_party:pillow"])
    native.export_file(name = "jmh-toe-template", src = "src/jmh_blind_review/index.html")

def jmh_controls(common, validation, browser):
    _test("jmh_controls")
    review_runner("jmh_control_study", [":jmh_controls", ":jmh_probes", ":jmh_frozen", ":ok_pair"])
    _test("jmh_control_study")
    source = common + ["--primary-grades", "$(location :jmh-primary-grades)"]
    _job("jmh-controls-decision", "jmh_control_study", source, {"data": "result.json"})
    decision = ["--decision", "$(location :jmh-controls-decision[data])"]
    _job("jmh-controls-check", "jmh_control_study", source + decision + [
        "--validation", "$(location " + validation + ")", "--validation-grades", "$(location :jmh-validation-grades)",
    ], {"data": "result.json"})

    _test("jmh_control_scenes")
    shards, replays = [], []
    frames = b22_reserve()
    for i in range(6):
        args = decision + ["--lane", str(i), "--color", "$(location :b19-color)"]
        for index, _, digest, cohort, title in frames[i::6]:
            args += ["--frame", str(index), "$(location :b21-frame-" + str(index) + "-exr)", digest, cohort, title]
        shards += ["--shard", _job("jmh-controls-scene-" + str(i), "jmh_control_scenes", args)]
        replays += ["--replay", _job("jmh-controls-render-" + str(i), "jmh_control_scenes", args + [
            "--selection", "$(location :jmh-toe-selection[data])",
        ])]
    scenes = _job("jmh-controls-scenes", "jmh_control_scenes", decision + shards, {"data": "scenes.json"})
    review_runner("jmh_control_report", [":jmh_control_study"])
    native.export_file(name = "jmh-controls-template", src = "src/jmh_control_report.html")
    native.export_file(name = "jmh-curve-js", src = "src/jmh_control_curve.js")
    study = _job("pg01-jmh-shadow-controls", "jmh_control_report", decision + [
        "--check", "$(location :jmh-controls-check[data])", "--scenes", scenes,
        "--template", "$(location :jmh-controls-template)", "--script", "$(location :jmh-curve-js)",
    ], {"html": "index.html", "report": "report.json", "summary": "summary.md"})
    _test("jmh_control_report", browser | {"STUDY": study})

    _job("jmh-toe-selection", "jmh_blind", [
        "select", "--scenes", "$(location :jmh-controls-scenes[data])",
    ], {"data": "selection.json"})
    _job("jmh-toe-inventory", "jmh_blind", [
        "finalize", "--selection", "$(location :jmh-toe-selection[data])",
    ] + replays, {"key": "key.json", "summary": "summary.json"})
    key = "$(location :jmh-toe-inventory[key])"
    review = _job("jmh-toe-review", "jmh_blind", [
        "package", "--key", key, "--static", "$(location :jmh-toe-template)",
    ] + replays, {"html": "index.html"})
    packet = {"JMH_REVIEW": review, "JMH_KEY": key}
    _test("jmh_blind")
    _test("jmh_blind", packet, "_packet")
    _test("jmh_blind_browser", browser | packet)
    review_runner("jmh_toe_response", [":jmh_control_study", ":jmh_blind"])
    _test("jmh_toe_response")
    scores = native.glob(["scores/JMh-Toe-001-scores.json"])
    if scores:
        native.export_file(name = "jmh-toe-scores", src = scores[0], mode = "reference")
        _job("jmh-toe-report", "jmh_blind", [
            "report", "--key", key, "--scores", "$(location :jmh-toe-scores)",
        ], {"analysis": "analysis.json", "judgments": "judgments.json"})
        _job("jmh-toe-response", "jmh_toe_response", decision + [
            "--judgments", "$(location :jmh-toe-report[judgments])", "--site", review,
        ], {"data": "response.json"})
    native.test_suite(
        name = "jmh-controls-tests",
        tests = [":" + name + "_tests" for name in [
            "jmh_controls", "jmh_control_study", "jmh_control_scenes", "jmh_control_report",
            "jmh_blind", "jmh_blind_packet", "jmh_blind_browser", "jmh_toe_response",
        ]],
    )
    _joint(source, validation, browser, frames)

def _joint(source, validation, browser, frames):
    """Keep the scored 001 graph and the new elimination experiment independent."""
    native.python_library(
        name = "jmh_joint",
        srcs = {"jmh_joint.py": "src/jmh_joint.py"},
        base_module = "color_tools.perceptual_grade_lut_fit",
        deps = [":jmh_controls"],
    )
    _test("jmh_joint")
    review_runner("jmh_joint_study", [":jmh_joint", ":jmh_control_study"])
    _test("jmh_joint_study")
    _job("jmh-joint-decision", "jmh_joint_study", source, {"data": "result.json"})
    decision = ["--decision", "$(location :jmh-joint-decision[data])"]
    _job("jmh-joint-check", "jmh_joint_study", source + decision + [
        "--validation", "$(location " + validation + ")", "--validation-grades", "$(location :jmh-validation-grades)",
    ], {"data": "result.json"})
    check = ["--check", "$(location :jmh-joint-check[data])"]
    native.python_library(
        name = "jmh_joint_evidence",
        srcs = {"jmh_joint_evidence.py": "src/jmh_joint_evidence.py"},
        base_module = "color_tools.perceptual_grade_lut_fit",
        deps = [":jmh_blind", ":b20_short", ":b21_render", "//third_party:pillow"],
    )
    review_runner("jmh_joint_blind", [":jmh_joint_evidence", ":b21_selection"])
    review_runner("jmh_joint_scenes", [":jmh_joint", ":jmh_joint_evidence", ":jmh_control_scenes"])
    review_runner("jmh_joint_float", [":jmh_joint_scenes"])
    _test("jmh_joint_scenes")
    shards, replays, floats = [], [], []
    for i, (index, _, digest, cohort, title) in enumerate(frames):
        args = decision + [
            "--lane", str(i), "--color", "$(location :b19-color)",
            "--frame", str(index), "$(location :b21-frame-" + str(index) + "-exr)", digest, cohort, title,
        ]
        part = _job("jmh-joint-render-" + str(i), "jmh_joint_scenes", args, {"data": "scenes.json"})
        measurements = "$(location :jmh-joint-render-" + str(i) + "[data])"
        shards += ["--shard", measurements]
        replays += ["--replay", part]
        _job("jmh-joint-float-" + str(i), "jmh_joint_float", [
            "--lane", str(i), "--scenes", measurements,
            "--frame", "$(location :b21-frame-" + str(index) + "-exr)", digest, cohort,
        ], {"data": "result.json"})
        floats += ["--float-check", "$(location :jmh-joint-float-" + str(i) + "[data])"]
    _job("jmh-joint-scenes", "jmh_joint_scenes", decision + shards, {"data": "scenes.json"})
    scenes = ["--scenes", "$(location :jmh-joint-scenes[data])"]
    review_runner("jmh_joint_diagnostics", [":jmh_joint_study", ":jmh_joint_scenes", ":jmh_joint_float"])
    diagnostic = source + scenes + [
        "--validation", "$(location " + validation + ")", "--validation-grades", "$(location :jmh-validation-grades)",
    ]
    for index, _, digest, cohort, _ in frames:
        diagnostic += ["--frame", "$(location :b21-frame-" + str(index) + "-exr)", digest, cohort]
    _job("jmh-joint-diagnostics", "jmh_joint_diagnostics", diagnostic, {"data": "result.json"})
    _test("jmh_joint_diagnostics", {
        "DIAGNOSTIC": "$(location :jmh-joint-diagnostics[data])",
        "CHECK": "$(location :jmh-joint-check[data])",
        "SCENES": "$(location :jmh-joint-scenes[data])",
    })
    review_runner("jmh_joint_report", [":jmh_joint", ":jmh_control_study"])
    native.export_file(name = "jmh-joint-template", src = "src/jmh_joint_report.html")
    native.export_file(name = "jmh-joint-js", src = "src/jmh_joint_curve.js")
    study = _job("pg01-jmh-joint-controls", "jmh_joint_report", decision + check + scenes + [
        "--inventory", "$(location :jmh-joint-inventory[summary])",
        "--template", "$(location :jmh-joint-template)", "--script", "$(location :jmh-joint-js)",
    ], {"html": "index.html", "report": "report.json", "summary": "summary.md"})
    _test("jmh_joint_report", browser | {"STUDY": study})
    _job("jmh-joint-inventory", "jmh_joint_blind", ["finalize"] + scenes + check + replays + floats, {
        "key": "key.json", "summary": "summary.json", "floating": "floating.json",
    })
    key = "$(location :jmh-joint-inventory[key])"
    native.export_file(name = "jmh-joint-review-template", src = "src/jmh_joint_review/index.html")
    review = _job("jmh-joint-review", "jmh_joint_blind", [
        "package", "--key", key, "--static", "$(location :jmh-joint-review-template)",
    ] + replays, {"html": "index.html"})
    packet = {"JMH_REVIEW": review, "JMH_KEY": key}
    _test("jmh_joint_blind")
    _test("jmh_joint_blind", packet, "_packet")
    _test("jmh_joint_browser", browser | packet)
    scores = native.glob(["scores/JMh-Toe-002-scores.json"])
    if scores:
        native.export_file(name = "jmh-joint-scores", src = scores[0], mode = "reference")
        _job("jmh-joint-report", "jmh_joint_blind", [
            "report", "--key", key, "--scores", "$(location :jmh-joint-scores)",
        ], {"analysis": "analysis.json", "judgments": "judgments.json"})
    native.test_suite(
        name = "jmh-joint-tests",
        tests = [":" + name + "_tests" for name in [
            "jmh_joint", "jmh_joint_study", "jmh_joint_scenes", "jmh_joint_report", "jmh_joint_diagnostics",
            "jmh_joint_blind", "jmh_joint_blind_packet", "jmh_joint_browser",
        ]],
    )
