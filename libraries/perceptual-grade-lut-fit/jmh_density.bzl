"""Warp Density response matching and anonymous photographic review."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")
load(":b22_weights.bzl", "b22_reserve")
load(":review.bzl", "review_runner")

_ENV = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}
_CALIBRATION = ["--calibration", "$(location :jmh-density-calibration[data])"]
_VARIANTS = ("current", "linear", "quadratic", "combined")

def _job(name, module, args, outputs = {"data": "result.json"}):
    generate(name = name, tool = ":" + module + "_runner", args = args, outputs = outputs)
    return "$(location :" + name + ")"

def jmh_density(chart, validation, browser):
    native.python_library(
        name = "jmh_density",
        srcs = {"jmh_density.py": "src/jmh_density.py"},
        base_module = "color_tools.perceptual_grade_lut_fit",
        deps = [":pg01_reference", ":pg012_reference"],
    )
    review_runner("jmh_density_calibrate", [":jmh_density", ":pg012_fit"])
    review_runner("jmh_density_report", [])
    native.python_test(
        name = "jmh_density_tests",
        srcs = ["tests/jmh_density_test.py"],
        base_module = "",
        env = _ENV,
        deps = [":jmh_density_calibrate", ":jmh_density_report"],
    )
    base = ["--chart", "$(location " + chart + ")", "--profile", "$(location :current_profile)"]
    _job("jmh-density-calibration", "jmh_density_calibrate", base)

    _review(_scenes(), browser)
    _coefficient_audit(chart, validation)

def _coefficient_audit(chart, validation):
    review_runner("pg013_density", [":jmh_density_calibrate", ":jmh_density_scenes", ":pg012_chart"])
    rows = []
    for source, count in [(chart, 1), (validation, 4)]:
        for half in range(2):
            for part in range(count):
                rows.append([
                    "--chart", "$(location " + source + ")", "--profile", "$(location :current_profile)",
                    "--half", str(half), "--parts", str(count), "--part", str(part),
                ])
    for index, _, digest, cohort, _ in b22_reserve():
        rows.append([
            "--frame", str(index), "$(location :b21-frame-" + str(index) + "-exr)", digest, cohort,
            "--color", "$(location :b19-color)",
            "--opendrt", "$(exe //libraries/perceptual-grade-lut-fit/b19_opendrt:host)",
        ])
    shards = []
    for lane, inputs in enumerate(rows):
        name = "pg013-density-sweep-" + str(lane)
        _job(name, "pg013_density", _CALIBRATION + ["--lane", str(lane)] + inputs, {"data": "sweep.npz"})
        shards += ["--shard", "$(location :" + name + "[data])"]
    review_runner("pg013_density_report", [":b22_weights"])
    _job("pg013-density-audit", "pg013_density_report", _CALIBRATION + shards,
         {"summary": "summary.md", "report": "report.json"})
    native.python_test(
        name = "pg013_density_tests",
        srcs = ["tests/pg013_density_test.py"],
        base_module = "",
        env = _ENV | {"AUDIT": "$(location :pg013-density-audit[report])"},
        deps = [":pg013_density", ":pg013_density_report", ":pg013_reference"],
    )

def jmh_density_refits(targets, base, chart, validation):
    review_runner("jmh_density_fit", [":jmh_density", ":pg011_shadows_fit", ":pg012_fit"])
    records = {}
    for j, variant in enumerate(_VARIANTS):
        for i, (grade, mode) in enumerate(targets):
            name = "jmh-density-" + variant + "-" + grade
            _job(name, "jmh_density_fit", base + _CALIBRATION + [
                "--grade", "$(location :control-grade-shadow-" + grade + ")",
                "--validation", "$(location " + validation + ")",
                "--validation-grade", "$(location :b22-validation-" + grade + ")",
                "--mode", mode, "--lane", str(9 * j + i), "--variant", variant,
            ])
            records[variant + "/" + grade + ".json"] = ":" + name + "[data]"
    source_tree(name = "jmh-density-fits", srcs = records)
    _budget(base, validation)
    _precision(chart, validation)
    _job("jmh-density-report", "jmh_density_report", _CALIBRATION + [
        "--fits", "$(location :jmh-density-fits)", "--precision", "$(location :jmh-density-precision)",
        "--budget", "$(location :jmh-density-budget)",
    ], {"summary": "summary.md", "report": "report.json"})

def _budget(base, validation):
    review_runner("jmh_density_budget", [":jmh_density_fit"])
    records = {}
    for i, variant in enumerate(_VARIANTS):
        name = "jmh-density-budget-" + variant
        _job(name, "jmh_density_budget", base + _CALIBRATION + [
            "--fits", "$(location :jmh-density-fits)", "--grades", "$(location :jmh-primary-grades)",
            "--validation", "$(location " + validation + ")", "--validation-grades", "$(location :jmh-validation-grades)",
            "--lane", str(i), "--variant", variant,
        ])
        records[variant + ".json"] = ":" + name + "[data]"
    source_tree(name = "jmh-density-budget", srcs = records)

def _scenes():
    review_runner("jmh_density_scenes", [":jmh_density", ":jmh_control_scenes", ":review_render"])
    previews, replays, manifests = [], [], {}
    for i, frame in enumerate(b22_reserve()):
        index, _, digest, cohort, _title = frame
        args = _CALIBRATION + [
            "--lane", str(i), "--color", "$(location :b19-color)",
            "--opendrt", "$(exe //libraries/perceptual-grade-lut-fit/b19_opendrt:host)",
            "--frame", str(index), "$(location :b21-frame-" + str(index) + "-exr)", digest, cohort,
        ]
        name = "jmh-density-scene-" + str(i)
        _job(name, "jmh_density_scenes", ["preview"] + args)
        previews += ["--shard", "$(location :" + name + "[data])"]
        replay = name + "-native"
        replays += ["--replay", _job(replay, "jmh_density_scenes", ["replay"] + args + [
            "--selection", "$(location :jmh-density-selection[data])",
        ])]
        manifests[str(i) + ".json"] = ":" + replay + "[data]"
    _job("jmh-density-selection", "jmh_density_scenes", ["select"] + previews)
    source_tree(name = "jmh-density-replays", srcs = manifests)
    return replays

def _precision(chart, validation):
    review_runner("jmh_density_precision", [":jmh_density", ":pg012_fit"])
    records = {}
    for i, variant in enumerate(_VARIANTS):
        name = "jmh-density-precision-" + variant
        _job(name, "jmh_density_precision", _CALIBRATION + [
            "--fits", "$(location :jmh-density-fits)",
            "--profile", "$(location :current_profile)",
            "--chart", "$(location " + chart + ")", "--validation", "$(location " + validation + ")",
            "--lane", str(i), "--variant", variant,
        ])
        records[variant + ".json"] = ":" + name + "[data]"
    source_tree(name = "jmh-density-precision", srcs = records)

def _review(replays, browser):
    review_runner("jmh_density_review", [":jmh_density_scenes", ":jmh_blind"])
    _job("jmh-density-inventory", "jmh_density_review", [
        "finalize", "--selection", "$(location :jmh-density-selection[data])",
    ] + replays, {"key": "key.json", "summary": "summary.json"})
    key = "$(location :jmh-density-inventory[key])"
    review = _job("jmh-density-review", "jmh_density_review", [
        "package", "--key", key, "--static", "$(location :jmh-toe-template)",
    ] + replays, {"html": "index.html"})
    packet = {"JMH_REVIEW": review, "JMH_KEY": key}
    native.python_test(
        name = "jmh_density_review_tests",
        srcs = ["tests/jmh_density_review_test.py"],
        base_module = "",
        env = _ENV | packet,
        deps = [":jmh_density_review"],
    )
    native.python_test(
        name = "jmh_density_browser_tests",
        srcs = ["tests/jmh_blind_browser_test.py"],
        base_module = "",
        env = browser | packet,
    )
    native.test_suite(
        name = "jmh-density-tests",
        tests = [":jmh_density_tests", ":jmh_density_review_tests", ":jmh_density_browser_tests"],
    )
    scores = native.glob(["scores/JMh-Density-001-scores.json"])
    if scores:
        native.export_file(name = "jmh-density-scores", src = scores[0], mode = "reference")
        _job("jmh-density-votes", "jmh_density_review", [
            "analyze", "--key", key, "--scores", "$(location :jmh-density-scores)",
        ], {"analysis": "analysis.json", "judgments": "judgments.json"})
