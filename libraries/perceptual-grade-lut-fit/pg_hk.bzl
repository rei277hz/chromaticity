"""Three-way blind studies using the existing pinned photographs."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":review.bzl", "review_runner")

_ENV = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}

def pg_hk(corpus, browser):
    native.python_library(
        name = "pg_hk",
        base_module = "color_tools.perceptual_grade_lut_fit",
        srcs = {name + ".py": "src/" + name + ".py" for name in ["pg_hk", "pg_hk_edits"]},
        deps = [":pg012_tone", ":jmh_density", ":pg012_reference"],
    )
    native.python_library(
        name = "pg013_toning",
        base_module = "color_tools.perceptual_grade_lut_fit",
        srcs = {"pg013_toning.py": "src/pg013_toning.py"},
        deps = [":pg013_reference"],
    )
    review_runner("pg_hk_select", [":pg_hk", ":pg013_toning", ":b22_weights", "//third_party/lut-fit:scipy"])
    review_runner("pg_hk_frames", [":pg_hk_select", ":b22_weights", ":jmh_density_scenes"])
    native.python_test(
        name = "pg_hk_tests",
        srcs = ["tests/pg_hk_test.py"],
        base_module = "",
        env = _ENV,
        deps = [":pg_hk", "//libraries/color-core:runtime"],
    )
    review_runner("pg_hk_review", [":pg_hk_select", ":jmh_blind"])
    review_runner("pg_hk_report", [":pg_hk_select", ":jmh_blind"])
    native.python_test(
        name = "pg013_toning_tests",
        srcs = ["tests/pg013_toning_test.py"],
        base_module = "",
        env = _ENV,
        deps = [":pg013_toning"],
    )
    _study(corpus, browser, "pg-hk", "PG-HK-001")
    _study(corpus, browser, "pg013-toning", "PG-Toning-001")

def _study(corpus, browser, prefix, label):
    module = prefix.replace("-", "_")
    study = ["--study", label]
    photos = sorted(corpus.sources)
    previews, replays = [], []
    for i in range(20):
        name = prefix + "-scenes-" + str(i)
        args = study + [
            "--lane", str(i),
            "--opendrt", "$(exe //libraries/perceptual-grade-lut-fit/b19_opendrt:host)",
            "--color", "$(location :b19-color)",
        ]
        for source in photos[i::20]:
            args += ["--frame", "$(location " + corpus.sources[source] + ")"]
        generate(
            name = name,
            tool = ":pg_hk_frames_runner",
            args = args,
            outputs = {"data": "result.json"},
        )
        previews += ["--shard", "$(location :" + name + "[data])"]
        generate(
            name = name + "-native",
            tool = ":pg_hk_frames_runner",
            args = args + ["--selection", "$(location :" + prefix + "-selection[data])"],
            outputs = {"data": "result.json"},
        )
        replays += ["--shard", "$(location :" + name + "-native)"]
    generate(
        name = prefix + "-selection",
        tool = ":pg_hk_select_runner",
        args = study + previews,
        outputs = {"data": "result.json"},
    )
    generate(
        name = prefix + "-inventory",
        tool = ":pg_hk_review_runner",
        args = study + ["inventory", "--selection", "$(location :" + prefix + "-selection[data])"] + replays,
        outputs = {"key": "key.json", "measurements": "measurements.json", "summary": "summary.json"},
    )
    key = "$(location :" + prefix + "-inventory[key])"
    generate(
        name = prefix + "-review",
        tool = ":pg_hk_review_runner",
        args = study + ["package", "--key", key, "--static", "$(location :jmh-toe-template)"] + replays,
        outputs = {"html": "index.html"},
    )
    packet = {"JMH_REVIEW": "$(location :" + prefix + "-review)", "JMH_KEY": key}
    native.python_test(
        name = module + "_browser_tests",
        srcs = ["tests/jmh_blind_browser_test.py"],
        base_module = "",
        env = browser | packet,
    )
    measurements = "$(location :" + prefix + "-inventory[measurements])"
    if prefix == "pg-hk":
        generate(
            name = prefix + "-diagnostics",
            tool = ":pg_hk_report_runner",
            args = ["--key", key, "--measurements", measurements, "--review", packet["JMH_REVIEW"]],
            outputs = {"examples": "examples.md"},
        )
    scores = native.glob(["scores/" + label + "-scores.json"])
    if scores:
        native.export_file(name = prefix + "-scores", src = scores[0], mode = "reference")
        generate(
            name = prefix + "-votes",
            tool = ":pg_hk_report_runner",
            args = ["--key", key, "--scores", "$(location :" + prefix + "-scores)"],
            outputs = {"analysis": "analysis.json", "judgments": "judgments.json", "summary": "summary.md"},
        )
    native.python_test(
        name = module + "_review_tests",
        srcs = ["tests/pg_hk_review_test.py"],
        base_module = "",
        env = _ENV | packet | {
            "HK_EVIDENCE": measurements,
            "HK_ICC": "$(location :b19-color)/icc/srgb_rec709_display.icc",
        },
        deps = [":pg_hk_review", ":pg_hk_report"],
    )
    native.test_suite(
        name = prefix + "-tests",
        tests = [":" + module + suffix for suffix in ["_tests", "_review_tests", "_browser_tests"]],
    )
