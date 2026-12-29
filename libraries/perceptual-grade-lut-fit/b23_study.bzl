"""B23 compares shoulder softness within each photograph in two blind rounds."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":b20_study.bzl", "review_archives")
load(":review.bzl", "review_browser_test", "review_runner")

_FIT = "//libraries/perceptual-grade-lut-fit"
_HOST = _FIT + "/b23_grade:host"
_OPENDRT = _FIT + "/b19_opendrt:host"

def b23_study(corpus, scores):
    review_runner("b23_render", [":b21_render", ":review_render", ":b20_render", ":b20_short", "//third_party:numpy", "//third_party:pillow"])
    recipes, replays, matches = [], [], []
    for i, source in enumerate(sorted(corpus.sources)):
        name = "b23-frame-" + str(i + 1)
        args = [
            "--source", "$(location " + corpus.sources[source] + ")",
            "--cohort", corpus.frames[source]["cohort"],
            "--host", "$(exe " + _HOST + ")",
            "--opendrt", "$(exe " + _OPENDRT + ")",
            "--color", "$(location :b19-color)",
        ]
        generate(
            name = name,
            args = args,
            outputs = {"recipe": "recipe.json"},
            tool = ":b23_render_runner",
        )
        recipes.extend(["--recipe", "$(location :" + name + "[recipe])"])
        generate(
            name = name + "-replay",
            args = args + ["--selection", "$(location :b23-inventory[selection])"],
            outputs = {},
            tool = ":b23_render_runner",
        )
        replays.extend(["--replay", "$(location :" + name + "-replay)"])
        if scores:
            generate(
                name = name + "-match",
                args = args + ["--requests", "$(location :b23-preferences[requests])"],
                outputs = {},
                tool = ":b23_followup_runner",
            )
            matches.append("$(location :" + name + "-match)")

    native.python_library(
        name = "b23_match",
        srcs = {"b23_match.py": "src/b23_match.py"},
        base_module = "color_tools.perceptual_grade_lut_fit",
        deps = [":b23_render", ":review_render", ":b20_short", ":b22_spec", "//third_party:numpy", "//third_party/lut-fit:scipy"],
    )
    review_runner("b23_followup", [":b23_render", ":b23_match"])
    test_env = {
        "OPENBLAS_NUM_THREADS": "1",
        "B23_HOST": "$(exe " + _HOST + ")",
        "B23_OPENDRT": "$(exe " + _OPENDRT + ")",
        "B23_COLOR": "$(location :b19-color)",
    }
    native.python_test(
        name = "b23-match-tests",
        srcs = ["tests/b23_match_test.py"],
        base_module = "",
        env = test_env,
        deps = [":b23_match"],
    )

    review_runner("b23_pack", [":b20_pack", ":b21_selection", ":b21_pack", "//third_party/lut-fit:scipy"])
    generate(
        name = "b23-inventory",
        args = [
            "screen",
            "--corpus", "$(location :b22-corpus)",
            "--grade", "$(location //libraries/perceptual-grade-lut-fit/dctl:b23_reference[en])",
            "--opendrt", "$(location " + _FIT + "/b19_opendrt:source)",
        ] + recipes + [arg for name in corpus.additions for arg in ("--fresh", name)],
        outputs = {"inventory": "inventory.json", "selection": "selection.json", "summary": "summary.json"},
        tool = ":b23_pack_runner",
    )
    _packet(1, ":b23-inventory[selection]", replays)
    native.python_test(
        name = "b23-packet-tests",
        srcs = ["tests/b23_packet_test.py"],
        base_module = "",
        env = test_env | {
            "B23_POOL": "$(location :b23-inventory[inventory])",
            "B23_SELECTION": "$(location :b23-inventory[selection])",
            "B23_SUMMARY": "$(location :b23-inventory[summary])",
            "B23_REVIEW": "$(location :b23-review)",
            "B23_STATIC": "$(location :b20-static)",
            "B23_SCENE": "$(location " + corpus.sources["ACES_OT_VWG_SampleFrames.0029.exr"] + ")",
        },
        deps = [":b23_pack", ":b23_followup", "//third_party:pillow"],
    )
    native.test_suite(
        name = "b23-tests",
        tests = [
            _FIT + "/b23_grade:tests", ":b23-match-tests", ":b23-packet-tests",
            ":b23-browser-tests", ":review-render-tests",
        ],
    )
    if scores:
        _followup(scores, matches)

def _followup(scores, matches):
    for i, path in enumerate(scores):
        if i > 1 or path != "scores/B23-round-00" + str(i + 1) + "-scores.json":
            fail("Expected B23 score sheets in round order, starting with 001")
        native.export_file(name = "b23-scores-" + str(i + 1), src = path, mode = "reference")
    generate(
        name = "b23-preferences",
        args = [
            "resolve", "--selection", "$(location :b23-inventory[selection])",
            "--scores", "$(location :b23-scores-1)",
        ],
        outputs = {"requests": "requests.json", "judgments": "judgments.json"},
        tool = ":b23_pack_runner",
    )
    generate(
        name = "b23-round-002",
        args = [
            "match", "--inventory", "$(location :b23-inventory[inventory])",
            "--requests", "$(location :b23-preferences[requests])",
        ] + [arg for path in matches for arg in ("--recipe", path)],
        outputs = {"selection": "selection.json", "fits": "fits.json"},
        tool = ":b23_pack_runner",
    )
    _packet(2, ":b23-round-002[selection]", [arg for path in matches for arg in ("--replay", path)])
    generate(
        name = "b23-report",
        args = [
            "report", "--judgments", "$(location :b23-preferences[judgments])",
            "--selection", "$(location :b23-round-002[selection])",
            "--fits", "$(location :b23-round-002[fits])",
        ] + (["--scores", "$(location :b23-scores-2)"] if len(scores) == 2 else []),
        outputs = {"analysis": "analysis.json"},
        tool = ":b23_pack_runner",
    )

def _packet(number, selection, replays):
    prefix = "b23" if number == 1 else "b23-round-002"
    generate(
        name = prefix + "-review",
        args = [
            "package", "--static", "$(location :b20-static)",
            "--selection", "$(location " + selection + ")",
        ] + replays,
        outputs = {"key": "reveal/key.json", "manifest": "reveal/manifest.json", "viewer": "index.html"},
        tool = ":b21_pack_runner",
    )
    review_browser_test("b20", ":" + prefix + "-review", prefix + "-browser-tests")
    review_archives(
        name = prefix + "-archive",
        site = ":" + prefix + "-review",
        root = "perceptual-grade-b23-round-00" + str(number),
        tool = ":b20_archive_runner",
    )
