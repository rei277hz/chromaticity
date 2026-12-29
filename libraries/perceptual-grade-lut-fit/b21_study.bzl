"""Pinned full-frame photographs and offline blind review for B21."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":b20_study.bzl", "review_archives")
load(":b21_frames.bzl", "B21_FRAMES", "B21_ROOTS")
load(":review.bzl", "review_browser_test", "review_runner")

_FIT = "//libraries/perceptual-grade-lut-fit"
_HOST = _FIT + "/b19_grade:host"
_OPENDRT = _FIT + "/b19_opendrt"

def b21_study(scores, final_round):
    native.python_library(
        name = "b21_matrix",
        srcs = {"b21_matrix.py": "src/b21_matrix.py"},
        base_module = "color_tools.perceptual_grade_lut_fit",
        deps = [":review_render"],
    )
    review_runner("b21_render", [
        ":b21_matrix", ":b20_render", ":b20_short", ":review_render",
        "//third_party:pillow", "//third_party:numpy", "//libraries/color-core:runtime",
    ])
    review_runner("b21_xyz", [":b20_render", ":b21_render", "//third_party/lut-fit:openexr", "//third_party:numpy"])
    native.python_test(
        name = "b21-render-tests",
        srcs = ["tests/b21_render_test.py"],
        base_module = "",
        env = {
            "B21_GEOMETRY": "$(location " + _FIT + "/b19_grade:geometry[report])",
            "B21_RIDE_XYZ": "$(location :b21-frame-11-xyz[exr])",
            "OPENBLAS_NUM_THREADS": "1",
        },
        deps = [":b21_render", "//third_party/lut-fit:openexr"],
    )
    review_runner("b21_sources", ["//third_party:pillow"])
    native.python_library(
        name = "b21_selection",
        srcs = {"b21_selection.py": "src/b21_selection.py"},
        base_module = "color_tools.perceptual_grade_lut_fit",
    )
    native.python_test(
        name = "b21-selection-tests",
        srcs = ["tests/b21_selection_test.py"],
        base_module = "",
        deps = [":b21_selection"],
    )
    review_runner("b21_pack", [":b20_pack", ":b21_selection"])
    renders, replays, catalog = [], [], []
    for index, (frame, sha256, cohort, title) in enumerate(B21_FRAMES):
        url = B21_ROOTS["SRIC" if cohort == "SRIC" else "ACES"] + frame
        name = "b21-frame-" + str(index + 1)
        native.http_file(name = name + "-exr", out = frame, sha256 = sha256, urls = [url])
        source = "$(location :" + name + "-exr)"
        generate(
            name = name + "-xyz",
            args = ["--source", source, "--cohort", cohort],
            outputs = {"exr": frame[:-4] + "-XYZ-D65.exr"},
            tool = ":b21_xyz_runner",
        )
        args = [
            "--geometry", "$(location " + _FIT + "/b19_grade:geometry[report])",
            "--source", source,
            "--url", url,
            "--cohort", cohort,
            "--title", title,
            "--b16", "$(exe " + _HOST + "-b16)",
            "--b17", "$(exe " + _HOST + "-b17)",
            "--b18", "$(exe " + _HOST + ")",
            "--opendrt", "$(exe " + _OPENDRT + ":host)",
            "--color", "$(location :b19-color)",
        ]
        generate(
            name = name,
            args = args,
            outputs = {"recipe": "recipe.json", "preview": "preview.jpg"},
            tool = ":b21_render_runner",
        )
        generate(
            name = name + "-replay",
            outputs = {},
            args = args + ["--selection", "$(location :b21-round[selection])"],
            tool = ":b21_render_runner",
        )
        renders.extend(["--recipe", "$(location :" + name + "[recipe])"])
        replays.extend(["--replay", "$(location :" + name + "-replay)"])
        catalog.extend(["--frame", source, "$(location :" + name + "[recipe])", "$(location :" + name + "[preview])"])
    generate(
        name = "b21-sources",
        args = catalog,
        outputs = {"catalog": "catalog.csv", "contact": "contact.jpg"},
        tool = ":b21_sources_runner",
    )
    generate(
        name = "b21-inventory",
        args = ["freeze"] + renders + [
            "--ray-audit", "$(location " + _FIT + "/b19_grade:ray-audit[report])",
            "--b16", "$(location //libraries/perceptual-grade-lut-fit/dctl:b16_dctl[en])",
            "--b17", "$(location //libraries/perceptual-grade-lut-fit/dctl:t17_dctl[en])",
            "--b18", "$(location //libraries/perceptual-grade-lut-fit/dctl:b18_dctl[en])",
            "--opendrt", "$(location " + _OPENDRT + ":source)",
        ],
        outputs = {"inventory": "inventory.json", "unmatched": "unmatched.json"},
        tool = ":b21_pack_runner",
    )
    history = []
    for index, path in enumerate(scores):
        name = "b21-scores-" + str(index + 1)
        # The round reader checks the original filename for gaps in the history.
        native.export_file(name = name, src = path, mode = "reference")
        history.extend(["--scores", "$(location :" + name + ")"])
    generate(
        name = "b21-round",
        args = ["select", "--inventory", "$(location :b21-inventory[inventory])"] + history +
               (["--final-round", final_round] if final_round else []),
        outputs = {
            "analysis": "analysis.json",
            "selection": "selection.json",
            "coverage": "coverage.csv",
            "designs": "designs.csv",
            "summary": "summary.json",
            "sources": "sources.csv",
            "judgments": "judgments.json",
            "feedback": "feedback.json",
        },
        tool = ":b21_pack_runner",
    )
    generate(
        name = "b21-review",
        args = ["package", "--static", "$(location :b20-static)",
                "--selection", "$(location :b21-round[selection])"] + replays,
        outputs = {"key": "reveal/key.json", "manifest": "reveal/manifest.json", "viewer": "index.html"},
        tool = ":b21_pack_runner",
    )
    review_browser_test("b20", ":b21-review", "b21-browser-tests")
    # Keep earlier rounds intact when the reviewer extracts a follow-up.
    archive_root = "perceptual-grade-b21"
    if scores:
        archive_root += "-round-" + ("00" + str(len(scores) + 1))[-3:]
    review_archives(
        name = "b21-archive",
        site = ":b21-review",
        root = archive_root,
        tool = ":b20_archive_runner",
    )

    native.python_test(
        name = "b21-packet-tests",
        srcs = ["tests/b21_packet_test.py"],
        base_module = "",
        env = {
            "B21_CATALOG": "$(location :b21-sources[catalog])",
            "B21_POOL": "$(location :b21-inventory[inventory])",
            "B21_REVIEW": "$(location :b21-review)",
            "B21_SELECTION": "$(location :b21-round[selection])",
        },
        deps = [":b21_pack", "//third_party:pillow"],
    )
    native.test_suite(
        name = "b21-tests",
        tests = [
            ":b21-browser-tests", ":b21-packet-tests", ":b21-render-tests", ":b21-selection-tests",
            ":review-render-tests", _FIT + "/b19_grade:tests", _FIT + "/b19_grade:variant-tests",
            _OPENDRT + ":tests",
        ],
    )
