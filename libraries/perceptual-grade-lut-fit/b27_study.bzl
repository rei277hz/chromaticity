"""Solver-free Output laws, the SDR review and its combined SDR/HDR extension."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":b20_study.bzl", "review_archives")
load(":review.bzl", "review_browser_test", "review_runner")

_FIT = "//libraries/perceptual-grade-lut-fit"
_PACKAGE = "color_tools.perceptual_grade_lut_fit"
_OPENDRT = _FIT + "/b19_opendrt"

def b27_study(corpus, scores, combined_scores):
    # The frozen input is independent of historical calibration and fitting actions.
    native.export_file(name = "b27-samples", src = "b27_cone_samples.npy")
    review_runner("b27_cone", ["//third_party:numpy"])
    generate(
        name = "b27-cone",
        args = ["--samples", "$(location :b27-samples)"],
        outputs = {"table": "b27_cone.npy", "metadata": "metadata.json"},
        tool = ":b27_cone_runner",
    )
    native.export_file(name = "b27-source", src = "src/b27_capacity.py")
    native.python_library(
        name = "b27_capacity",
        srcs = {"b27_capacity.py": "src/b27_capacity.py"},
        resources = {"b27_cone.npy": ":b27-cone[table]"},
        base_module = _PACKAGE,
        deps = ["//third_party:numpy", "//libraries/color-core:runtime"],
    )
    review_runner("b27_audit", [":b27_capacity", ":b22_spec", "//third_party:numpy", "//libraries/color-core:runtime"])
    generate(
        name = "b27-audit",
        outputs = {"report": "audit.json"},
        tool = ":b27_audit_runner",
    )
    native.python_test(
        name = "b27-capacity-tests",
        srcs = ["tests/b27_capacity_test.py"],
        base_module = "",
        env = {
            "OPENBLAS_NUM_THREADS": "1",
            "B27_AUDIT": "$(location :b27-audit[report])",
        },
        deps = [":b27_audit"],
    )
    review_runner("b27_render", [
        ":b20_render", ":b20_short", ":b21_render", ":b27_capacity", ":review_render",
        "//third_party:numpy", "//third_party:pillow",
    ])
    review_runner("b27_pack", [":b20_pack", ":b21_selection", ":b21_pack"])
    native.python_library(
        name = "b27_hdr",
        srcs = {"b27_hdr.py": "src/b27_hdr.py"},
        base_module = _PACKAGE,
        deps = ["//third_party:numpy"],
    )
    review_runner("b27_hdr_render", [
        ":b20_render", ":b21_render", ":b27_render", ":b27_capacity", ":b27_hdr", ":review_render",
        "//third_party:numpy", "//third_party/web:opencolorio",
    ])
    review_runner("b27_combined", [":b20_pack", ":b21_pack", ":b27_pack"])
    native.python_test(
        name = "b27-hdr-tests",
        srcs = ["tests/b27_hdr_test.py"],
        base_module = "",
        env = {
            "OPENBLAS_NUM_THREADS": "1",
            "B27_OPENDRT": "$(exe " + _OPENDRT + ":host)",
        },
        deps = [":b27_hdr", ":b27_hdr_render", "//third_party:numpy"],
    )
    _round(corpus, "b27", scores, combined = False)
    _round(corpus, "b27-round-002", combined_scores, combined = True)

def _round(corpus, prefix, scores, combined):
    renderer = ":b27_hdr_render_runner" if combined else ":b27_render_runner"
    packer = ":b27_combined_runner" if combined else ":b27_pack_runner"
    inventory = ":" + prefix + "-inventory"
    site = ":" + prefix + "-site"
    review = ":" + prefix + "-review"
    recipes, replays = [], []
    for i, source in enumerate(sorted(corpus.sources)):
        name = prefix + "-frame-" + str(i + 1)
        args = [
            "--source", "$(location " + corpus.sources[source] + ")",
            "--cohort", corpus.frames[source]["cohort"],
            "--opendrt", "$(exe " + _OPENDRT + ":host)",
        ] + ([] if combined else ["--color", "$(location :b19-color)"])
        generate(
            name = name,
            args = args,
            outputs = {"recipe": "recipe.json"},
            tool = renderer,
        )
        recipes.extend(["--recipe", "$(location :" + name + "[recipe])"])
        generate(
            name = name + "-replay",
            args = args + ["--selection", "$(location " + inventory + "[selection])"],
            outputs = {},
            tool = renderer,
        )
        replays.extend(["--replay", "$(location :" + name + "-replay)"])
    generate(
        name = prefix + "-inventory",
        args = [
            "screen", "--corpus", "$(location :b22-corpus)",
            "--grade", "$(location :b27-source)",
            "--lut", "$(location :b27-cone[table])",
            "--opendrt", "$(location " + _OPENDRT + ":source)",
        ] + recipes + (["--original", "$(location :b27-inventory[selection])"] if combined else []),
        outputs = {
            "inventory": "inventory.json", "selection": "selection.json", "summary": "summary.json",
            "key": "reveal/key.json", "manifest": "reveal/manifest.json",
        },
        tool = packer,
    )
    generate(
        name = prefix + "-site",
        args = [
            "package", "--static", "$(location :b20-static)",
            "--selection", "$(location " + inventory + "[selection])",
        ] + replays + (["--sdr", "$(location :b27-site)"] if combined else []),
        outputs = {"viewer": "index.html"},
        tool = packer,
    )
    review_archives(
        name = prefix + "-archive",
        site = site,
        root = "perceptual-grade-b27-round-002" if combined else "perceptual-grade-b27-round-001",
        tool = ":b20_archive_runner",
    )
    _review(name = prefix + "-review", site = site, archive = ":" + prefix + "-archive")
    private = {
        "B27_KEY": "$(location " + inventory + "[key])",
        "B27_MANIFEST": "$(location " + inventory + "[manifest])",
    }
    review_browser_test("b20", review, prefix + "-browser-tests", extra_env = private)
    native.python_test(
        name = prefix + "-packet-tests",
        srcs = ["tests/b27_combined_test.py" if combined else "tests/b27_packet_test.py"],
        base_module = "",
        env = private | {
            "B27_POOL": "$(location " + inventory + "[inventory])",
            "B27_SELECTION": "$(location " + inventory + "[selection])",
            "B27_SUMMARY": "$(location " + inventory + "[summary])",
            "B27_REVIEW": "$(location " + review + ")",
        } | ({
            "B27_SDR": "$(location :b27-site)",
            "B27_ORIGINAL": "$(location :b27-inventory[selection])",
            "OPENBLAS_NUM_THREADS": "1",
        } if combined else {}),
        deps = [":b27_pack", "//third_party:pillow"] + ([":b27_combined", ":b27_hdr", ":b27_hdr_render"] if combined else []),
    )
    native.test_suite(
        name = prefix + "-tests",
        tests = [":b27-capacity-tests", ":" + prefix + "-packet-tests", ":" + prefix + "-browser-tests"] +
                ([":b27-hdr-tests", _OPENDRT + ":tests"] if combined else []),
    )
    if scores:
        native.export_file(name = prefix + "-scores", src = scores[0], mode = "reference")
        generate(
            name = prefix + "-report",
            args = [
                "report", "--selection", "$(location " + inventory + "[selection])",
                "--scores", "$(location :" + prefix + "-scores)",
            ],
            outputs = {"analysis": "analysis.json", "judgments": "judgments.json"},
            tool = packer,
        )

def _review_impl(ctx):
    site = ctx.attrs.site[DefaultInfo]
    archives = ctx.attrs.archive[DefaultInfo].sub_targets
    return [DefaultInfo(
        default_outputs = site.default_outputs,
        sub_targets = {name: [info[DefaultInfo]] for name, info in (site.sub_targets | archives).items()},
    )]

_review = rule(
    impl = _review_impl,
    attrs = {"site": attrs.dep(), "archive": attrs.dep()},
)
