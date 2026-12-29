"""Shared renderer, offline review packaging and technical checks."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"

def review_runner(name, deps):
    native.python_library(
        name = name,
        srcs = {name + ".py": "src/" + name + ".py"},
        base_module = _PACKAGE,
        deps = deps,
    )
    native.python_binary(
        name = name + "_runner",
        main_module = _PACKAGE + "." + name,
        deps = [":" + name],
    )

def review_libraries():
    _color_config(name = "b19-color", blender = "//third_party:blender_linux")
    native.python_library(
        name = "review_render",
        srcs = {"review_render.py": "src/review_render.py"},
        base_module = _PACKAGE,
        deps = [
            "//libraries/color-core:runtime",
            "//third_party:numpy",
            "//third_party:pillow",
            "//third_party/web:opencolorio",
        ],
    )

    native.python_test(
        name = "review-render-tests",
        srcs = ["tests/review_render_test.py"],
        base_module = "",
        env = {
            "REVIEW_COLOR": "$(location :b19-color)",
            "OPENBLAS_NUM_THREADS": "1",
        },
        deps = [":review_render"],
    )

def review_packet(study, renders, packet_test, additional_tests = []):
    review_runner(study + "_pack", [])
    generate(
        name = study + "-review",
        args = renders + [
            "--static", "$(location :" + study + "-static)",
            "--grade", "$(location //libraries/perceptual-grade-lut-fit/dctl:b18_dctl[en])",
            "--opendrt", "$(location //libraries/perceptual-grade-lut-fit/b19_opendrt:source)",
        ],
        outputs = {"key": "reveal/key.json", "manifest": "reveal/manifest.json", "viewer": "index.html"},
        tool = ":" + study + "_pack_runner",
    )
    native.python_test(
        name = study + "-packet-tests",
        srcs = [packet_test],
        base_module = "",
        env = {
            study.upper() + "_REVIEW": "$(location :" + study + "-review)",
            study.upper() + "_COLOR": "$(location :b19-color)",
            "OPENBLAS_NUM_THREADS": "1",
        },
        deps = [":review_render", ":" + study + "_pack"],
    )
    native.test_suite(
        name = study + "-tests",
        tests = [
            ":" + study + "-packet-tests",
            ":" + study + "-browser-tests",
            ":review-render-tests",
            "//libraries/perceptual-grade-lut-fit/b19_grade:tests",
            "//libraries/perceptual-grade-lut-fit/b19_opendrt:tests",
        ] + additional_tests,
    )
    source_tree(
        name = study + "-static",
        srcs = {name: "src/" + study + "_review/" + name for name in ("index.html", "README.md")},
    )
    review_browser_test(study, ":" + study + "-review", study + "-browser-tests")

def review_browser_test(study, review, name, extra_env = {}):
    native.python_test(
        name = name,
        srcs = ["src/" + study + "_browser.py"],
        base_module = "",
        env = {
            study.upper() + "_REVIEW": "$(location " + review + ")",
            "BROWSER": "$(location //tools/web-build:chromium)",
            "BROWSER_LIBS": "$(location :browser_libs[libraries])",
            "BROWSER_FONTS": "$(location //products/perceptual-grade-book/print:pdf_fonts)",
            "NODE": "$(location //tools/web-build:node[binary])",
            "NPM": "$(location //tools/web-build:npm)",
        } | extra_env,
    )

# Stage only the OCIO configuration and accompanying resources on each worker.
def _color_impl(ctx):
    root = ctx.attrs.blender[DefaultInfo].default_outputs[0]
    return [DefaultInfo(default_output = root.project("5.3/datafiles/colormanagement"))]

_color_config = rule(impl = _color_impl, attrs = {"blender": attrs.dep()})
