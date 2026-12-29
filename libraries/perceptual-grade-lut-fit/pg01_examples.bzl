"""Matched previews of flagged PG 0.1 Linear fits."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":review.bzl", "review_runner")

# All three are signed FilmLight E-Gamut frames from SRIC.
_FRAMES = {
    "portrait": "SRIC_arri_alexa35.01007.exr",
    "daylight-fruit": "SRIC_arri_alexa35.01020.exr",
    "blue-lit-bar": "SRIC_vwg_gamut-mapping.01012.exr",
}

def pg01_example_tools():
    review_runner("pg01_examples", [
        ":b20_render", ":b22_fit", ":b26_opendrt", ":pg01_model", "//third_party:pillow",
    ])
    native.python_test(
        name = "pg01-linear-examples-tests",
        srcs = ["tests/pg01_examples_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [":pg01_examples"],
    )

def pg01_examples(corpus, validation, targets):
    args = [
        "--report", "$(location :pg01-linear-report[result])",
        "--validation", "$(location " + validation + ")",
        "--profile", "$(location :current_profile)",
    ]
    for label, name in _FRAMES.items():
        args.extend(["--frame", label, "$(location " + corpus.sources[name] + ")"])
    for grade, mode in targets:
        args.extend(["--target", grade, mode, "$(location :b22-validation-" + grade + ")"])
    generate(
        name = "pg01-linear-examples",
        args = args,
        outputs = {"manifest": "manifest.json"},
        tool = ":pg01_examples_runner",
    )
