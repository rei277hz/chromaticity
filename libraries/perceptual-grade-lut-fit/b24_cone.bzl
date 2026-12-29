"""Offline fixed-HK gamut boundaries and the B24-C2 fitting model."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"
_VISIBILITY = ["//libraries/perceptual-grade-lut-fit/dctl:", "//libraries/perceptual-grade-lut-fit/dctl/tests:"]

def b24_cone():
    native.python_library(
        name = "b24_cone",
        srcs = {"b24_cone.py": "src/b24_cone.py"},
        base_module = _PACKAGE,
        deps = [":b16_cone", ":b22_spec"],
        visibility = _VISIBILITY,
    )
    native.python_binary(
        name = "b24_cone_runner",
        main_module = _PACKAGE + ".b24_cone",
        deps = [":b24_cone"],
    )
    generate(
        name = "b24-cone-table",
        outputs = {"table": "cone.npy", "report": "audit.json"},
        tool = ":b24_cone_runner",
        visibility = _VISIBILITY,
    )
    native.python_library(
        name = "b24_capacity",
        srcs = {"b24_capacity.py": "src/b24_capacity.py"},
        resources = {
            "b24_audit.json": ":b24-cone-table[report]",
            "b24_cone.npy": ":b24-cone-table[table]",
        },
        base_module = _PACKAGE,
        deps = [":b22_capacity", ":b24_cone"],
        visibility = _VISIBILITY,
    )
    native.python_library(
        name = "b24_model",
        srcs = {"b24_model.py": "src/b24_model.py"},
        base_module = _PACKAGE,
        deps = [":b22_model", ":b24_capacity"],
        visibility = _VISIBILITY,
    )
    native.python_test(
        name = "b24_model_tests",
        srcs = ["tests/b24_model_test.py"],
        base_module = "",
        env = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"},
        deps = [":b24_model"],
    )
