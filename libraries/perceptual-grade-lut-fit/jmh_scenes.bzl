"""Replay the JMh decision on the 18 photographs outside the fitting corpus."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":b22_weights.bzl", "b22_reserve")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"

def _frame(index):
    return "$(location :b21-frame-" + str(index) + "-exr)"

def jmh_scenes():
    frames = b22_reserve()
    native.python_library(
        name = "jmh_scenes",
        srcs = {"jmh_scenes.py": "src/jmh_scenes.py"},
        base_module = _PACKAGE,
        deps = [":jmh_shadow", ":ok_train", ":b20_render", ":b21_render", ":b22_weights", "//third_party:pillow"],
    )
    native.python_binary(
        name = "jmh_scenes_runner",
        main_module = _PACKAGE + ".jmh_scenes",
        deps = [":jmh_scenes"],
    )
    native.python_test(
        name = "jmh_scenes_tests",
        srcs = ["tests/jmh_scenes_test.py"],
        base_module = "",
        env = {
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
            "OPENBLAS_NUM_THREADS": "1",
            "SCENE_COLOR": "$(location :b19-color)",
            "SCENE_EXR": _frame(frames[0][0]),
            "SCENE_FITS": "$(location :pg01-jmh-rounded)",
        },
        deps = [":jmh_scenes"],
    )
    common = ["--decision", "$(location :jmh-shadow-decision[result])"]
    join = []
    for i in range(6):
        name = "jmh-shadow-scenes-" + str(i)
        args = ["--lane", str(i), "--color", "$(location :b19-color)"]
        for index, _, digest, cohort, title in frames[i::6]:
            args.extend(["--frame", str(index), _frame(index), digest, cohort, title])
        generate(
            name = name,
            tool = ":jmh_scenes_runner",
            args = common + args,
            outputs = {},
        )
        join.extend(["--shard", "$(location :" + name + ")"])
    generate(
        name = "jmh-shadow-scenes",
        tool = ":jmh_scenes_runner",
        args = common + join,
        outputs = {"data": "scenes.json"},
    )
