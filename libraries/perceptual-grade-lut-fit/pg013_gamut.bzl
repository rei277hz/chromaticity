"""Independent PG 0.1.3 gamut experiments. Product artifacts consume none of these outputs."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")

_PACKAGE = "color_tools.perceptual_grade_lut_fit"
_GAMUTS = ("ap1", "rec2020", "rec709", "dwg", "ap0", "awg3", "awg4", "sgamut3", "sgamut3cine")

def _runner(module, deps, sources = []):
    native.python_library(
        name = module,
        base_module = _PACKAGE,
        srcs = {s + ".py": "src/" + s + ".py" for s in [module] + sources},
        deps = deps,
    )
    native.python_binary(name = module + "_runner", main_module = _PACKAGE + "." + module, deps = [":" + module])

def pg013_gamut():
    _runner("pg013_gamut_rays", [":pg013_spec", ":ok_jmh", "//third_party:colour-science"])
    for gamut in _GAMUTS:
        generate(
            name = "pg013-rays-" + gamut,
            tool = ":pg013_gamut_rays_runner",
            args = ["--gamut", gamut],
            outputs = {"samples": "samples.npz", "report": "rays.json"},
        )
    _runner(
        "pg013_gamut_study",
        [":pg013_gamut_rays", ":ok_model", "//third_party/lut-fit:scipy"],
        ["pg013_gamut_atlas"],
    )
    for lane, gamut in enumerate(_GAMUTS):
        generate(
            name = "pg013-atlases-" + gamut,
            tool = ":pg013_gamut_study_runner",
            args = [
                "--lane", str(lane),
                "--rays", "$(location :pg013-rays-" + gamut + ")",
                "--reference", "$(location :pg012_capacity[table])",
                "--model", "$(location :pg013-rounded)",
            ],
            outputs = {"metrics": "metrics.json", "tables": "tables.npz"},
        )
    _runner("pg013_gamut_report", [":pg013_gamut_study"], ["pg013_gamut_bounds"])
    generate(
        name = "pg013-gamut-study",
        tool = ":pg013_gamut_report_runner",
        args = ["$(location :pg013-atlases-" + gamut + ")" for gamut in _GAMUTS],
        outputs = {"report": "report.md", "summary": "summary.json", "tables": "tables.npz"},
    )
    native.python_test(
        name = "pg013_gamut_tests",
        srcs = ["tests/pg013_gamut_test.py"],
        base_module = "",
        env = {
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
            "OPENBLAS_NUM_THREADS": "1",
            "REFERENCE": "$(location :pg012_capacity[table])",
            "STUDY": "$(location :pg013-gamut-study)",
        },
        deps = [":pg013_gamut_report"],
    )
