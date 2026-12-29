"""Private XYZ D65 photograph and the pinned B21 fairground regression."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":review.bzl", "review_runner")

_PHOTO = "photos/xyz-d65/_DSC3252_XYZ_D65_saturated_blue.exr"
_FIT = "//libraries/perceptual-grade-lut-fit"

def b24_study():
    review_runner("b24_frames", [
        ":review_render", "//third_party:numpy", "//third_party:pillow", "//third_party/lut-fit:openexr",
    ])
    review_runner("b24_study", [
        ":b24_frames", ":b20_short", ":b21_pixels", ":review_render", "//libraries/color-core:runtime",
        "//third_party:numpy", "//third_party:pillow",
    ])
    hosts = {
        name: "$(exe " + _FIT + "/b24_grade:" + target + ")"
        for name, target in [("B22", "b22"), ("B24-A", "a"), ("B24-B", "b"), ("B24-C", "c"), ("B24-C2", "c2")]
    }
    native.python_test(
        name = "b24-study-tests",
        srcs = ["tests/b24_study_test.py"],
        base_module = "",
        env = {"OPENBLAS_NUM_THREADS": "1"} | {k.replace("-", "_"): v for k, v in hosts.items()},
        deps = [":b24_study", "//libraries/perceptual-grade-lut-fit/dctl/tests:support", "//third_party:numpy"],
    )
    if not native.glob([_PHOTO]):
        return
    native.export_file(name = "b24-source", src = _PHOTO, mode = "reference")
    review_runner("b24_warp_probe", [
        ":b24_study",
        "//libraries/perceptual-grade-lut-fit/dctl/tests:b24_support",
    ])
    generate(
        name = "b24-warp-probe",
        args = [
            "--blue", "$(location :b24-source)",
            "--color", "$(location :b19-color)",
            "--opendrt", "$(exe " + _FIT + "/b19_opendrt:host)",
        ],
        outputs = {"summary": "summary.md", "report": "metrics.json"},
        tool = ":b24_warp_probe_runner",
    )
    common = [
        "--blue", "$(location :b24-source)",
        "--ride", "$(location :b21-frame-11-xyz[exr])",
        "--color", "$(location :b19-color)",
        "--opendrt", "$(exe " + _FIT + "/b19_opendrt:host)",
    ]
    reports = {"report": "metrics.json", "summary": "summary.md"}
    generate(
        name = "b24-crops",
        args = ["crops"] + common + [arg for role, host in hosts.items() for arg in ["--host", role, host]],
        outputs = reports,
        tool = ":b24_study_runner",
    )
    # Render at full resolution before reducing for the overviews. Each host
    # can run independently and the crop report is ready first.
    frames = []
    for role in ["Bypass"] + list(hosts.keys()):
        name = "b24-frame-" + role
        generate(
            name = name,
            args = common + (["--host", role, hosts[role]] if role in hosts else []),
            outputs = {},
            tool = ":b24_frames_runner",
        )
        frames.append("$(location :" + name + ")")
    generate(
        name = "b24-study",
        args = ["pack", "$(location :b24-crops)"] + frames,
        outputs = reports,
        tool = ":b24_study_runner",
    )
