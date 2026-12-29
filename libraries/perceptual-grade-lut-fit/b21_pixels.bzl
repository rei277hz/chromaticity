"""Probe the problem locations annotated in completed B21 reviews."""

load("//build_defs:artifacts.bzl", "generate")
load(":b21_frames.bzl", "B21_FRAMES")
load(":review.bzl", "review_runner")

def b21_pixels():
    review_runner("b21_pixels", [
        ":b20_short", ":b21_render", "//third_party:pillow", "//third_party:numpy",
        "//libraries/color-core:runtime",
    ])
    sources = []
    for i, (name, _, _, _) in enumerate(B21_FRAMES):
        if name in ("SRIC_hdm-vmlab-hdr.01018.exr", "SRIC_hdm-vmlab-hdr.01005.exr",
                    "ACES_OT_VWG_SampleFrames.0002.exr", "SRIC_arri.01013.exr"):
            sources.extend(["--source", "$(location :b21-frame-" + str(i + 1) + "-exr)"])
    generate(
        name = "b21-pixels",
        args = sources + [
            "--inventory", "$(location :b21-inventory[inventory])",
            "--feedback", "$(location :b21-round[feedback])",
            "--selection", "$(location :b21-round[selection])",
            "--color", "$(location :b19-color)",
            "--dctl", "$(location //libraries/perceptual-grade-lut-fit/dctl:b18_dctl[en])",
            "--b16", "$(exe //libraries/perceptual-grade-lut-fit/b19_grade:host-b16)",
            "--b17", "$(exe //libraries/perceptual-grade-lut-fit/b19_grade:host-b17)",
            "--b18", "$(exe //libraries/perceptual-grade-lut-fit/b19_grade:host)",
            "--opendrt", "$(exe //libraries/perceptual-grade-lut-fit/b19_opendrt:host)",
        ],
        outputs = {"report": "pixels.json"},
        tool = ":b21_pixels_runner",
    )
