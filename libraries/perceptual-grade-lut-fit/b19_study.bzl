"""Source selection and visual-only B19 compression review."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":review.bzl", "review_packet", "review_runner")

def b19_study(photos):
    if not photos:
        return
    review_runner("b19_sources", [":weight_generator_model", "//third_party:pillow", "//third_party:numpy"])
    generate(
        name = "b19-sources",
        args = ["--photos", "$(location :inputs-all-photos)"],
        outputs = {"contact": "contact.jpg", "catalog": "sources.json"},
        tool = ":b19_sources_runner",
    )
    if any(["photos/" + r[0] not in photos for r in _CROPS]):
        return

    review_runner("b19_render", [":weight_generator_model", ":review_render"])
    renders = []
    for photo, digest, x, y, family, shape, saturation in _CROPS:
        name = "b19-" + photo.split("-")[0].lower().lstrip("_")
        native.export_file(name = name + "-photo", src = "photos/" + photo, mode = "reference")
        generate(
            name = name,
            args = [
                "--source", "$(location :" + name + "-photo)",
                "--sha256", digest,
                "--origin", str(x), str(y),
                "--family", family, "--shape", shape, "--saturation", saturation,
                "--grade", "$(exe //libraries/perceptual-grade-lut-fit/b19_grade:host)",
                "--opendrt", "$(exe //libraries/perceptual-grade-lut-fit/b19_opendrt:host)",
                "--color", "$(location :b19-color)",
            ],
            outputs = {"recipe": "recipe.json"},
            tool = ":b19_render_runner",
        )
        renders.extend(["--render", "$(location :" + name + ")"])
    review_packet("b19", renders, "tests/b19_test.py")

# Frozen before looking at the candidates. Top-left pixel, Shape and Saturation
# stops for two independent scenes per family, across all four display paths.
_CROPS = [
    ("_DSC3158-rec2020_1.exr", "fb72ebb72f7587007b30905ac89a60bd8d9dc390ef96b61dfb64a5afd4b4b41a", 1860, 784, "power", "0.75", "0.5"),
    ("IMG_0472-rec2020.exr", "d050bb0143a157d052cfbb6fd9b49d7691105f6feaabc489de0464ff47bb2362", 400, 1180, "power", "-0.75", "1"),
    ("IMG_0310-rec2020.exr", "4a72d24dc0365e0c61b3e06efb12b56b9faad623140ea699a5bf7549dfdcdd00", 2080, 1810, "pivot", "-0.75", "0"),
    ("IMG_0441-rec2020.exr", "733e6776b1efdb0a48d24b3ff3add7d245d52074f26b261973bb87c9d3ff3809", 1440, 320, "pivot", "0.75", "1.5"),
    ("_DSC3320-rec2020.exr", "69df30cb99ec5e0315429a3341afd8ad419ba4a9ce4d83b00675f7b5045baef4", 1830, 1110, "tail", "0.75", "0.5"),
    ("_DSC3317-rec2020.exr", "b5d067319f553835320251fc8535de38dc7933f45becf84069cac182f1c08f16", 1300, 1500, "tail", "-0.75", "1.5"),
]
