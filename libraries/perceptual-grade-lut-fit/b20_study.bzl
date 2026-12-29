"""B20 visual comparison on eight fixed, full-frame camera images."""
load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":review.bzl", "review_browser_test", "review_packet", "review_runner")

# Source selection, independent of the private B19 photographs.
_ROOT = "https://raw.githubusercontent.com/gralk/images/f5a685002f0cb4e6f287ef7d9b6b11613580f5e2/exr/"
_FRAMES = {
    "SRIC_arri.01012.exr": "10427a09f866b68e9b01f06e917bf048605ec5029a963e745221ccd15765b0e6",
    "SRIC_vwg_gamut-mapping.01004.exr": "e187f62e10b99e5bd63ed9d2c5c580351291142c0129a5f479b23a539442b43f",
    "SRIC_vwg_gamut-mapping.01008.exr": "862840e35c5737d5c42de873db23234245cf29d1d7297771fd66c6e75d1c0167",
    "SRIC_vwg_gamut-mapping.01011.exr": "3b752a0dfbbb8ae9f6ccf74bf765a8bb7dccaceb34a42b5db85ee7e54ce359e2",
    "SRIC_vwg_gamut-mapping.01013.exr": "f5e54b0f214e1aa2515916329bf23429abff58b24d3fddae685b2b1ee28aabaf",
    "SRIC_vwg_gamut-mapping.01014.exr": "128f1d3ffd77167f47e6f4953c63f07d237f549fa4dcb6d45b4bc689b4671392",
    "SRIC_vwg_gamut-mapping.01015.exr": "d157f8a4837ee73945aa482198d9ceea8d1e4f94c12e1bc994cc9664d5f4e85b",
    "SRIC_vwg_gamut-mapping.01020.exr": "b04b1ecbede1126f530428e6ff3aa891051fe24be7d7aa6541257dd43fa9afa4",
}

def _archives_impl(ctx):
    site = ctx.attrs.site[DefaultInfo].default_outputs[0]
    archives = {}
    for name, extension in [("tar-zst", "tar.zst"), ("zip", "zip")]:
        # Separate actions keep the other format out of the requested build.
        output = ctx.actions.declare_output(name, dir = True)
        ctx.actions.run(
            cmd_args(ctx.attrs.tool[RunInfo], "--site", site, "--format", extension,
                     "--root", ctx.attrs.root, "--output-dir", output.as_output()),
            category = "b20_archive",
            identifier = name,
        )
        filename = ctx.attrs.root + "." + extension
        archives[name] = [DefaultInfo(
            default_output = output.project(filename),
            sub_targets = {"checksum": [DefaultInfo(default_output = output.project(filename + ".sha256"))]},
        )]
    return [DefaultInfo(default_outputs = archives["tar-zst"][0].default_outputs, sub_targets = archives)]

review_archives = rule(
    impl = _archives_impl,
    attrs = {"root": attrs.string(), "site": attrs.dep(), "tool": attrs.exec_dep(providers = [RunInfo])},
)

def b20_study():
    review_runner("b20_render", [":review_render", "//third_party/lut-fit:openexr", "//third_party:numpy"])
    renders = []
    for frame, digest in _FRAMES.items():
        name = "b20-" + frame.split(".")[1]
        native.http_file(
            name = name + "-exr",
            out = frame,
            sha256 = digest,
            urls = [_ROOT + frame],
        )
        generate(
            name = name,
            args = [
                "--source", "$(location :" + name + "-exr)",
                "--url", _ROOT + frame,
                "--grade", "$(exe //libraries/perceptual-grade-lut-fit/b19_grade:host)",
                "--opendrt", "$(exe //libraries/perceptual-grade-lut-fit/b19_opendrt:host)",
                "--color", "$(location :b19-color)",
            ],
            outputs = {"recipe": "recipe.json"},
            tool = ":b20_render_runner",
        )
        renders.extend(["--render", "$(location :" + name + ")"])

    review_packet(
        "b20", renders, "tests/b20_packet_test.py",
        additional_tests = [":b20-render-tests", ":b20-short-tests", ":b20-short-browser-tests"],
    )
    review_runner("b20_archive", ["//third_party:zstandard"])
    review_runner("b20_short", [":b20_pack", "//third_party:numpy", "//third_party:pillow"])
    generate(
        name = "b20-short-review",
        args = ["--review", "$(location :b20-review)", "--static", "$(location :b20-static)"],
        outputs = {"key": "reveal/key.json", "manifest": "reveal/manifest.json", "viewer": "index.html"},
        tool = ":b20_short_runner",
    )
    native.python_test(
        name = "b20-short-tests",
        srcs = ["tests/b20_short_test.py"],
        base_module = "",
        env = {
            "B20_KEY": "$(location :b20-review[key])",
            "B20_SHORT": "$(location :b20-short-review)",
            "OPENBLAS_NUM_THREADS": "1",
        },
        deps = [":b20_short"],
    )
    review_browser_test("b20", ":b20-short-review", "b20-short-browser-tests")
    for study in ("b20", "b20-short"):
        review_archives(
            name = study + "-archive",
            root = "perceptual-grade-" + study,
            site = ":" + study + "-review",
            tool = ":b20_archive_runner",
        )
    native.python_test(
        name = "b20-render-tests",
        srcs = ["tests/b20_render_test.py"],
        base_module = "",
        env = {
            "B20_FRAME": "$(location :b20-01011-exr)",
            "B20_MANIFEST": "$(location :b20-review[manifest])",
            "OPENBLAS_NUM_THREADS": "1",
        },
        deps = [":b20_render"],
    )
