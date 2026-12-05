load("//build_defs:artifacts.bzl", "generate", "python_tool", "verification_group")
load("//build_defs:perceptual_grade_release.bzl", "perceptual_grade_release")

export_file(
    name = "product_versions",
    src = "products/versions.toml",
    visibility = ["PUBLIC"],
)

python_tool(
    name = "product_metadata_generator",
    srcs = {"product_metadata.py": "build_defs/product_metadata.py"},
    main_module = "product_metadata",
)

generate(
    name = "product_metadata",
    args = [
        "--versions-file",
        "$(location :product_versions)",
        "--template",
        "$(location //products/perceptual-grade-next-blender:manifest_template)",
        "blender/blender_manifest.toml",
        "--template",
        "$(location //products/perceptual-grade-dctl:metadata_template)",
        "dctl/product.toml",
        "--product",
        "perceptual_grade",
    ],
    outputs = {
        "blender": "blender/blender_manifest.toml",
        "dctl": "dctl/product.toml",
    },
    tool = ":product_metadata_generator",
    visibility = ["PUBLIC"],
)

export_file(
    name = "documentation",
    src = "README.md",
    visibility = ["PUBLIC"],
)

export_file(
    name = "license_apache",
    src = "LICENSE-APACHE",
    visibility = ["PUBLIC"],
)

export_file(
    name = "license_mit",
    src = "LICENSE-MIT",
    visibility = ["PUBLIC"],
)

alias(
    name = "perceptual_grade",
    actual = "//products/perceptual-grade-blender:extension",
    visibility = ["PUBLIC"],
)

alias(
    name = "perceptual_grade_next",
    actual = "//products/perceptual-grade-next-blender:extension",
    visibility = ["PUBLIC"],
)

[
    export_file(
        name = "perceptual_grade_next_v56_benchmark_archive",
        src = archive,
        visibility = ["//products/perceptual-grade-next-blender/tools/reports:white_drag_timing"],
    )
    for archive in glob(["perceptual_grade_next-v56.zip"])
    if read_root_config("white_drag_timing", "run_id", "")
]

python_library(
    name = "perceptual_grade_release_archiver_lib",
    srcs = {"perceptual_grade_release.py": "build_defs/perceptual_grade_release.py"},
    base_module = "",
)

python_binary(
    name = "perceptual_grade_release_archiver",
    main_module = "perceptual_grade_release",
    deps = [":perceptual_grade_release_archiver_lib"],
    visibility = ["//products/perceptual-grade-next-blender/tests:release_bundle_fixture"],
)

perceptual_grade_release(
    name = "perceptual_grade_release",
    visibility = ["PUBLIC"],
)

alias(
    name = "hdr_color_picker",
    actual = "//products/hdr-color-picker-blender:extension",
    visibility = ["PUBLIC"],
)

alias(
    name = "dctl",
    actual = "//products/perceptual-grade-dctl:dctl",
    visibility = ["PUBLIC"],
)

alias(
    name = "perceptual_grade_book",
    actual = "//products/perceptual-grade-book:site",
    visibility = ["PUBLIC"],
)

alias(
    name = "hdr_color_picker_web",
    actual = "//products/hdr-color-picker-web:site",
    visibility = ["PUBLIC"],
)

# Retained color mathematics and all source-bound shared machine requirements.
verification_group(
    name = "verify",
    visibility = ["PUBLIC"],
    deps = [
        "//libraries/blender-runtime:verify",
        "//libraries/invariant:verify",
        "//libraries/perceptual-grade-reference/proofs:color_model",
        "//libraries/perceptual-grade-core/proofs:verify",
    ],
)

# Product-owned policies and the extension's delivery receipt.
verification_group(
    name = "verify_next",
    visibility = ["PUBLIC"],
    deps = [
        "//products/perceptual-grade-next-blender:extension",
        "//products/perceptual-grade-next-blender:verify_policies",
    ],
)

alias(
    name = "architecture",
    actual = ":documentation",
    visibility = ["PUBLIC"],
)
