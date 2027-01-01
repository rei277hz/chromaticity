load("//build_defs:artifacts.bzl", "generate", "python_tool", "verification_group")
load("//build_defs:perceptual_grade_release.bzl", "perceptual_grade_release")
load("//tools/release:perceptual_grade.bzl", "RELEASE_TEMPLATE")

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
        "$(location //products/perceptual-grade-blender:manifest_template)",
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

python_library(
    name = "perceptual_grade_release_archiver_lib",
    srcs = {"perceptual_grade_release.py": "build_defs/perceptual_grade_release.py"},
    base_module = "",
    visibility = ["//products/perceptual-grade-blender/tests:release_bundle"],
)

python_binary(
    name = "perceptual_grade_release_archiver",
    main_module = "perceptual_grade_release",
    deps = [":perceptual_grade_release_archiver_lib"],
)

http_file(
    name = "perceptual_grade_release_template",
    out = "node_templates.blend",
    urls = [RELEASE_TEMPLATE["url"]],
    sha256 = RELEASE_TEMPLATE["sha256"],
)

perceptual_grade_release(
    name = "perceptual_grade_release",
    template = ":perceptual_grade_release_template",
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

# PG 0.1.4 Lean proofs and shared policy checks.
verification_group(
    name = "verify",
    visibility = ["PUBLIC"],
    deps = [
        "//libraries/blender-runtime:verify",
        "//libraries/invariant:verify",
        "//products/perceptual-grade-blender:pg01_proof",
    ],
)

# Product-owned policies and the extension's delivery receipt.
verification_group(
    name = "verify_perceptual_grade",
    visibility = ["PUBLIC"],
    deps = [
        "//products/perceptual-grade-blender:extension",
        "//products/perceptual-grade-blender:verify_policies",
    ],
)

alias(
    name = "architecture",
    actual = ":documentation",
    visibility = ["PUBLIC"],
)
