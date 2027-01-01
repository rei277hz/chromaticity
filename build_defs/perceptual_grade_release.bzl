"""Build both attachments against the reviewed downstream template and ZIP hashes."""

load("//tools/release:perceptual_grade.bzl", "RELEASE")

def _release_impl(ctx):
    record = ctx.actions.write_json("release.json", RELEASE)
    args = cmd_args(
        ctx.attrs._archiver[RunInfo],
        "--record", record,
        "--versions-file", ctx.attrs._versions,
        "--blender", ctx.attrs.blender_zip,
        "--dctl", ctx.attrs.dctl_zip,
        "--template", ctx.attrs.template,
    )
    output = ctx.actions.declare_output("release", dir = True)
    ctx.actions.run(
        cmd_args(args, "--output-dir", output.as_output()),
        category = "perceptual_grade_release",
    )

    # Maintainers can calculate the next pair of hashes without exporting
    # unverified ZIPs. The default build always checks both expected hashes.
    checksums = ctx.actions.declare_output("SHA256SUMS")
    ctx.actions.run(
        cmd_args(args, "--candidate-checksums", checksums.as_output()),
        category = "perceptual_grade_release_checksums",
    )
    return [DefaultInfo(default_output = output, sub_targets = {
        "record": [DefaultInfo(default_output = record)],
        "candidate_checksums": [DefaultInfo(default_output = checksums)],
    })]

perceptual_grade_release = rule(
    impl = _release_impl,
    attrs = {
        "blender_zip": attrs.source(default = "//products/perceptual-grade-blender:extension[zip]"),
        "dctl_zip": attrs.source(default = "//products/perceptual-grade-dctl:release_archive[zip]"),
        "template": attrs.source(),
        "_versions": attrs.source(default = "//:product_versions"),
        "_archiver": attrs.exec_dep(default = "//:perceptual_grade_release_archiver", providers = [RunInfo]),
    },
)
