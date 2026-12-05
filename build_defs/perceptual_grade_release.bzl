"""Buck rule for the Perceptual Grade release attachments."""


def _release_impl(ctx):
    if not ctx.attrs.source_epoch:
        fail("Set -c perceptual_grade_release.source_epoch to the source commit's Unix timestamp")

    output = ctx.actions.declare_output("release", dir = True)
    ctx.actions.run(
        cmd_args(
            ctx.attrs._archiver[RunInfo],
            "--source-epoch", ctx.attrs.source_epoch,
            "--versions-file", ctx.attrs._versions,
            "--output-dir", output.as_output(),
            "--archive", ctx.attrs.blender_zip, "perceptual_grade",
            "--archive", ctx.attrs.dctl_zip, "perceptual_grade_dctl",
        ),
        category = "perceptual_grade_release",
    )
    return [DefaultInfo(default_output = output)]


perceptual_grade_release = rule(
    impl = _release_impl,
    attrs = {
        "blender_zip": attrs.source(default = "//products/perceptual-grade-next-blender:extension[zip]"),
        "dctl_zip": attrs.source(default = "//products/perceptual-grade-dctl:release_archive[zip]"),
        "source_epoch": attrs.string(default = read_root_config("perceptual_grade_release", "source_epoch", "")),
        "_versions": attrs.source(default = "//:product_versions"),
        "_archiver": attrs.exec_dep(default = "//:perceptual_grade_release_archiver", providers = [RunInfo]),
    },
)
