"""Buck rule for a tag-named Perceptual Grade release directory."""


_ALPHANUMERIC = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def _release_impl(ctx):
    tag = ctx.attrs.tag
    if not tag:
        fail("Set the release tag with -c perceptual_grade_release.tag=v0.1.0-alpha")
    if tag[0] not in _ALPHANUMERIC or not all([
        char in _ALPHANUMERIC + "._+-"
        for char in tag.elems()
    ]):
        fail(
            "Release tag must start with an ASCII letter or digit and use only " +
            "ASCII letters, digits, '.', '_', '+', or '-'."
        )

    if not ctx.attrs.source_epoch:
        fail("Set -c perceptual_grade_release.source_epoch to the source commit's Unix timestamp")

    output = ctx.actions.declare_output(tag, dir = True)
    ctx.actions.run(
        cmd_args(
            ctx.attrs._archiver[RunInfo],
            "--source-epoch", ctx.attrs.source_epoch,
            "--output-dir", output.as_output(),
            "--archive", ctx.attrs.blender_zip, "perceptual_grade-" + tag + ".zip",
            "--archive", ctx.attrs.dctl_zip, "perceptual_grade_dctl-" + tag + ".zip",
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
        "tag": attrs.string(default = read_root_config("perceptual_grade_release", "tag", "")),
        "_archiver": attrs.exec_dep(default = "//:perceptual_grade_release_archiver", providers = [RunInfo]),
    },
)
