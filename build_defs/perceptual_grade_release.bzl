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

    return [DefaultInfo(default_output = ctx.actions.copied_dir(tag, {
        "perceptual_grade-" + tag + ".zip": ctx.attrs.blender_zip,
        "perceptual_grade_dctl-" + tag + ".zip": ctx.attrs.dctl_zip,
    }))]


perceptual_grade_release = rule(
    impl = _release_impl,
    attrs = {
        "blender_zip": attrs.source(default = "//products/perceptual-grade-next-blender:extension[zip]"),
        "dctl_zip": attrs.source(default = "//products/perceptual-grade-dctl:release_archive[zip]"),
        "tag": attrs.string(default = read_root_config("perceptual_grade_release", "tag", "")),
    },
)
