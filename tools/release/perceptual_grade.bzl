"""Reviewed inputs and expected attachments for the Perceptual Grade release."""

# The source epoch is this Chromaticity commit's committer time in UTC.
# The downstream sync for that commit preserves Blender's exact serialization.
RELEASE = {
    "tag": "v0.2.0-beta",
    "source_commit": "bbe842a997825c35fbc3a8b6b5e00a8a3ea20e20",
    "source_epoch": 1798822407,
    "repository": "rei277hz/perceptual-grade",
    "downstream_commit": "01609a5bd0d0d00696674bf0faf0371307274c6e",
    "template_sha256": "922864cb1038b5437a341b5db7f54dd88361aac82594bccfc8f45891be5957de",
    "index_sha256": "ef73221333cbedee848840fb3a2a6586360e4c7f4acd0072128a01ebee8278cc",
    "blender_sha256": "0dd01c933526d43275473000835c619a6d7741a4ad705ac91cd1073e4ba0a680",
    "dctl_sha256": "f3cef836394e457f6449ba4de177458b8e90167394fd3f708f3ec9b3d2834b09",
}

RELEASE_TEMPLATE = {
    "url": "https://raw.githubusercontent.com/{}/{}/kernel/node_templates.blend".format(
        RELEASE["repository"],
        RELEASE["downstream_commit"],
    ),
    "sha256": RELEASE["template_sha256"],
}
