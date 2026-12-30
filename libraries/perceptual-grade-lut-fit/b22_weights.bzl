"""Pinned photography and independent, per-frame chart projections for B22."""

load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")
load(":b21_frames.bzl", "B21_FRAMES", "B21_ROOTS")

# Frozen before fitting. B21 selection, votes, EXR previews and display
# transforms are deliberately absent from the profile's dependency graph.
_RESERVED = [
    "ACES_OT_VWG_SampleFrames.0016.exr",
    "ACES_OT_VWG_SampleFrames.0017.exr",
    "ACES_OT_VWG_SampleFrames.0045.exr",
    "ACES_OT_VWG_SampleFrames.0046.exr",
    "ACES_OT_VWG_SampleFrames.0053.exr",
    "ACES_OT_VWG_SampleFrames.0080.exr",
    "SRIC_arri.01004.exr",
    "SRIC_arri.01015.exr",
    "SRIC_arri.01017.exr",
    "SRIC_arri_alexa35.01026.exr",
    "SRIC_arri_alexa35.01033.exr",
    "SRIC_cinematography-mailing-list.01004.exr",
    "SRIC_red.01001.exr",
    "SRIC_red.01002.exr",
    "SRIC_red.01004.exr",
    "SRIC_red.01005.exr",
    "SRIC_red.01006.exr",
    "SRIC_vwg_output-transforms.01001.exr",
]

_EXCLUSIONS = {name: "B21 confirmation reserve" for name in _RESERVED} | {
    "SRIC_hdm-vmlab-hdr.01015.exr": "Fairground sequence",
    "SRIC_hdm-vmlab-hdr.01018.exr": "Fairground sequence",
    "SRIC_hdm-vmlab-hdr.01023.exr": "Fairground sequence",
    "ACES_OT_VWG_SampleFrames.0059.exr": "Same portrait setup as frame 0058",
}

# All additional Academy frames are from the graded sequence.
_ADDITIONS = {
    "ACES_OT_VWG_SampleFrames.0006.exr": "5b7396bb8977557d5f514e15ac61c6c333f1560f6814795755f675bfd5144c38",
    "ACES_OT_VWG_SampleFrames.0007.exr": "944645d572c5fa0c67c6c2f03ab02a35cdb11de02d7c2e5dc9d7dd4edc9856e7",
    "ACES_OT_VWG_SampleFrames.0008.exr": "30e2938eb54606ae8a53f260fdb40bcbd8897890dd04b7f331d5901e4aa970ae",
    "ACES_OT_VWG_SampleFrames.0012.exr": "a2a4dffafcd466e4f6866c28c3a8c5e09acccb7d328ec3efc890f0e2f3dd2a91",
    "ACES_OT_VWG_SampleFrames.0013.exr": "b467e2193d0ffb814d2414cf8ffdf18bbfeef8d3354ffc347d278b60700f35bf",
    "ACES_OT_VWG_SampleFrames.0014.exr": "94e926d689735e0c92bd6d9d088db58b099b496c413e1e91b89c83bab30b9417",
    "ACES_OT_VWG_SampleFrames.0015.exr": "4e96ae3da4a4dafb289e33370e7daaec6aaa3a35071ebcaf4101b309b4f3824c",
    "ACES_OT_VWG_SampleFrames.0018.exr": "68c08b14f16b706a8001d92e5ec12200f2fc6a2f6460caea29e1999d1fab68f9",
    "ACES_OT_VWG_SampleFrames.0021.exr": "56527dd25de3481ea9adfbe6cf6fd5d56f6cf29b14360c1ec3d4bca82e0ecbc2",
    "ACES_OT_VWG_SampleFrames.0022.exr": "0e997b730c93607572b0c1f30df49b374083736f483a5254d3ebe3d6d573d6e8",
    "ACES_OT_VWG_SampleFrames.0024.exr": "185704fb5bc49c0c930ab06e1adc397fca8411bbe20e2353dcdb6ea879b0eed5",
    "ACES_OT_VWG_SampleFrames.0026.exr": "dcae1acc2a5b0c717b3a933f895c39deca86090ceeeae4446db551330d1620f3",
    "ACES_OT_VWG_SampleFrames.0027.exr": "017e43d0fe64ed730ad5bdb95d4b4cd2bcad0429f3273186c2cf0832ccd86c90",
    "ACES_OT_VWG_SampleFrames.0028.exr": "de4a4fc18a6a0d7ff0b522e5b284cc6aa2321e7cafc17f09815b5c8c61f9596d",
    "ACES_OT_VWG_SampleFrames.0034.exr": "8ad4ee4325ed440c7ac3ab135820faef59d5c008a4ef747b4d83decbe5bea28a",
    "ACES_OT_VWG_SampleFrames.0036.exr": "fb1ea5d2dd78912b201764281fbebd61f5d5d9cc86828cd9d2ef9b1122dc5bc1",
    "ACES_OT_VWG_SampleFrames.0039.exr": "096a702e29e588d659b1ebb48a9b8a58c2761026dc9ff36fbb889b9caae2b6b3",
    "ACES_OT_VWG_SampleFrames.0040.exr": "0e8f4f62c26df010fdc96c767b908fc33d1ddcc561e2c36677fd5c1a314a87cb",
    "ACES_OT_VWG_SampleFrames.0041.exr": "937e67dc289f806fe1ed03932d9041f88dfa3e54d5460b722713fb2da351765a",
    "ACES_OT_VWG_SampleFrames.0042.exr": "efb73338c5b47303e43b5ae50b33e4c8d47862f53d2cd87c6838b759296ea08f",
    "ACES_OT_VWG_SampleFrames.0043.exr": "1c15bec59c92f3bd9e4c65f0374c2b6d337adac7a84bf70549fabe625767da0c",
    "ACES_OT_VWG_SampleFrames.0044.exr": "77ec837cd5872e300b8928f8e7ebf8700ac024406c84b0bbd8437261b5320f4a",
    "ACES_OT_VWG_SampleFrames.0048.exr": "758fb400dd7d8b52c50d6318e7507752d6d133a9b3bc64d702f1cced0ff287ef",
    "ACES_OT_VWG_SampleFrames.0052.exr": "693a8edbb9d14f5201482fb44e406c7c665005a651474eff938ead8651cae707",
    "ACES_OT_VWG_SampleFrames.0054.exr": "d4f43c73ceab910e020a3fdb266801b8b4e6355644b44cd3c77a8e9787fbfe59",
    "SRIC_arri.01007.exr": "3a528ece063a9de8ac5e466f9b6b813296c7e7a07acdcbdd5242eb4580a43c30",
    "SRIC_arri_alexa35.01001.exr": "268251b4a50e4b53c6f461690ba5daae2e02b7142e17c8852f9683df519e772d",
    "SRIC_arri_alexa35.01019.exr": "20685d23fd0c8c003a45b7dea79d2ab34fc70684178d195d2fc972c82b9fc996",
    "SRIC_arri_alexa35.01027.exr": "3476702e75b5fd1fdd332f90696d4e1a77f86c10ab63517c7a076bbe4ec76af4",
    "SRIC_hdm-vmlab-hdr.01029.exr": "fcb778b27aeffbfd3cd4b50d119e96f1fafd33d2824e779cec418d0f67b19115",
    "SRIC_hdm-vmlab-hdr.01031.exr": "b8b97dbd247f8695737d04bd7c11b1426e3d2b9f67edf4af555de26cbb927705",
    "SRIC_red.01003.exr": "3e4691fa435653bce2f4e28d36dbf683620c5ff18764e27ce713114af5b97e97",
}

def _manifest_impl(ctx):
    return [DefaultInfo(default_output = ctx.actions.write_json("b22_corpus.json", {
        "frames": ctx.attrs.frames,
        "excluded": _EXCLUSIONS,
    }))]

_manifest = rule(
    impl = _manifest_impl,
    attrs = {"frames": attrs.dict(attrs.string(), attrs.dict(attrs.string(), attrs.string()))},
)

_PACKAGE = "color_tools.perceptual_grade_lut_fit"
_SHADOW = "//libraries/grading-image-study:shadow_chart_256"
_VALIDATION = "//libraries/grading-image-study:validation_chart_512"

def b22_reserve():
    """Return original Buck targets for the B21 frames excluded from the profile."""
    frames = [
        (i + 1, name, digest, cohort, title)
        for i, (name, digest, cohort, title) in enumerate(B21_FRAMES)
        if name in _RESERVED
    ]
    if sorted([name for _, name, _, _, _ in frames]) != sorted(_RESERVED):
        fail("Missing or repeated B21 reserve EXR")
    return frames

def b22_weights():
    pins = {}
    sources = {}
    for i, (name, digest, cohort, _) in enumerate(B21_FRAMES):
        if name not in _EXCLUSIONS:
            pins[name] = (digest, cohort)
            sources[name] = ":b21-frame-" + str(i + 1) + "-exr"
    for name, digest in _ADDITIONS.items():
        pins[name] = (digest, "SRIC" if name.startswith("SRIC_") else "ACES graded")

    frames = {}
    jobs = []
    for i, name in enumerate(sorted(pins)):
        digest, cohort = pins[name]
        url = B21_ROOTS["SRIC" if cohort == "SRIC" else "ACES"] + name
        frames[name] = {"url": url, "sha256": digest, "cohort": cohort}
        target = "b22-frame-" + str(i + 1)
        if name in _ADDITIONS:
            native.http_file(name = target + "-exr", out = name, sha256 = digest, urls = [url])
            sources[name] = ":" + target + "-exr"
        generate(
            name = target,
            args = [
                "--photo", "$(location " + sources[name] + ")",
                "--cohort", cohort,
                "--shadow", "$(location " + _SHADOW + ")",
                "--validation", "$(location " + _VALIDATION + ")",
            ],
            outputs = {"mass": "mass.npz"},
            tool = ":b22_project",
        )
        jobs.extend(["--mass", "$(location :" + target + "[mass])"])
    _manifest(name = "b22-corpus", frames = frames)

    native.python_library(
        name = "b22_project_code",
        srcs = {"b22_project.py": "tools/b22_project.py"},
        base_module = _PACKAGE,
        deps = [":weight_generator_model", ":b21_render", ":b20_render", ":chart_inputs", "//third_party:numpy", "//third_party/lut-fit:scipy"],
    )
    native.python_binary(name = "b22_project", main_module = _PACKAGE + ".b22_project", deps = [":b22_project_code"])
    native.python_library(
        name = "b22_weights",
        srcs = {"b22_weights.py": "src/b22_weights.py"},
        resources = {"b22_corpus.json": ":b22-corpus"},
        base_module = _PACKAGE,
        deps = [":chart_inputs", ":weights", "//third_party:numpy"],
    )
    native.python_library(
        name = "b22_collect_code",
        srcs = {"b22_collect.py": "tools/b22_collect.py"},
        base_module = _PACKAGE,
        deps = [":b22_weights", ":chart_inputs", "//third_party:numpy"],
    )
    native.python_binary(name = "b22_collect", main_module = _PACKAGE + ".b22_collect", deps = [":b22_collect_code"])
    generate(
        name = "weights-b22",
        args = [
            "--shadow", "$(location " + _SHADOW + ")",
            "--validation", "$(location " + _VALIDATION + ")",
        ] + jobs,
        outputs = {"profile": "b22_photo_weights.npz", "coverage": "coverage.json"},
        tool = ":b22_collect",
    )

    # The independent rebuild remains available for bootstrapping the snapshot.
    if native.glob(["b22_photo_weights.npz"]):
        native.export_file(name = "current_profile", src = "b22_photo_weights.npz", mode = "reference")
        native.python_test(
            name = "b22-weights-tests",
            srcs = ["tests/b22_weights_test.py"],
            base_module = "",
            env = {
                "OPENBLAS_NUM_THREADS": "1",
                "B22_PROFILE": "$(location :current_profile)",
                "SHADOW": "$(location " + _SHADOW + ")",
                "VALIDATION": "$(location " + _VALIDATION + ")",
            },
            deps = [":b22_collect_code", ":b22_project_code", ":b22_weights", ":chart_inputs", "//third_party:numpy"],
        )
        native.python_test(
            name = "b22-weights-verify",
            srcs = ["tests/b22_rebuild_test.py"],
            base_module = "",
            env = {
                "B22_PROFILE": "$(location :current_profile)",
                "B22_REBUILT": "$(location :weights-b22[profile])",
            },
        )

    # Reuse the pinned EXRs independently of the photographic weight build.
    return struct(sources = sources, frames = frames, additions = sorted(_ADDITIONS))
