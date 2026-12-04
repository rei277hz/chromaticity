# Keep this file valid in both Starlark and Python. Buck declares the artifact
# subtargets from these maps, and the generator and test harness read the same
# ordered stage list.
DCTL_STAGES = {
    "linear_new": "1-Linear",
    "input_new": "1B-XYZ-Input",
    "warp12": "2-Cone-Warp",
    "tone_stage": "3-Cone-Tone",
    "adaptation": "4-Cone-Adaptation",
    "appearance": "5-Cone-Appearance",
    "output_new": "6-XYZ-Output",
}

LEGACY_STAGES = {
    "linear_legacy": "1-Linear",
    "input_legacy": "1B-XYZ-Input",
    "tone_jc": "2-3A-Cone-Tone-JC",
    "warp": "3B-Cone-Warp",
    "output_legacy": "4-XYZ-Output",
}
