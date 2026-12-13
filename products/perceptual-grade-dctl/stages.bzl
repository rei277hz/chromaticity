# Keep this file valid in both Starlark and Python. Buck declares the artifact
# subtargets from these maps, and the generator and test harness read the same
# ordered stage list.
DCTL_STAGES = {
    "linear_new": "1-Linear",
    "input_new": "1B-XYZ-Input",
    "warp6": "2-Cone-Warp",
    "tone_stage": "3-Cone-Tone",
    "adaptation": "4-Cone-Adaptation",
    "appearance": "5-Cone-Appearance",
    "output_new": "6-XYZ-Output",
}

DCTL_OUTPUT_VARIANTS = {
    "output_source_energy": {
        "slug": "6-XYZ-Output-SourceEnergy",
        "mode": 1,
        "lift_bound": "sourceEnergy",
    },
    "output_open": {
        "slug": "6-XYZ-Output-Open",
        "mode": 2,
        "lift_bound": "open",
    },
}
