# Keep this file valid in both Starlark and Python. Buck declares the artifact
# subtargets from these maps, and the generator and test harness read the same
# ordered stage list.
DCTL_STAGES = {
    "linear_new": "1-Linear",
    "input_new": "1B-XYZ-Input",
    "warp6": "2-Cone-Warp",
    "tone_stage": "3-Cone-Tone",
    "adaptation": "4-Cone-Adaptation",
    "appearance_density_after": "5-Cone-Appearance-Density-After",
    "appearance_density_after_gradual": "5-Cone-Appearance-Density-After-Gradual",
    "output_rational": "6-XYZ-Output-Rational",
    "output_exponential": "6-XYZ-Output-Exponential",
}

