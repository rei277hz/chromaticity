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
    "output_slope_chroma_rational": "6-XYZ-Output-Slope-Chroma-Rational",
    "output_focus_chroma_rational": "6-XYZ-Output-Focus-Chroma-Rational",
    "output_direct_focus_chroma_rational": "6-XYZ-Output-Direct-Focus-Chroma-Rational",
    "output_direct_focus_density_rational": "6-XYZ-Output-Direct-Focus-Density-Rational",
}
