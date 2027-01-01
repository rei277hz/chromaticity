"""Immutable comparisons. The High Knee / Compression 2 pair belongs to both arms."""
LABEL = "PG-Repair-001"
GAMUTS = ("rec709", "rec2020", "ap1")
VIEWS = ("ACES", "OpenDRT", "ACES_HDR", "OpenDRT_HDR")
DENSITIES = (-.4, 0., .4)
CHARTS = ("aces-0062", "aces-0063", "aces-0070", "wide")
ROLES = ("high", "p2", "p12", "p12_matched")
MATCHES = (
    ("high", "p2", "shared"),
    ("high", "p12", "preset"),
    ("p2", "p12", "preset"),
    ("high", "p12_matched", "matched"),
    ("p2", "p12_matched", "matched"),
)


def dynamic_range(view):
    return "HDR" if view.endswith("_HDR") else "SDR"


def eligible(frame, local):
    return frame >= .005 or local >= .5
