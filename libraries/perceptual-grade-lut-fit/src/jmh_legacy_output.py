"""Historical Output controls for the PG 0.1.2 and PG 0.1.3 fit records."""
from .jmh_contract import DENSITY_MIN, DENSITY_MAX


KNEE_MAX = .99999


def output_controls():
    return [
        dict(stage="Output", name="compression_strength", default=0., min=0., max=1., step=.001),
        dict(stage="Output", name="compression_knee", default=.65, min=0., max=KNEE_MAX, step=.00001),
        dict(stage="Output", name="compression_density", default=0., min=DENSITY_MIN, max=DENSITY_MAX, step=.001),
    ]
