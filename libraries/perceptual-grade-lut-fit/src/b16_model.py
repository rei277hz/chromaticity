"""B16 keeps the T17 grade fixed across three gamut-relative Output experiments."""
from dataclasses import dataclass

from . import b15_model, b16_capacity, b16_spec
from .b15_model import Backend, OUTPUT, decode, grade, predict, render


@dataclass(frozen=True)
class Design(b15_model.Design):
    variant: str = "T17"
    fixed_transition: bool = True
    path: str = "original"

    def __post_init__(self):
        super().__post_init__()
        if self.variant != "T17" or not self.fixed_transition or self.path not in b16_capacity.PATHS:
            raise ValueError("Invalid B16 geometry")

    @property
    def key(self):
        return "B16-" + self.path

    def mask(self, mode):
        active = super().mask(mode)
        # Inactive coordinates decode from their reset units, fixing both
        # Limit and Transition at 1 before the fitter decodes Knee.
        active[OUTPUT[2]] = False
        return active

    def finish_chart(self, theta, points, knots):
        strength, knee, _, _, density = OUTPUT
        return b16_capacity.compress(points, theta[strength], theta[knee], theta[density],
                                     knots[2][0], self.path)


def design(path):
    return Design(
        path=path, family=12, color=7, stage="early", locations=b16_spec.LOCATIONS,
        saturation=b16_spec.SATURATION, tone_id="base", regional_id="base", appearance_id="base",
        shadow_id="detail", geometry_values=(.7321050446322978, 1.), beta=4., smooth=True,
        seed=1, ending="peak", centered=False, full_span=True, odds=(False, False),
        crossover=False, room=0., reverse=False, source_floor=.00125,
        expanded_ranges=("saturation", "slope", "warp-exposure"), kappa=(.5, .5),
        authority=(1.6, 1.6), fade=.1, simplified=(), global_id="base", compression_id="base",
    )
