"""Fit-only shared, named primary hues for Warp with halfway transition controls."""
from dataclasses import dataclass
from functools import partial
import os

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import jax
import jax.numpy as jnp
import numpy as np

from . import control_appearance as response, control_model, control_toning, full, warp


STARTS = response.STARTS
FULL_FIT = response.FULL_FIT
PARENT = response.PARENT
RESPONSE = response.Design("extended-strength", "stronger")
NAMES = ("Red", "Yellow", "Green", "Cyan", "Blue", "Magenta")
CENTERS = warp.ANCHOR_DEGREES.astype(int)
LIMIT = 25
MIN_SPAN = 30
ROTATIONS = np.arange(full.WARP.start + 2, full.WARP.stop - 1, 5)


def spans(angles):
    return np.diff(np.r_[angles, angles[0] + 360.])


def valid(angles):
    angles = np.asarray(angles)
    return (angles.shape == (6,) and np.all(np.abs(angles - CENTERS) <= LIMIT + 1.e-10)
            and np.all(spans(angles) >= MIN_SPAN - 1.e-10))


@dataclass(frozen=True)
class Design:
    angles: tuple

    def __post_init__(self):
        if not valid(self.angles):
            raise ValueError("Expected six named primary angles within 25° and at least 30° apart")

    @property
    def key(self):
        # Preserve the full learned positions even when two labels display alike.
        return "hue-" + "-".join(str(float(x)) for x in self.angles)

    @property
    def sector_widths(self):
        return spans(self.angles)

    @property
    def uniform(self):
        return bool(np.allclose(self.sector_widths, 60., rtol=0., atol=1.e-10))

    @property
    def midpoints(self):
        return (np.asarray(self.angles) + .5 * self.sector_widths) % 360.

    def fields(self):
        return {"angles": list(self.angles)}

    @classmethod
    def read(cls, fields):
        return cls(tuple(fields["angles"]))

    def names(self):
        names = list(RESPONSE.names())
        for i, name in enumerate(NAMES):
            anchor = name.lower()
            pair = anchor + "_" + NAMES[(i + 1) % len(NAMES)].lower()
            k = full.WARP.start + 5 * i
            names[k:k + 5] = [f"warp_exposure_stops_{anchor}", f"warp_radial_density_{anchor}",
                              f"warp_radial_hue_offset_{anchor}", f"warp_midpoint_density_{pair}",
                              f"warp_midpoint_hue_{pair}"]
        return tuple(names)

    @property
    def reset(self):
        return RESPONSE.reset

    @property
    def origin(self):
        return RESPONSE.origin

    def mask(self, mode):
        return RESPONSE.mask(mode)

    def start(self, mode, point):
        z = RESPONSE.start(mode, point)
        # Keep the same physical rotation draws across layouts. Contract only
        # their deviations from a common rotation if a 30° arc could fold.
        offsets = z[ROTATIONS]
        drop = np.max(offsets - np.roll(offsets, -1))
        room = (MIN_SPAN - .001) / 360.
        if drop > room:
            z[ROTATIONS] = offsets.mean() + (offsets - offsets.mean()) * (room / drop)
        return z


BASELINE = Design(tuple(CENTERS.tolist()))
UNIFORM = tuple(Design(tuple(red + 60 * i for i in range(6))) for red in range(8, 53, 4))
BLUE = Design((32, 92, 152, 232, 272, 312))
WARM = Design((48, 88, 128, 208, 268, 328))
INITIAL = tuple((d,) for d in (BASELINE, *UNIFORM, BLUE, WARM))


def decode(z, active, design):
    return response.decode(z, active, RESPONSE)


def tone_output(theta, opened, angles):
    return response.map_tone(theta, control_toning.warp_opened(theta, opened, angles=angles))


def from_opened(theta, opened, angles, mode):
    incoming = response.after_tone(theta, *tone_output(theta, opened, angles), RESPONSE)
    return response.finish(theta, incoming, mode, RESPONSE)


def predict(theta, scene, *, mode, design):
    return from_opened(theta, control_model.enter(theta, scene), jnp.asarray(design.angles, dtype=float), mode)


render = jax.jit(predict, static_argnames=("mode", "design"))


if __name__ == "__main__":
    from . import control_convergence, control_hue, control_toning_search
    control_toning_search.main(control_hue, run_search=partial(control_convergence.run_search, model=control_hue))
