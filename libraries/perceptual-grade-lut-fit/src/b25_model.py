"""T17 and B22 Original Output with independent regional heights and peak."""
from dataclasses import asdict, dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from . import b15_model, b22_model, control_model
from .b22_model import DENSITY, KNEE, OUTPUT, STRENGTH, controls, decode


# Below this bound the JAX lightness axis can need a secant correction
# near White. The DCTL intentionally evaluates only the unblended axis.
MIN_REGIONAL_PEAK = 110.


@dataclass(frozen=True)
class Design(b22_model.Design):
    regional_peak: float = b15_model.REGIONAL_PEAK

    def __post_init__(self):
        super().__post_init__()
        if (not np.isfinite(self.regional_peak) or self.regional_peak < MIN_REGIONAL_PEAK
                or self.saturation[-1] != 1. or min(np.diff(self.saturation[2:])) < self.fade - 1.e-12):
            raise ValueError("Invalid B25 regional saturation axis")

    @property
    def key(self):
        return "B25-T17-half-power-shared-ray"

    def fields(self):
        return dict(super().fields(), regional_peak=self.regional_peak)


def design():
    """Start the study at exactly B22 Original, independently of its eventual winner."""
    return Design(**asdict(b22_model.design()))


def frozen():
    from . import b25_spec
    return replace(design(), locations=b25_spec.LOCATIONS, saturation=b25_spec.SATURATION,
                   regional_peak=b25_spec.REGIONAL_PEAK)


def grade(theta, scene, *, design, inverse=False, display=False, knots=None, shapes=None):
    if shapes is None:
        regional = design.saturation, design.regional_peak
    else:
        # The four plot positions and the neutral-equivalent peak are
        # independent of the knots used to prepare the Tone curve.
        regional = jnp.r_[shapes[:4], 1.], shapes[4]
    return b15_model.grade(theta, scene, design=design, inverse=inverse, display=display,
                           knots=knots, regional=regional)


def predict(theta, scene, *, mode, design, knots=None, shapes=None):
    rgb = grade(theta, scene, design=design, display=mode == "aces", knots=knots, shapes=shapes)
    return control_model.score_rgb(rgb, mode)


render = jax.jit(predict, static_argnames=("mode", "design"))


@dataclass(frozen=True)
class Backend:
    PARENT: Design
    decode = staticmethod(decode)
    predict = staticmethod(predict)
    render = staticmethod(render)
    grade = staticmethod(grade)


Placement = Backend
