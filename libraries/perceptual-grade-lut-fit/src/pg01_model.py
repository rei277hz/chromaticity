"""PG 0.1, the frozen B26 Precision Layout 28 and its OpenDRT fitting backend."""
from dataclasses import asdict, dataclass

from . import b25_model, b26_white_model, pg01_spec as spec
from .b16_capacity import capacity
from .b22_capacity import compress
from .b22_model import STRENGTH, DENSITY, KNEE
from .b26_white_model import (
    Backend, CONTRAST, controls, decode, grade, output, predict, prepare, prepare_stage, render, render_ap1,
)
from .pg01_spec import DENSITY_MIN, DENSITY_MAX, KNEE_MAX, RAY_STEPS


VIEW = "opendrt-1.1.0-standard"


@dataclass(frozen=True)
class Design(b26_white_model.Design):
    @property
    def key(self):
        return spec.MODEL


def design():
    base = b25_model.design()
    # Slot 5 is the inactive transition of the historical fit vector.
    locations = (*spec.TONE_J[:2], *spec.TONING_J[:3], base.locations[5],
                 spec.BLACK_ENDPOINT, spec.TONE_J[-1], spec.TONING_J[-1], 0., spec.PIVOT)
    fields = asdict(base)
    fields.update(law="precision", locations=locations, saturation=spec.SATURATION,
                  regional_peak=spec.REGIONAL_PEAK)
    return Design(**fields)
