"""Public float64 PG 0.1.3 evaluation in physical slider units."""
import os

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

from . import pg013_model as model, pg013_spec as spec
from .jmh_reference import Evaluator, ROUNDTRIP_TOLERANCE, XYZ, XYZ_ABSOLUTE_FLOOR, XYZ_RELATIVE_LIMIT


_api = Evaluator(spec, model, __name__)
design = model.design
CODE = spec.MODEL
DESIGN = _api.design
_INDEX = _api.indices
Settings = _api.Settings
parameters = _api.parameters
slider_values = _api.slider_values
evaluate_ap1 = _api.evaluate_ap1
evaluate_xyz = _api.evaluate_xyz
evaluate_rgb = _api.evaluate_rgb
evaluate_stage = _api.evaluate_stage
evaluate_stack = _api.evaluate_stack
request = _api.request


if __name__ == "__main__":
    _api.main()
