"""Public float64 PG 0.1.2 evaluation in physical slider units."""
import os

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

from . import pg012_model as model, pg012_spec as spec
from .jmh_reference import Evaluator, ROUNDTRIP_TOLERANCE, XYZ, XYZ_ABSOLUTE_FLOOR, XYZ_RELATIVE_LIMIT
from .jmh_reference import _checked, _mode, _output, _triples


_api = Evaluator(spec, model, __name__)
CODE = spec.MODEL
DESIGN = _api.design
_INDEX = _api.indices
_linear = _api._linear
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
