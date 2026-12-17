"""Evaluate the independent reference from a JSON request on stdin.

Example: {"operation":"forward","values":[[0.18,0.18,0.18]],"linear":{"exposure":1}}
"""
import json
import sys
import numpy as np
from .model import Model, Settings, LinearSettings
from .export import OutputCompressionSettings, OutputDensitySettings
from .dctl_stages import ToneStageSettings, AdaptanceSettings, AppearanceSettings
from .warp6 import Warp6Settings


def main():
    request = json.load(sys.stdin)
    settings = Settings(white=request.get('white', 'D65'),
                        linear=LinearSettings(**request.get('linear', {})),
                        warp=Warp6Settings(**request.get('warp', {})),
                        tone=ToneStageSettings(**request.get('tone', {})),
                        adaptance=AdaptanceSettings(**request.get('adaptance', {})),
                        appearance=AppearanceSettings(**request.get('appearance', {})),
                        output_density=OutputDensitySettings(**request.get('output_density', {})),
                        output_compression=OutputCompressionSettings(**request.get('output_compression', {})),
                        output_direct_focus=request.get('output_direct_focus'),
                        output_direct_focus_density=request.get('output_direct_focus_density'))
    model = Model(settings, request.get('space', 'Linear Rec.709'), hk_guard=request.get('hk_guard', True))
    operation = request.get('operation', 'forward')
    if operation == 'forward':
        result = dict(value=model.forward(request['values']).tolist())
    elif operation == 'inverse':
        inverse = model.inverse(request['values'])
        invalid = inverse.status == "invalid"
        result = dict(value=np.where(invalid[..., None], None, inverse.value).tolist(),
                      residual=np.where(invalid, None, inverse.residual).tolist(),
                      status=inverse.status.tolist())
    else:
        raise ValueError('Operation must be forward or inverse')
    json.dump(result, sys.stdout, allow_nan=False)
    sys.stdout.write('\n')


if __name__ == '__main__':
    main()
