"""Evaluate the independent reference from a JSON request on stdin.

Example: {"operation":"forward","values":[[0.18,0.18,0.18]],"linear":{"exposure":1}}
"""
import json
import sys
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
                        output_compression=OutputCompressionSettings(**request.get('output_compression', {})))
    model = Model(settings, request.get('space', 'Linear Rec.709'))
    operation = request.get('operation', 'forward')
    if operation == 'forward':
        result = dict(value=model.forward(request['values']).tolist())
    elif operation == 'inverse':
        inverse = model.inverse(request['values'])
        result = dict(value=inverse.value.tolist(), residual=inverse.residual.tolist(), status=inverse.status.tolist())
    else:
        raise ValueError('Operation must be forward or inverse')
    json.dump(result, sys.stdout, allow_nan=False)
    sys.stdout.write('\n')


if __name__ == '__main__':
    main()
