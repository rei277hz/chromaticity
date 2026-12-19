"""Evaluate the independent reference from a JSON request on stdin.

Example: {"operation":"forward","values":[[0.18,0.18,0.18]],"linear":{"exposure":1}}
"""
import json
import sys
import numpy as np
from .model import Model, Settings
from .output import OutputSettings, output_xyz


def main():
    request = json.load(sys.stdin)
    operation = request.pop('operation', 'forward')
    space = request.pop('space', 'Linear Rec.709')
    values = request.pop('values')
    options = request.pop("output", None)
    settings = Settings(**request)
    model = Model(settings, space)
    if operation == 'forward':
        output = OutputSettings(**options) if options is not None else None
        rgb = model.forward(values)
        if output is not None and output.limit_to_gamut:
            xyz = rgb @ model.rgb_to_xyz.T
            mapped = output_xyz(xyz, output)
            rgb = np.where(np.all(xyz == mapped, axis=-1, keepdims=True), rgb, mapped @ model.xyz_to_rgb.T)
        result = dict(value=rgb.tolist())
    elif operation == 'inverse':
        inverse = model.inverse(values)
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
