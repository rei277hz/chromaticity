"""Evaluate the independent reference from a JSON request on stdin.

Example: {"operation":"forward","values":[[0.18,0.18,0.18]],"linear":{"exposure":1}}
"""
import json
import sys
import numpy as np
from .model import Model, Settings


def main():
    request = json.load(sys.stdin)
    operation = request.pop('operation', 'forward')
    space = request.pop('space', 'Linear Rec.709')
    values = request.pop('values')
    # Pass all control keys through Settings so retired and misspelled fields fail.
    settings = Settings(**request)
    model = Model(settings, space)
    if operation == 'forward':
        result = dict(value=model.forward(values).tolist())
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
