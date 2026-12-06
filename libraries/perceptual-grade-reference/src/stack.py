"""Compose complete forward or inverse Grades in working RGB or native AP1."""
import numpy as np

from .model import Model


class Stack:
    def __init__(self, settings, directions=None, *, hk_guard=True):
        self.models = tuple(Model(s, hk_guard=hk_guard) for s in settings)
        self.directions = (('FORWARD',) * len(self.models)
                           if directions is None else tuple(directions))
        if (len(self.directions) != len(self.models)
                or any(d not in ('FORWARD', 'INVERSE') for d in self.directions)):
            raise ValueError('Invalid Stack directions')
        for direction, model in zip(self.directions, self.models):
            if direction == 'INVERSE' and np.linalg.matrix_rank(np.asarray(model.linear, float)) < 3:
                raise ValueError('Inverse Linear matrix is singular')

    def _apply(self, values, native):
        result = np.asarray(values, dtype=np.float64)
        if result.shape[-1:] != (3,) or not np.isfinite(result).all():
            raise ValueError('Stack input must contain finite RGB triples')
        for model, direction in zip(self.models, self.directions):
            if direction == 'FORWARD':
                result = model.forward_native(result) if native else model.forward(result)
            elif native:
                xyz = result @ model.native_to_xyz.T
                recovered = model.inverse_xyz(xyz)
                if np.any(recovered.status != 'root'):
                    raise ValueError('Inverse Stack entry has no verified preimage')
                result = recovered.value @ np.linalg.inv(model.native_to_xyz).T
            else:
                recovered = model.inverse(result)
                if np.any(recovered.status != 'root'):
                    raise ValueError('Inverse Stack entry has no verified preimage')
                result = recovered.value
        return result

    def apply_native(self, values):
        return self._apply(values, native=True)

    def apply(self, values):
        return self._apply(values, native=False)
