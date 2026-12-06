"""Regular-grid evaluation of the current reference Stack on the CPU."""

import numpy as np

from .stack import Stack


class BakeStack(Stack):
    """Bake current ``Settings`` through the analytic Stack implementation.

    The former reference shader encoded the older Unified Chroma and tonal-web
    schema. GPU baking needs a shader for the current six-stage model, so GPU
    requests fail explicitly until that shader is available.
    """

    def bake_native(self, values, backend="CPU", checkpoint=None, program=None):
        if backend != "CPU":
            raise NotImplementedError("The current reference stages have no GPU baker")
        if program is not None:
            raise ValueError("The CPU reference baker does not accept a GPU program")

        values = np.asarray(values, dtype=np.float64)
        if values.shape[-1:] != (3,) or not np.isfinite(values).all():
            raise ValueError("Bake input must contain finite RGB triples")

        shape = values.shape
        rows = values.reshape(-1, 3)
        result = np.empty_like(rows)
        for start in range(0, len(rows), 4096):
            if checkpoint is not None:
                checkpoint()
            end = min(start + 4096, len(rows))
            result[start:end] = self.apply_native(rows[start:end])
        if checkpoint is not None:
            checkpoint()
        return result.reshape(shape)
