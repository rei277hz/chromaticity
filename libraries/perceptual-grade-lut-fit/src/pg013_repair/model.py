"""Named PG 0.1.3 scene gamut compression evaluators, isolated from the standard model."""
from functools import lru_cache, partial
import json
import os
import sys
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

import jax.numpy as jnp

from .. import jmh_reference, ok_model, pg013_model as pg, pg013_spec as spec, stages


HIGH = "PG 0.1.3 High Knee"
P12 = "PG 0.1.3 Compression 1.2"
P2 = "PG 0.1.3 Compression 2"
POWERS = {P12: 1.2, P2: 2.}
PROTECTION = .8
EDGE_LOSS = (1. - PROTECTION) * (1. - 2.**-.5)
HIGH_KNEE = 1. - EDGE_LOSS / .75
MATCHED_12 = 1. - EDGE_LOSS / (1. - 2.**(-1./1.2))
RENAMES = {"compression_strength": "compression_reach", "compression_knee": "protection"}


def shoulder(m, b, k, travel, power):
    """Compression Reach s corresponds to input M/B = 1 + 0.2 s/(1-s)."""
    # Evaluate the coefficient without forming infinite reach at full travel.
    w = (1. - k) * (1. - travel)
    a = 1. - (w / (w + .2 * travel))**power
    start, width = k * b, (1. - k) * b
    excess = jnp.maximum(m - start, 0.)
    # Scale both terms before powering to handle very small positive J.
    scale = stages._denominator(jnp.maximum(width, excess))
    x, y = excess / scale, width / scale
    divisor = (y**power + a * x**power)**(1. / power)
    retained = jnp.minimum(width, excess) / stages._denominator(divisor)
    mapped = jnp.where(travel == 1., jnp.minimum(start + retained, b), start + retained)
    return jnp.where((travel == 0.) | (m <= start), m, jnp.minimum(mapped, m))


def compress(points, k, density, travel, gamut, *, power):
    """Keep h and the input sign of J. Only positive J has a physical cone."""
    points = jnp.asarray(points, dtype=jnp.float64)
    j, ab = points[..., 0], points[..., 1:]
    m = stages._chroma(ab)
    hue = jnp.rad2deg(jnp.arctan2(ab[..., 1], jnp.where(m > 0., ab[..., 0], 1.)))
    capacity = partial(pg.capacity, gamut=gamut)
    b = capacity(hue, j)
    u = shoulder(m, b, k, travel, power)
    result = ok_model.move_relative_chroma(points, hue, m, b, k*b, u, density, 0., capacity)
    return jnp.where(((travel == 0.) | (u >= m))[..., None], points, result)


@lru_cache(maxsize=3)
def evaluator(name):
    """Use the standard physical Grade contract with a per-instance Output law."""
    if name not in (HIGH, P12, P2):
        raise ValueError(f"Unknown compression model {name!r}")
    names = {} if name == HIGH else RENAMES
    limits = {names.get(k, k): v for k, v in spec.LIMITS.items()}
    defaults = {names.get(k, k): v for k, v in spec.DEFAULTS.items()}
    if name == HIGH:
        defaults.update(compression_strength=1., compression_knee=HIGH_KNEE)
        output_fn = pg.compress
    else:
        defaults.update(compression_reach=1., protection=PROTECTION)
        limits["protection"] = (0., .99)
        output_fn = partial(compress, power=POWERS[name])
    contract = SimpleNamespace(
        MODEL=name, DEFAULTS=defaults, LIMITS=limits,
        OUTPUT_NAMES=tuple(names.get(k, k) for k in spec.OUTPUT_NAMES),
        TONE_NITS=spec.TONE_NITS, MIN_TONE_GAP=spec.MIN_TONE_GAP, MIN_HUE_GAP=spec.MIN_HUE_GAP,
        neutral=spec.neutral, ORDER=spec.ORDER, HUES=spec.HUES)
    return jmh_reference.Evaluator(contract, pg, __name__, compress=output_fn, output_names=names)


def request(*, model, **kwargs):
    return evaluator(model).request(**kwargs)


if __name__ == "__main__":
    try:
        print(json.dumps(request(**json.load(sys.stdin)), allow_nan=False))
    except (ValueError, TypeError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        raise SystemExit(2) from error
