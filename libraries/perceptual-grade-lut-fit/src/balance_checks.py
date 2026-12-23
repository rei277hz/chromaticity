"""Replay the actual balanced pipeline, including the fitted one-pass Toning and Hue knots."""
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_diagnostics, alt_order_knots, alt_tone, balance_model as model
from . import balance_pipeline as laws, warp_checks as prior


def _stress(token, design, theta):
    # In the two-quadratic variant both joins share the positive fraction.
    # locations[10] is always the saturation pivot in this study.
    probes = prior._stress(token, design, theta, negative_join=design.locations[9])
    if token != "T":
        return probes
    # The effective shadow and midtone landmarks may be farther apart than
    # their raw input levels after application of the minimum spacing guard.
    _, source, _ = alt_tone.landmarks_j(laws.tone_options(design), theta)
    levels = (np.asarray(source)[:, None] + np.array([-1.e-7, 0., 1.e-7])).ravel()
    j = np.r_[levels, -levels]
    return np.vstack((probes, np.column_stack((j, np.zeros((len(j), 2))))))


def _has_iteration(graph):
    """Inspect nested calls too. JAX lowers fixed bisections to scan."""
    if isinstance(graph, dict):
        return any(map(_has_iteration, graph.values()))
    if isinstance(graph, (list, tuple)):
        return any(map(_has_iteration, graph))
    graph = getattr(graph, "jaxpr", graph)
    return any(e.primitive.name in ("scan", "while") or _has_iteration(e.params)
               for e in getattr(graph, "eqns", ()))


@lru_cache(maxsize=1)
def _analytic(design):
    inverse = partial(model.grade, design=design, inverse=True)
    graph = jax.make_jaxpr(inverse)(jnp.asarray(design.reset), jnp.zeros((1, 3)))
    return not _has_iteration(graph.jaxpr)


@partial(jax.jit, static_argnums=0)
def _tone_error(design, theta):
    """Check the signed neutral mapping at each exact knot and along the linear tail."""
    knots = alt_order_knots.knots(design.locations)
    _, source, _ = alt_tone.landmarks_j(laws.tone_options(design), theta)
    target = knots[0]
    inputs = jnp.r_[source, 2. * source[-1] - source[-2]]
    expected = jnp.r_[target, 2. * target[-1] - target[-2]]
    rows = jnp.stack((inputs, jnp.zeros_like(inputs), jnp.zeros_like(inputs)), axis=-1)
    mapped = model.advance("T", theta, jnp.concatenate((rows, -rows)), knots, design)
    desired = jnp.concatenate((expected, -expected))
    return jnp.max(jnp.abs(mapped[:, 0] - desired) / (1. + jnp.abs(desired)))


def screen(design, theta, scene, mode, weights):
    screens = prior.screen(design, theta, scene, mode, weights, backend=model, ramp=laws.ramp,
                           output=design.output, stress=_stress)
    record = screens["open_roundtrip"]
    record["analytic_inverse"] = _analytic(design)
    record["passed"] &= record["analytic_inverse"]
    tone = screens["tone"]
    tone["max_landmark_error"] = float(_tone_error(design, jnp.asarray(theta)))
    tone["passed"] &= tone["max_landmark_error"] <= tone["tolerance"]
    return hue_diagnostics(design, theta, screens)


def hue_diagnostics(design, theta, screens):
    stage = "hue_density" if "X" in design.order else "hue"
    hue = screens[stage]
    jumps = laws.slope_jumps(design, theta)
    hue.update(knot_degrees=((30 + np.arange(len(jumps)) * (360 // len(jumps))) % 360).tolist(),
               slope_jumps=jumps.tolist(), max_slope_jump=float(np.max(np.abs(jumps))))
    # A finite, nonzero slope jump is an intentional property of linear Hue.
    for name in ("tone", stage):
        screens[name] = alt_diagnostics._safe(screens[name], {})[0]
    return screens


def curves(design, theta):
    """Return the same four series as the Warp study, using the selected interpolation."""
    return prior.curves(design, theta, ramp=laws.ramp)
