"""B01 training gradients and curvature with one Tone preparation per grade."""
from functools import partial

import jax
import jax.numpy as jnp

from . import alt_order_knots, b01_model, f9_place


def _prepare(z, *native, mode, design):
    # Joint fits use simplex coordinates for Warp and a differentiable set
    # of shared constants. Per-grade fits receive ordinary unit controls.
    if native:
        z = f9_place._destinations(z)
    locations = native[0][:11] if native else design.locations
    knots = alt_order_knots.knots(locations)
    theta = b01_model.decode(z, design.mask(mode), design)
    return theta, knots, b01_model.prepare(theta, knots)


def _predict(state, scene, mode, design):
    theta, knots, prepared = state
    return b01_model.predict(theta, scene, mode=mode, design=design,
                             knots=knots, prepared=prepared)[1]


def _evaluate(controls, blocks, mode, design, gradient):
    prepare = partial(_prepare, mode=mode, design=design)

    def cost(state, block):
        scene, target, mass = block
        error = _predict(state, scene, mode, design) - target
        return jnp.sum(mass * jnp.sum(error**2, axis=1))

    total = jnp.sum(blocks[-1])
    if not gradient:
        state = prepare(*controls)
        return jnp.sum(jax.lax.map(lambda rows: cost(state, rows), blocks)) / total

    # Differentiate the block against its prepared parameters. Accumulating
    # these sensitivities in the scan retains just one table's worth of
    # derivatives and sends the sum through the profile and quadrature once.
    state, pullback = jax.vjp(prepare, *controls)
    block_gradient = jax.value_and_grad(cost)

    def accumulate(carry, rows):
        value, local = block_gradient(state, rows)
        return jax.tree.map(jnp.add, carry, local), value

    sensitivities, values = jax.lax.scan(accumulate, jax.tree.map(jnp.zeros_like, state), blocks)
    return jnp.sum(values) / total, jax.tree.map(lambda g: g / total, pullback(sensitivities))


@partial(jax.jit, static_argnames=("mode", "program", "gradient"))
def loss(z, v, blocks, mode, program, gradient):
    """Joint training loss and optional gradients for local and shared controls."""
    return _evaluate((z, v), blocks, mode, program, gradient)


@partial(jax.jit, static_argnames=("design", "mode", "model"))
def compiled(z, inputs, *, design, mode, model):
    """Scaled L-BFGS training loss and gradient for a frozen placement."""
    value, (grad,) = _evaluate((z,), inputs, mode, design, True)
    return value, grad


def _columns(controls, scene, mass, mode, design):
    # A per-pixel reverse Jacobian would materialize a table cotangent for
    # every sample and channel. Linearize once, then push small batches of
    # coordinate directions through the lookup and all sampled pixels.
    def coordinates(*args):
        state = _prepare(*args, mode=mode, design=design)
        return _predict(state, scene, mode, design)

    _, push = jax.linearize(coordinates, *controls)
    size = sum(x.size for x in controls)
    batch = 8
    directions = jnp.eye(size + (-size % batch), size, dtype=controls[0].dtype)
    directions = directions.reshape((-1, batch, size))
    args = jnp.split(directions, [controls[0].size], axis=-1) if len(controls) == 2 else (directions,)
    columns = jax.lax.map(lambda rows: jax.vmap(push)(*rows), args)
    jac = columns.reshape((-1, len(mass), 3))[:size]
    return (jac * jnp.sqrt(2. * mass)[None, :, None]).reshape((size, -1))


@partial(jax.jit, static_argnames=("mode", "program"))
def curvature(z, v, scene, mass, mode, program):
    """Retain shared off-diagonals for projection through the ordered domain."""
    columns = _columns((z, v), scene, mass, mode, program)
    local, shared = columns[:z.size], columns[z.size:]
    return jnp.sum(local**2, axis=1), shared @ shared.T


@partial(jax.jit, static_argnames=("design", "mode", "diagonal", "model"))
def per_grade_curvature(z, pixels, mass, *, design, mode, diagonal, model):
    columns = _columns((z,), pixels, mass, mode, design)
    return jnp.sum(columns**2, axis=1) if diagonal else columns @ columns.T
