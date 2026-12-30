"""Equal-row F9 placement with all grade controls, including Linear and Warp, active."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from . import alt_order_knots, control_curvature, control_hue_select as hue
from . import f9_layout as layout, f9_model as model


def _supported(data, widths=(3, 3)):
    scene, target, mass = map(np.asarray, data)
    if (mass.ndim != 1 or scene.shape != (len(mass), widths[0]) or target.shape != (len(mass), widths[1])
            or not np.isfinite(mass).all() or mass.min(initial=0.) < 0. or mass.sum() <= 0.):
        raise ValueError("Expected a nonempty supported F9 training distribution")
    if np.any(mass == 0.):
        valid = mass > 0.
        scene, target, mass = scene[valid], target[valid], mass[valid]
    if not np.isfinite(scene).all() or not np.isfinite(target).all():
        raise ValueError("Expected finite supported F9 training colors")
    return scene, target, mass


def sample_rows(rows, count=1024):
    """Deterministic PPS screen of grid proposals, retaining full-data denominators."""
    result = []
    for mode, z, data, loss in rows:
        scene, target, mass = _supported(data)
        sample, weights = control_curvature.sample(mass, count)
        result.append((mode, z, (scene[sample], target[sample], weights), loss))
    return result


def _blocks(data):
    # Display masks give every grade a different size. Pad inside the same
    # power-of-two batch so they can share one compiled kernel per mode.
    size = min(1024, len(data[-1]))
    count = 1 << ((len(data[-1]) - 1) // size).bit_length()
    pad = size * count - len(data[-1])
    batches = []
    for x in data:
        if pad:
            tail = np.repeat(x[:1], pad, axis=0) if x.ndim == 2 else np.zeros(pad)
            x = np.concatenate((x, tail))
        batches.append(jnp.asarray(x.reshape((count, size, *x.shape[1:]))))
    return tuple(batches)


def _destinations(z):
    unit = hue.destinations(z, hue.study.CENTERS)
    # A zero simplex share gives exactly the certified minimum on paper.
    # Leave room for conversion to degrees at the last-to-first seam, as
    # in the scaled per-grade solver. No shared locations are involved.
    positions = hue.study.ROTATIONS
    turns = unit[positions]
    widths = jnp.mod(1. / 6. + jnp.roll(turns, -1) - turns, 1.)
    guard = (hue.geometry._MIN_GAP + 1.e-7) / 360.
    mix = jnp.maximum(guard - widths.min(), 0.) / (1. / 6. - guard)
    cumulative = (1. - mix) * jnp.cumsum(widths[:-1] - 1. / 6.)
    guarded = jnp.mod(turns[0] + cumulative, 1.)
    return unit.at[positions[1:]].set(jnp.where(mix > 0., guarded, turns[1:]))


def _coordinates(z, v, scene, mode, program, backend=model):
    unit = _destinations(z)
    theta = backend.decode(unit, program.mask(mode), program)
    return backend.predict(theta, scene, mode=mode, design=program,
                           knots=alt_order_knots.knots(v[:11]), shapes=v[11:])[1]


@partial(jax.jit, static_argnames=("mode", "program", "gradient", "backend", "coordinates"))
def _loss(z, v, blocks, mode, program, gradient, *, backend=model, coordinates=_coordinates):
    def loss(point, native, rows):
        scene, target, mass = rows
        error = coordinates(point, native, scene, mode, program, backend) - target
        return jnp.sum(mass * jnp.sum(error**2, axis=1))

    fn = jax.value_and_grad(loss, (0, 1)) if gradient else loss
    values = jax.lax.map(lambda rows: fn(z, v, rows), blocks)
    return jax.tree.map(lambda a: jnp.sum(a, axis=0) / jnp.sum(blocks[-1]), values)


@partial(jax.jit, static_argnames=("mode", "program", "backend", "coordinates"))
def _curvature(z, v, scene, mass, mode, program, *, backend=model, coordinates=_coordinates):
    def one(point, native, pixel):
        return coordinates(point, native, pixel[None], mode, program, backend)[0]

    jac = jax.vmap(jax.jacrev(one, (0, 1)), in_axes=(None, None, 0))(z, v, scene)
    # The shared block is small. Keep its off-diagonal terms for projecting
    # through the current dependencies among knots and tied parameters.
    local, shared = ((g * jnp.sqrt(2. * mass)[:, None, None]).reshape((-1, g.shape[-1])) for g in jac)
    return jnp.sum(local**2, axis=0), shared.T @ shared


_restore = jax.jit(jax.vmap(_destinations))


def joint(rows, design, steps, *, continuous_shapes=False, fixed=False, expanded=False, workers=1, scales=None,
          loss_fn=_loss, curvature_fn=_curvature, program=None, layout_module=layout, regularizer=None,
          row_penalty=None, widths=(3, 3), penalties=None):
    """Change only the shared fit coordinates and each row's own active sliders.

    Rows contain mode, unit vector, training arrays and the matched reference
    MSE. Fixed layouts still refit every grade. The 55-step grid runs may
    reuse column scales from an adjacent fixed fit on the same training rows.
    """
    if steps < 0 or workers < 1:
        raise ValueError("Invalid F9 solver budget")
    # Neither the positions nor the ties enter the JIT cache key. The ties
    # only affect the host Jacobian and the model receives all 14 values.
    if program is None:
        program = model.Design(black=design.black, floor=design.floor, ranges=design.ranges, shapes=design.shapes)
    domain = layout_module.Domain(design, continuous_shapes=continuous_shapes, expanded=expanded)
    if not domain.valid(domain.base):
        raise ValueError("Expected a feasible F9 placement seed")
    seed = np.array([]) if fixed else domain.unit()
    n = len(seed)
    packed, initial = [], [seed]
    offset = n
    for mode, winner, data, ref in rows:
        unit = np.asarray(winner, dtype=float)
        if (not np.isfinite(ref) or ref <= 0. or unit.shape != program.origin.shape
                or not np.all((0. <= unit) & (unit <= 1.)) or not design.certified(design.warp_values(unit))):
            raise ValueError("Expected certified settings and positive reference loss")
        data = _supported(data, widths)
        z = hue.encode_destinations(unit, hue.study.CENTERS)
        active = np.flatnonzero(design.mask(mode))
        slots = slice(offset, offset + len(active))
        initial.append(z[active])
        penalty = row_penalty if penalties is None else penalties[len(packed)]
        packed.append((mode, z, data, _blocks(data), float(ref), active, slots, penalty))
        offset = slots.stop
    if not packed:
        raise ValueError("Expected at least one F9 training row")
    start = np.concatenate(initial)
    pool = ThreadPoolExecutor(max_workers=min(workers, len(packed))) if workers > 1 else None

    def each(fn):
        # Reduce in the fixed grade/weighting order regardless of scheduling.
        return pool.map(fn, packed) if pool else map(fn, packed)

    def native(x):
        return (domain.base, np.zeros((len(domain.base), 0))) if fixed else domain.unpack(x[:n])

    def column_scale():
        values, jac = native(start)

        def measure(row):
            mode, z, (scene, _, mass), _, ref, active, slots, _ = row
            ids, weights = control_curvature.sample(mass)
            dz, dv = curvature_fn(z, values, scene[ids], weights, mode, program)
            return slots, np.asarray(dz)[active] / ref, np.asarray(dv) / ref

        diagonal = np.zeros_like(start)
        for slots, local, shared in each(measure):
            diagonal[slots] = local
            diagonal[:n] += np.diag(jac.T @ shared @ jac)
        if not np.isfinite(diagonal).all():
            raise FloatingPointError("Nonfinite F9 curvature")
        return np.sqrt(control_curvature._regularized(diagonal / len(packed)))

    def points(x):
        coords = []
        for _, z, _, _, _, active, slots, _ in packed:
            row = z.copy()
            row[active] = x[slots]
            coords.append(row)
        return np.asarray(coords)

    def evaluate(x, gradient):
        v, jac = native(x)

        def score(row):
            mode, z, _, blocks, ref, active, slots, penalty = row
            unit = z.copy()
            unit[active] = x[slots]
            result = loss_fn(unit, v, blocks, mode, program, gradient)
            if not gradient:
                return float(result) / ref + (penalty(unit)[0] if penalty else 0.)
            loss, (dz, dv) = result
            value, local = float(loss) / ref, np.asarray(dz)[active] / ref
            if penalty is not None:
                # Penalties are in normalized per-grade units and act only on sliders.
                cost, derivative = penalty(unit)
                value += cost
                local += derivative[active]
            return value, slots, local, np.asarray(dv) / ref

        if not gradient:
            return list(each(score))
        losses = []
        grad = np.zeros_like(start)
        for ratio, slots, local, shared in each(score):
            losses.append(ratio)
            grad[slots] = local
            grad[:n] += shared @ jac
        return losses, grad / len(packed)

    best, ratios, best_score = start, None, np.inf
    evaluations = 0

    def objective(scaled):
        nonlocal best, ratios, evaluations, best_score
        x = np.clip(scaled / scale, 0., 1.)
        losses, grad = evaluate(x, True)
        evaluations += 1
        if not np.isfinite(grad).all() or not np.isfinite(losses).all():
            if ratios is None:
                raise FloatingPointError("Nonfinite F9 initial loss or gradient")
            # A singular trial cannot replace the last finite training point.
            return np.inf, np.zeros_like(grad)
        score = np.mean(losses)
        if regularizer is not None and n:
            # Keep the raw per-fit scores separate from shared layout preferences.
            values, jac = native(x)
            cost, derivative = regularizer(values)
            score += cost
            grad[:n] += derivative @ jac
        if ratios is None or score < best_score:
            best, ratios, best_score = x, losses, score
        return score, grad / scale

    iterations, converged, stop = 0, False, "Evaluation only"
    try:
        if steps:
            scale = column_scale() if scales is None else np.asarray(scales)
            if scale.shape != start.shape or not np.all(np.isfinite(scale) & (scale > 0.)):
                raise ValueError("Incompatible F9 placement scales")
            result = minimize(objective, start * scale, jac=True, method="L-BFGS-B",
                              bounds=list(zip(np.zeros_like(scale), scale)),
                              options={"maxiter": steps, "maxcor": 25, "ftol": 1.e-11, "gtol": 1.e-7})
            iterations, converged, stop = int(result.nit), bool(result.success), str(result.message)
        else:
            ratios = evaluate(start, False)
            evaluations += 1
    finally:
        if pool:
            pool.shutdown()
    if ratios is None or not np.isfinite(ratios).all():
        raise FloatingPointError("Nonfinite F9 placement loss")
    placed = design if fixed or not steps else layout_module.updated(design, native(best)[0])
    units = np.asarray(_restore(points(best)))
    if any(not placed.certified(placed.warp_values(z)) for z in units):
        raise FloatingPointError("Uncertified destination gaps after F9 placement")
    info = dict(units=units.tolist(), ratio=float(np.mean(ratios)), ratios=ratios, iterations=iterations,
                evaluations=evaluations, converged=converged, stop=stop, fallback=None,
                boundaries=layout_module.boundaries(placed, continuous_shapes=continuous_shapes, expanded=expanded))
    if steps:
        info["scales"] = scale.tolist()
    return placed, info
