"""Fit continuous landmarks and split shares per order across both training weights."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_black, alt_interleave as model, control_curvature as curvature, control_landmark_select as placement
from . import control_landmarks as anchors, control_slope, control_three_select as triple, control_toning_search as search
from . import full


_LAYOUT = "toning3"
_LOW, _HIGH = anchors.neutral(np.array([500., 2500.]))
_LOCATIONS = (*control_slope.TONE, *control_slope.TONING, 65., float(alt_black.DEFAULT),
              anchors.PEAK, anchors.PEAK, .5, .5)


def _seed(code, locations=_LOCATIONS, *, pivot=False):
    # The placement parameterization stores the triple first and interpolates
    # its middle level between the two outer ones. Public positions stay in J_A.
    shares = [.5 for token in sorted(set(code)) if token.islower()]
    j, fade, peak, highlight, positive, last = locations[5:11]
    return np.r_[triple._unit(locations[2:5]), triple._unit(locations[:2]),
                 (j - 1.) / 99., (fade - 35.) / 45.,
                 (peak - _LOW) / (_HIGH - _LOW), (highlight - 105.) / 195., 2. * (positive - .25),
                 (last - .01) / .98 if pivot else 2. * (last - .25), shares]


def _knots(u, layout):
    tone, tint = triple.make_knots(u[:5], _LAYOUT)
    tone = tone.at[-1].set((1. - u[7]) * _LOW + u[7] * _HIGH)
    tint = tint.at[-1].set(105. + 195. * u[8])
    fractions = .25 + .5 * u[9:11]
    if layout == "pivot":
        # The cubic negative lift has no join. Learn the shared saturation
        # crossing in its place for models pairing Contrast with Gain.
        fractions = fractions.at[1].set(.01 + .98 * u[10])
    return tone, tint, 1. + 99. * u[5:6], 35. + 45. * u[6:7], fractions, u[11:]


_make_knots = jax.jit(_knots, static_argnames="layout")
_knots_jac = jax.jit(jax.jacfwd(_knots), static_argnames="layout")


def _coordinates(z, knots, scene, mode, design, backend):
    # The Warp steps may see moving inputs. Freeze their slider coordinates
    # while still differentiating the effect of the preceding controls.
    z = z.at[:9].set(jax.lax.stop_gradient(z[:9]))
    z = z.at[full.WARP].set(jax.lax.stop_gradient(z[full.WARP]))
    theta = backend.decode(z, design.mask(mode), design)
    return backend.predict(theta, scene, mode=mode, design=design, knots=knots)[1]


@partial(jax.jit, static_argnames=("mode", "design", "backend"))
def _gradient(unit, locations, blocks, mode, design, *, backend=model):
    def loss(z, knots, data):
        scene, target, mass = data
        residual = _coordinates(z, knots, scene, mode, design, backend) - target
        return jnp.sum(mass * jnp.sum(residual**2, axis=1))

    gradient = jax.value_and_grad(loss, (0, 1))
    values = jax.lax.map(lambda block: gradient(unit, locations, block), blocks)
    return jax.tree.map(lambda v: jnp.sum(v, axis=0) / jnp.sum(blocks[-1]), values)


@partial(jax.jit, static_argnames=("mode", "design", "backend", "layout"))
def _diagonal(unit, seed, pixels, mass, mode, design, *, backend=model, layout=_LAYOUT):
    def one(z, u, pixel):
        return _coordinates(z, _make_knots(u, layout), pixel[None], mode, design, backend)[0]

    jac = jax.vmap(jax.jacrev(one, (0, 1)), in_axes=(None, None, 0))(unit, seed, pixels)
    return tuple(jnp.sum(2. * mass[:, None, None] * part**2, axis=(0, 1)) for part in jac)


def _locations(unit, layout=_LAYOUT):
    tone, tint, shadow, endpoint, fraction, shares = map(np.asarray, _make_knots(unit, layout))
    return np.r_[tone[1:-2], tint[1:-2], shadow, endpoint, tone[-1], tint[-1], fraction, shares].tolist()


def _units(joint, fitted):
    offset = 0
    result = []
    for mode, unit, _, _, design in joint:
        indices = placement._downstream(mode, design)
        z = unit.copy()
        z[indices] = fitted[offset:offset + len(indices)]
        result.append(z.tolist())
        offset += len(indices)
    if offset != len(fitted):
        raise ValueError("Unexpected per-grade settings in order placement")
    return result


def place(code, rows, *, steps=100, design=None, backend=model, pivot=False):
    """Minimize the equal-row mean of training MSEs relative to the supplied winners.

    Each row has its own full training distribution and grading settings. The
    sampled curvature affects only the scale of a step. Linear and Warp are
    fixed during placement, including passes interleaved with later stages.
    """
    design = model.Design(code) if design is None else design
    prior = design.locations or _LOCATIONS
    seed = _seed(code, prior, pivot=pivot)
    layout = "pivot" if pivot else _LAYOUT
    gradient = partial(_gradient, backend=backend)
    joint, diagonals = [], []
    shared = np.zeros_like(seed)
    initial = _make_knots(seed, layout)
    for mode, winner, data, loss in rows:
        unit = np.asarray(winner, dtype=float)
        if (not np.isfinite(loss) or loss <= 0. or unit.shape != design.origin.shape
                or not np.all((0. <= unit) & (unit <= 1.))):
            raise ValueError("Expected a positive training loss and valid winning unit vector")
        scene, target, mass = map(np.asarray, data)
        if (scene.shape != (len(mass), 3) or target.shape != scene.shape or mass.ndim != 1
                or not np.isfinite(mass).all() or np.any(mass < 0.) or mass.sum() <= 0.):
            raise ValueError("Invalid order placement training rows")
        if np.any(mass == 0.):
            keep = mass > 0.
            scene, target, mass = scene[keep], target[keep], mass[keep]
        blocks = search._blocks((scene, target, mass), min(1024, len(scene)))
        replay, _ = gradient(unit, initial, blocks, mode, design)
        if not np.isclose(float(replay), loss, rtol=1.e-6, atol=1.e-9):
            raise ValueError(f"Unmatched training winner for {code}, {mode}, row {len(joint)}")
        sample, weights = curvature.sample(mass)
        dz, du = _diagonal(unit, seed, scene[sample], weights, mode, design, backend=backend, layout=layout)
        shared += np.asarray(du) / loss
        diagonals.append(np.asarray(dz)[placement._downstream(mode, design)] / loss)
        joint.append((mode, unit, blocks, float(loss), design))
    if not joint:
        raise ValueError("Expected training winners for order placement")

    def fallback(reason):
        return {"locations": [*prior, *seed[len(prior):].tolist()], "units": [z.tolist() for _, z, *_ in joint],
                "ratios": [1.] * len(joint), "ratio": 1., "iterations": 0, "evaluations": 0,
                "converged": False, "stop": reason, "fallback": reason}

    solve, settings = placement.joint_solver(joint, layout, len(seed), _make_knots, _knots_jac,
                                             shared_transition=True, grade_grad=gradient)
    diagonal = np.concatenate([shared, *diagonals]) / len(joint)
    if not np.isfinite(diagonal).all():
        return fallback("Nonfinite initial curvature")
    scale = np.sqrt(curvature._regularized(diagonal))
    try:
        optimum = solve(np.r_[seed, settings], steps, scale=scale)
    except FloatingPointError as exc:
        return fallback(str(exc))
    ratios = np.asarray(optimum.ratios)
    ratio = float(np.mean(ratios))
    if (not np.isfinite(ratios).all() or np.any(ratios < 0.) or ratio >= 1.
            or not np.all((0. <= optimum.x) & (optimum.x <= 1.))):
        result = fallback("No valid improvement over the original layout")
        result.update(iterations=int(optimum.nit), evaluations=int(optimum.nfev), stop=str(optimum.message))
        return result
    locations = _locations(optimum.x[:len(seed)], layout)
    if backend is model:
        model.Design(code, tuple(locations))
    return {"locations": locations, "units": _units(joint, optimum.x[len(seed):]),
            "ratios": ratios.tolist(), "ratio": ratio, "iterations": int(optimum.nit),
            "evaluations": int(optimum.nfev), "stop": str(optimum.message),
            "converged": bool(optimum.success), "fallback": None}
