"""Compare Shadow Slope Transition axes within the otherwise fixed F9-044 design."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from . import alt_order_knots, alt_output, balance_checks, balance_pipeline, chart, control_appearance as appearance
from . import control_density, control_model, f9_axis as axis, f9_layout, f9_model as f9, f9_place, stages
from . import warp_checks, warp_pipeline


CONTROLS = slice(appearance.STRENGTH, appearance.SLOPE + 1)
BASE = f9.BASELINE


def design_at(a):
    return replace(BASE, locations=(*BASE.locations[:5], float(a), *BASE.locations[6:]))


def _exit(theta, points, display):
    with jax.named_scope("pg_Output"):
        if display:
            return alt_output.apply(BASE.output, theta, points)
        return stages.output(chart.close(points), theta[control_density.OUTPUT], limit_to_gamut=False)


@dataclass(frozen=True)
class Model:
    kind: str
    PARENT = BASE
    decode = staticmethod(f9.decode)

    def advance(self, token, theta, points, knots, design, choice=None, *, inverse=False):
        if token == "C":
            with jax.named_scope("pg_C"):
                return axis.compress(self.kind, theta, points, knots[2][0], inverse=inverse)
        return f9.advance(token, theta, points, knots, design, choice, inverse=inverse)

    def grade(self, theta, scene, *, design, display=False, inverse=False):
        if inverse and display:
            raise ValueError("Display has no inverse")
        knots = alt_order_knots.knots(design.locations)
        with jax.named_scope("pg_BlackSettings"):
            theta = f9.settings(theta, knots, design)
        with jax.named_scope("pg_Enter"):
            points = chart.enter(scene) if inverse else control_model.enter(theta, scene)
        for token in reversed(design.order) if inverse else design.order:
            points = self.advance(token, theta, points, knots, design, inverse=inverse)
        rgb = _exit(theta, points, display)
        if inverse:
            with jax.named_scope("pg_Linear"):
                return warp_pipeline.undo_linear(theta, rgb)
        return rgb

    def predict(self, theta, scene, *, mode, design):
        return control_model.score_rgb(self.grade(theta, scene, design=design, display=mode == "aces"), mode)

    render = jax.jit(predict, static_argnums=0, static_argnames=("mode", "design"))

    def screen(self, design, theta, scene, mode, weights):
        def stress(token, d, effective):
            rows = balance_checks._stress(token, d, effective)
            if token == "C" and self.kind in axis.BRIDGES:
                return np.vstack((rows, warp_checks.slope.stress(.5 * d.locations[5], float(effective[appearance.KNEE]))))
            return rows
        return warp_checks.screen(design, theta, scene, mode, weights, backend=self,
                                  output=design.output, stress=stress, ramp=balance_pipeline.ramp)


@jax.jit
def _before(theta, scene):
    knots = alt_order_knots.knots(BASE.locations)
    theta = f9.settings(theta, knots, BASE)
    points = control_model.enter(theta, scene)
    for token in BASE.order.split("C")[0]:
        points = f9.advance(token, theta, points, knots, BASE)
    return points


@partial(jax.jit, static_argnames=("kind", "mode"))
def _gradient(kind, mode, initial, local, a, blocks):
    def loss(x, transition, block):
        points, target, w = block
        unit = initial.at[CONTROLS].set(x)
        theta = f9.decode(unit, BASE.mask(mode), BASE)
        shifted = axis.compress(kind, theta, points, transition)
        moved = f9.advance("E", theta, shifted, alt_order_knots.knots(BASE.locations), BASE)
        y = control_model.score_rgb(_exit(theta, moved, mode == "aces"), mode)[1]
        return jnp.sum(w * jnp.sum((y - target)**2, axis=1))
    fun = jax.value_and_grad(loss, (0, 1))
    out = jax.lax.map(lambda block: fun(local, a, block), blocks)
    return jax.tree.map(lambda v: v.sum(axis=0) / jnp.sum(blocks[-1]), out)


def prepare(rows):
    prepared = []
    for mode, z, (scene, target, mass), ref in rows:
        unit = jnp.asarray(z)
        theta = f9.decode(unit, BASE.mask(mode), BASE)
        opened = np.asarray(_before(theta, scene))
        blocks = f9_place._blocks((opened, target, mass))
        prepared.append((mode, unit, blocks, ref))
    return prepared


def placement(kind, rows, workers, *, seeds=(30., 65., 90.), limit=350):
    """Profile one shared A with all three independent Compression controls in each cell."""
    seed = np.concatenate([np.asarray(z)[CONTROLS] for _, z, _, _ in rows])
    if len(seed) != 3 * len(rows):
        raise ValueError("Expected three Compression controls")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def evaluate(x, *, ratios=False):
            a = 1. + 99. * x[0]

            def cell(i):
                mode, z, blocks, ref = rows[i]
                subset = slice(1 + 3 * i, 4 + 3 * i)
                value, (dx, da) = _gradient(kind, mode, z, x[subset], a, blocks)
                return float(value) / ref, np.asarray(dx) / ref, float(da) / ref

            result = list(pool.map(cell, range(len(rows))))
            values, locals_, shared = zip(*result, strict=True)
            if ratios:
                return list(values)
            gradient = np.r_[99. * sum(shared), np.concatenate(locals_)] / len(rows)
            if not np.isfinite(values).all() or not np.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite transition optimization")
            return np.mean(values), gradient

        def solve(start, fixed=False, steps=limit):
            bounds = [(start[0], start[0]) if fixed else (0., 1.)] + [(0., 1.)] * len(seed)
            result = minimize(evaluate, start, jac=True, method="L-BFGS-B", bounds=bounds,
                              options=dict(maxiter=steps, maxcor=25, ftol=1.e-11, gtol=1.e-7))
            return result.x, dict(a=float(1. + 99. * result.x[0]), ratio=float(result.fun),
                                  ratios=evaluate(result.x, ratios=True), iterations=int(result.nit),
                                  stop=str(result.message), converged=bool(result.success))

        trials = [solve(np.r_[(a - 1.) / 99., seed]) for a in seeds]
        best, point = min(trials, key=lambda r: r[1]["ratio"])
        a = point["a"]
        nearest = 5. * np.floor(a / 5. + .5)
        hits = f9_layout.boundaries(design_at(a))
        supported = []
        reason = None
        if hits:
            reason = "Fitted A on search boundary"
        elif nearest - 5. < 1. or nearest + 5. > 100.:
            reason = "Nearest tick lacks two-sided support"
        else:
            for tick in (nearest - 5., nearest, nearest + 5.):
                _, probe = solve(np.r_[(tick - 1.) / 99., best[1:]], fixed=True, steps=55)
                supported.append(probe)
    return dict(kind=kind, best=point, starts=[r for _, r in trials], neighbors=supported,
                rounded=None if reason else float(nearest), reason=reason)


def response(kind, a):
    """Local fraction of the selected slope. No transition law changes the zero plane."""
    derivative = jax.grad(lambda j: axis.axis(kind, j, a))
    levels = np.arange(1., 201.)
    gains = np.asarray(1. / jax.vmap(derivative)(levels))
    return {"0": 0., **{str(int(j)): float(g) for j, g in zip(levels, gains, strict=True)},
            "400": float(1. / derivative(400.))}

