"""Match photographed changes from neutral settings, without using the nine target grades."""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    os.sched_setaffinity(0, cpu.partitions(1, 1, cpus_per_worker=8)[0])

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from . import alt_order_run as run, b22_weights, chart, jmh_density as wd, linear, ok_train, xyz
from . import pg01_reference as old, pg012_model as model, pg012_reference as ref


PROBES = tuple((k, v) for k, amounts in wd.edits() for v in amounts)
SCALE = np.array([50., 1.])  # Parameter units for the optimizer only.


def features(scene):
    return ok_train.features(scene @ linear.AP1_TO_XYZ_D65.T)


@jax.jit
def errors(coefficients, q, moved, target, weight):
    predicted = features(model.leave(wd.compensate(q, moved, coefficients)))
    squared = (predicted - target).reshape(*moved.shape[:-1], 3, 3)**2
    return jnp.sum(squared.sum(-1) * weight[None, :, None], axis=1)


def objective(c, indices, data, mse):
    coefficients = jnp.zeros(2).at[indices].set(c) * SCALE
    return (errors(coefficients, *data).mean(0) / mse).mean()


def train(data, mse):
    value_grad = jax.jit(jax.value_and_grad(objective))
    coefficients = {"current": [0., 0.]}
    for name, axes in (("linear", [0]), ("quadratic", [1]), ("combined", [0, 1])):
        idx = np.array(axes)
        starts = [np.ones(len(axes))]
        if len(axes) == 2:
            starts = [np.array(coefficients[k]) / SCALE for k in ("linear", "quadratic")]
            starts.append(np.mean(starts, axis=0))
        best = None
        for x0 in starts:
            def fun(x):
                v, g = value_grad(x, idx, data, mse)
                if not np.isfinite(v) or not np.isfinite(g).all():
                    raise ValueError("Nonfinite response gradient")
                return float(v), np.asarray(g)
            result = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[(0., None)] * len(axes),
                              options=dict(ftol=1.e-12, gtol=1.e-8, maxls=40))
            if result.success and (best is None or result.fun < best.fun):
                best = result
        if best is None:
            raise ValueError(f"Unresolved compensation fit for {name}")
        pair = np.zeros(2)
        pair[idx] = best.x * SCALE[idx]
        coefficients[name] = pair.tolist()
    return coefficients


def shortlist(coefficients, scores):
    ordered = sorted(wd.VARIANTS[1:], key=lambda name: scores[name]["mix"])
    eligible = [name for name in ordered if scores[name]["mix"] <= 1.01 * scores[ordered[0]]["mix"]]
    # A combined fit can land on either one-coefficient solution.
    pick = min(eligible, key=lambda name: (name == "combined", scores[name]["mix"]))
    others = [k for k in ordered if not np.allclose(coefficients[k], coefficients[pick], rtol=1.e-5, atol=1.e-7)
              and any(coefficients[k])]
    return [pick, "current"] + others[:1]


def data_for(scene, mass, probes=PROBES):
    q = model.enter(scene)
    before = features(wd.reference(scene, old.parameters()))
    reset = features(model.leave(q))
    moved, deltas = [], []
    for key, value in probes:
        controls = {key: value}
        moved.append(wd.native(q, ref.parameters(controls)))
        deltas.append(features(wd.reference(scene, old.parameters(controls))) - before)
    shift = jnp.stack(deltas)
    weight = mass / mass.sum()
    energy = jnp.sum(shift.reshape(len(probes), -1, 3, 3)**2, axis=-1)
    mse = np.asarray(jnp.sum(energy * weight[None, :, None], axis=1).mean(0))
    if not np.all(np.isfinite(mse) & (mse > 0.)):
        raise ValueError("Degenerate reference response")
    return (q, jnp.stack(moved), shift + reset, weight), mse


def summary(data, mse, coefficients):
    scores = {}
    for name, pair in coefficients.items():
        scaled = np.asarray(errors(jnp.array(pair), *data)) / mse
        scores[name] = dict(mix=float(scaled.mean()), metrics=dict(zip(ok_train.METRICS, scaled.mean(0).tolist())),
                            edits=scaled.mean(1).tolist())
    return scores


def swatches(coefficients):
    """Same XYZ colors for every model. Measure changes in common coordinates."""
    axes = []
    for key, amounts in wd.edits():
        for ev in (-6., -3., 0., 3.):
            for sat in (.1, .5, 1., 1.5):
                i = next(i for i in range(6) if wd.spec.warp_name(
                    "midpoint_density" if "midpoint" in key else "radial_density", i) == key)
                hue = np.radians(30. + 60. * i + (30. if "midpoint" in key else 0.))
                j = wd.spec.neutral(203. * 2.**ev)
                axes.append((key, amounts, ev, sat, [j, j * sat * np.cos(hue), j * sat * np.sin(hue)]))
    scene = model.leave(jnp.asarray([row[4] for row in axes]))
    # Report native JMh and the original H–K magnitude on the same scene output.
    def measures(rgb):
        xy = np.asarray(rgb @ linear.AP1_TO_XYZ_D65.T)
        q, cam = map(np.asarray, (model.enter(rgb), chart.enter(rgb)))
        m = np.hypot(q[:, 1], q[:, 2])
        h = np.degrees(np.arctan2(q[:, 2], q[:, 1]))
        hk = np.sqrt(cam[:, 0]**2 + old.spec.HK * np.hypot(cam[:, 1], cam[:, 2]))
        return np.column_stack((xy[:, 1], q[:, 0], m, h, hk, np.min(rgb, axis=1)))
    base = measures(scene)
    rows = []
    for key, value in PROBES:
        indices = [i for i, (k, amounts, *_) in enumerate(axes) if k == key and value in amounts]
        colors = scene[np.array(indices)]
        controls = {key: value}
        probes = {"original": measures(wd.reference(colors, old.parameters(controls)))}
        for name, pair in coefficients.items():
            probes[name] = measures(wd.edit(colors, ref.parameters(controls), jnp.asarray(pair)))
        for n, i in enumerate(indices):
            changes = {}
            for name, values in probes.items():
                delta = values[n] - base[i]
                delta[3] = (delta[3] + 180.) % 360. - 180.
                changes[name] = dict(zip(("Y", "J", "M", "hue", "HK"), delta[:5].tolist()),
                                     min_ap1=float(values[n, 5]))
            rows.append(dict(key=key, amount=value, ev=axes[i][2], saturation=axes[i][3],
                             before=base[i].tolist(), changes=changes))
    return rows


def calibrate(args):
    source = xyz.load_chart(args.chart)
    weights, meta = b22_weights.load_profile(args.profile, source)
    folds = []
    for subset in source.halves():
        take = subset & (weights > 0.)
        folds.append((source.pixels[take] @ linear.XYZ_D65_TO_AP1.T, weights[take]))
    train_data, mse = data_for(*folds[0])
    coefficients = train(train_data, mse)
    scores = summary(train_data, mse, coefficients)
    del train_data
    held, _ = data_for(*folds[1])
    holdout = summary(held, mse, coefficients)
    return dict(reference=old.CODE, base=ref.CODE, profile=meta, probes=PROBES, mse=mse.tolist(),
                coefficients=coefficients, train=scores, holdout=holdout,
                shortlist=shortlist(coefficients, holdout), swatches=swatches(coefficients))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("chart", "profile", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    run.save(args.output_dir, calibrate(args))
