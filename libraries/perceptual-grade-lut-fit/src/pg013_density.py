"""Sweep only the coefficient on M in the signed PG 0.1.3 Warp Density invariant."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("chart", "profile", "output-dir", "calibration", "color", "opendrt"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--frame", nargs=4)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--half", type=int, choices=(0, 1))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    lanes = cpu.partitions(28, 28, cpus_per_worker=2)
    os.sched_setaffinity(0, lanes[args.lane % len(lanes)])

import jax
import jax.numpy as jnp
import numpy as np

from . import alt_order_run as run, b20_short, b22_weights, jmh_density as warp, jmh_density_calibrate as fit
from . import jmh_density_scenes as scenes, jmh_scenes, linear, pg012_chart, review_render, xyz


EXTRA = tuple((key, amount) for key in dict.fromkeys(k for k, v in fit.PROBES)
              for amount in ((-10., -90., 10., 125.) if "_radial_" in key else (-.1, -1., .1, 1.)))


def grid(calibration):
    a, b = calibration["coefficients"]["linear"]
    if b or not np.isfinite(a) or round(a) != 55:
        raise ValueError("Expected the original calibration before the photographic audit")
    return np.array(sorted({*range(0, 121, 5), *range(35, 76), *range(125, 201, 25),
                            250, 300, 400, 500, 600, 800, 1000, 1500, 2000, 4000, 8000, 16000, a}), dtype=float)


def inputs(args, calibration):
    if args.frame:
        scene = jmh_scenes.sample(scenes.read_frame(args.frame)).reshape(-1, 3)
        return Path(args.frame[1]).name, scene, np.full(len(scene), 1. / len(scene))
    source = xyz.load_chart(args.chart)
    mass, meta = b22_weights.load_profile(args.profile, source)
    if (meta["weights_sha256"] != calibration["profile"]["weights_sha256"] or
            (source.size == 256 and source.digest != calibration["profile"]["chart_sha256"])):
        raise ValueError("Calibration and audit must use the same chart and photographic profile")
    subset = np.flatnonzero(source.halves()[args.half] & (mass > 0.))[args.part::args.parts]
    return f"{source.size}-{args.half}", source.pixels[subset] @ linear.XYZ_D65_TO_AP1.T, mass[subset]


def brightness(rgb):
    """Re-encode edited AP1 in PG 0.1 to test its H–K invariant independently of hue and gain matching."""
    cam = fit.chart.enter(rgb)
    return jnp.sqrt(cam[..., 0]**2 + warp.original.spec.HK * warp.radius(cam))


@jax.jit
def measure(a, q, moved, target, weights, masks, normalization):
    rgb = fit.model.leave(warp.compensate(q, moved, (a, 0.)))
    error = fit.features(rgb) - target
    d2 = jnp.sum(error.reshape(*error.shape[:-1], 3, 3)**2, axis=-1) / normalization
    edits = jnp.sum(d2 * weights[None, :, None], axis=1)
    # A mean distance check limits the influence of a few very large errors.
    distance = jnp.sum(jnp.sqrt(d2) * weights[None, :, None], axis=1).mean()
    strata = masks @ (weights * d2.mean(axis=(0, 2)))
    drift = brightness(rgb) - brightness(fit.model.leave(q))
    hk = jnp.sum(drift**2 * weights, axis=1)
    hk_strata = masks @ (weights * (drift**2).mean(0))
    return edits, distance, strata, hk, hk_strata


@jax.jit
def render(q, moved, a):
    return fit.model.leave(warp.compensate(q, moved, (a, 0.)))


def display_scores(scene, q, moved, calibrated, color, opendrt, probes):
    """Compare displayed edit deltas before JPEG quantization at the original exposure."""
    processors = review_render.processors(color)
    values = np.array(sorted({0., 20., 30., 35., 38., 40., 42., 44., 45., 46., 48., 50., 52., 54.,
                              55., calibrated, 56., 58., 60., 62., 66., 70., 75., 85., 105., 150.}))

    def views(rgb):
        return np.stack([b20_short.oklab(255. * scenes.project(
            rgb.reshape(-1, 3), view, processors, opendrt)).reshape(rgb.shape) for view in scenes.VIEWS])

    reference = np.stack([warp.reference(scene, warp.original.parameters({k: v})) for k, v in probes])
    target = views(reference) - views(warp.reference(scene, warp.original.parameters()))[:, None]
    reset = views(fit.model.leave(q))[:, None]
    at55 = views(render(q, moved, 55.))
    errors, changes = [], []
    for a in values:
        edited = at55 if a == 55. else views(render(q, moved, a))
        errors.append(np.sum((edited - reset - target)**2, axis=-1).mean(-1))
        # Per-sample differences against 55 are descriptive, not human votes.
        delta = np.linalg.norm(edited - at55, axis=-1)
        changes.append(np.stack([np.mean(delta**2, axis=(1, 2)), np.max(delta, axis=(1, 2)),
                                 np.mean(delta >= b20_short.DISTANCE, axis=(1, 2))], axis=-1))
    return dict(display_grid=values, views=scenes.VIEWS, display_errors=errors, changes=changes)


def sweep(scene, mass, calibration, probes, *, color=None, opendrt=None):
    data, energy = fit.data_for(scene, mass, probes)
    norm = np.asarray(calibration["mse"])
    values = grid(calibration)
    y = scene @ linear.AP1_TO_XYZ_D65[1]
    signed = np.any(scene < 0., axis=1)
    masks = np.array([~signed, signed, y < .02, (y >= .02) & (y < 1.), y >= 1.], dtype=float)
    rows = [measure(a, *data, masks, norm) for a in values]
    edits, distance, strata, hk, hk_strata = (np.stack(v) for v in zip(*rows, strict=True))
    if not all(np.isfinite(v).all() for v in (edits, distance, strata, hk, hk_strata)):
        raise ValueError("Nonfinite response mismatch")
    # Each shard normalizes its own mass. Preserve the original total so
    # partial chart results can be recombined without changing the objective.
    extra = {} if color is None else display_scores(scene, *data[:2], calibration["coefficients"]["linear"][0],
                                                   color, opendrt, probes)
    return dict(values=values, mass=mass.sum(), count=len(scene), edits=edits, hk=hk, hk_strata=hk_strata,
                distance=distance, strata=strata, coverage=masks @ data[-1], energy=energy / norm, **extra)


if __name__ == "__main__":
    calibration = run.read(args.calibration)
    name, scene, mass = inputs(args, calibration)
    result = sweep(scene, mass, calibration, fit.PROBES, color=args.color, opendrt=args.opendrt)
    if args.frame:
        # Keep new slider amounts entirely separate from the historical score.
        check = sweep(scene, mass, calibration, EXTRA, color=args.color, opendrt=args.opendrt)
        result.update({"extra_" + k: check[k] for k in ("edits", "hk", "display_errors", "changes")})
        result["extra_probes"] = json.dumps(EXTRA)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_dir / "sweep.npz", source=name, part=args.part, parts=args.parts, **result)
