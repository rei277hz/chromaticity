"""Build and measure the decoded capacity candidates for one study gamut."""
import argparse
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rays", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lane", type=int, required=True)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, [cpus[(2 * args.lane + i) % len(cpus)] for i in range(2)])

import jax
import jax.numpy as jnp
import numpy as np

from . import b16_cone as grid, linear, ok_jmh, ok_model, pg013_spec as spec
from . import pg013_gamut_atlas as atlas, pg013_gamut_rays as rays


def _location(samples, index):
    return dict(hue=float(samples["hue"][index] % 360.), u=float(samples["u"][index]))


def loss(samples, reference, actual):
    """Both inputs are reciprocal radii. Exclude infinite reference radii explicitly."""
    finite = reference > 0.
    error = np.where(finite, 1. - reference / actual, np.nan)
    worst, excess = np.nanargmax(error), np.nanargmin(error)
    slices = error[-len(rays.NITS) * len(rays.HUES):].reshape(len(rays.NITS), -1)
    exposures = {str(n): dict(max_loss=float(np.nanmax(row)), p99_loss=float(np.nanpercentile(row, 99.)),
                              unbounded=int(np.isnan(row).sum()))
                 for n, row in zip(rays.NITS, slices, strict=True)}
    return dict(finite=int(finite.sum()), max_loss=float(error[worst]), worst=_location(samples, worst),
                exposures=exposures,
                p99_loss=float(np.nanpercentile(error, 99.)),
                uniform_p99=float(np.nanpercentile(error[:65536], 99.)),
                uniform_mean=float(np.nanmean(error[:65536])),
                overestimate=float(max(0., -error[excess])), excess_at=_location(samples, excess))


def _rgb_fraction(rgb):
    return rgb.min(axis=-1) / np.maximum(np.abs(rgb).max(axis=-1), 1.e-300)


def _rgb_audit(samples, inv, rgb):
    # Independently decode the interior rows through the signed PG evaluator.
    # The analytical black and asymptotic rows have no finite nonzero J.
    u, hue = samples["u"], samples["hue"]
    mask = (u > 0.) & (u < 1.)
    r = .5 * u[mask] / (1. - u[mask])
    j = 100. * (r / spec.WHITE_RESPONSE)**spec.GAMMA
    m = r * rays.GAIN / inv[mask]
    a = np.deg2rad(hue[mask])
    points = np.column_stack((j, m * np.cos(a), m * np.sin(a)))
    values = np.asarray(ok_jmh.leave(points)) @ (rgb @ linear.AP1_TO_XYZ_D65).T
    floor = _rgb_fraction(values)
    i = np.flatnonzero(mask)[floor.argmin()]
    return dict(minimum_rgb=float(floor.min()), rgb_at=_location(samples, i))


@partial(jax.jit, static_argnums=3)
def _sweep(table, points, knee, shipping):
    density = jnp.asarray(atlas.DENSITIES)[None, :, None]
    strength = jnp.linspace(0., 1., 17)[None, None, :]
    return ok_model.relative_chroma(
        points[:, None, None, :], knee[:, None, None], density, strength,
        lambda h, j: atlas.capacity(table, h, j, jnp, shipping))


def _response(table, samples, rgb, shipping):
    # Independent combinations of hue, lightness, Shoulder extremes, input
    # fractions and both signs of J. Include exact zero and below-knee bypass.
    h = samples["hue"][:4096]
    u = samples["u"][:4096]
    r = .5 * u / (1. - u)
    j = 100. * (r / spec.WHITE_RESPONSE)**spec.GAMMA
    j[::2] *= -1.
    rng = np.random.default_rng(128)
    knee = rng.choice([0., .1, .65, spec.KNEE_MAX], len(h))
    x = rng.choice([0., .05, .64999, .65001, .9999, 1., 1.01, 2., 50., 1.e5], len(h))
    m = x * atlas.capacity(table, h, j, shipping=shipping)
    a = np.deg2rad(h)
    p = np.column_stack((j, m * np.cos(a), m * np.sin(a)))
    p[0] = [0., -3., 4.]
    out = np.asarray(_sweep(table, p, knee, shipping))
    if not np.isfinite(out).all() or not np.all(np.sign(out[..., 0]) == np.sign(p[:, None, None, 0])):
        raise ValueError("Nonfinite output or lightness sign change")
    np.testing.assert_allclose(out[:, :, 0] - p[:, None], 0., atol=0.)
    bypass = x <= knee
    bypass[0] = False
    np.testing.assert_allclose((out - p[:, None, None])[bypass], 0., atol=0.)
    np.testing.assert_allclose(out[0, :, :, 1:] - p[0, 1:] * np.linspace(1., 0., 17)[:, None], 0., atol=1.e-14)
    radius = np.hypot(out[..., 1], out[..., 2])
    changes = np.diff(radius, axis=2) / np.maximum(radius[:, :, :1], 1.e-100)
    valid = np.abs(out[..., 0]) <= rays.MAX_J
    changes = np.where(valid[..., 1:] & valid[..., :-1], changes, 0.)
    final = out[..., -1, :][(p[:, None, 0] > 0.) & valid[..., -1]]
    floor = _rgb_fraction(np.asarray(ok_jmh.leave(final)) @ (rgb @ linear.AP1_TO_XYZ_D65).T)
    return dict(inputs=len(h), steps=17, full_strength_rgb=float(floor.min()),
                outside=int((~valid).sum()), tested_lookups=valid.size,
                max_rise={str(d): float(changes[:, k].max(initial=0.)) for k, d in enumerate(atlas.DENSITIES)})


def measure(samples, rgb, mode, layout, values, shipping):
    storage = atlas.encode(values, layout)
    table = atlas.decode(storage)
    h, u = samples["hue"], samples["u"]
    inv = rays.GAIN / grid._ratio(table, h, u, np) if shipping else rays.GAIN * atlas.reciprocal(table, h, u)
    target = loss(samples, samples[mode], inv)
    metrics = atlas.audit(table, shipping)
    response = _response(table, samples, rgb, shipping)
    metrics.update(_rgb_audit(samples, inv, rgb))
    # A finite probe failure excludes a candidate even if the slope audit passes.
    contained = (target["overestimate"] <= 1.e-10 and metrics["minimum_rgb"] >= -1.e-10
                 and response["full_strength_rgb"] >= -1.e-10)
    for d, rise in response["max_rise"].items():
        if rise > 1.e-10 and metrics["margins"][d] >= 0.:
            raise ValueError(f"Response contradicts cell bounds at Density {d}")
    metrics.update(contained=contained, response=response, target=target,
                   rgb_loss=loss(samples, samples["true"], inv),
                   rounding=float(np.abs(values[:, 3:] / table[:, 3:] - 1.).max()),
                   bytes=sum(v.nbytes for v in storage.values()),
                   decoded_sha256=sha256(table.astype("<f4").tobytes()).hexdigest())
    return metrics, storage


def study(args):
    meta = json.loads((args.rays / "rays.json").read_text())
    name = meta["gamut"]
    rgb = np.asarray(meta["xyz_d65_to_rgb"])
    with np.load(args.rays / "samples.npz", allow_pickle=False) as source:
        samples = dict(source)
    reference = np.load(args.reference, allow_pickle=False)
    model = json.loads(args.model.read_text())
    sha = sha256(args.reference.read_bytes()).hexdigest()
    if (sha != model["cone_sha256"] or model["code"] != spec.MODEL or model["space"] != "jmh"
            or reference.dtype != np.float32 or reference.shape != (3, 33, 99)):
        raise ValueError("Mismatched production JMh calibration")
    meta.update(production_sha256=sha, inner_cost=loss(samples, samples["true"], samples["inner"]))
    results, tables = {}, {}

    def record(key, mode, layout, values):
        result, stored = measure(samples, rgb, mode, layout, values, key == "shipping")
        results[key] = dict(result, layout=layout, boundary=mode)
        for field, data in stored.items():
            tables[key + "__" + field] = data
        return result

    if name in grid.GAMUTS:
        record("shipping", "true", "fp32", reference[grid.GAMUTS.index(name)].astype(float))
    for mode in ("true", "inner"):
        for layout, count in atlas.LAYOUTS.items():
            key = mode + "_" + layout
            guides, calibration = samples[mode + "_hues"], samples[mode + "_grid"]
            if mode == "true" and (np.any(calibration == 0.) or meta["unbounded"]["count"]):
                continue
            values = atlas.calibrate(guides, calibration, count)
            base = record(key, mode, layout, values)
            if base["recommended"] != [-.7, 1.] or not base["contained"]:
                record(key + "_smooth", mode, layout, atlas.smooth(guides, calibration, count))
    args.output_dir.mkdir(exist_ok=True, parents=True)
    np.savez(args.output_dir / "tables.npz", **tables)
    (args.output_dir / "metrics.json").write_text(json.dumps(dict(geometry=meta, candidates=results),
                                                           indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    study(args)
