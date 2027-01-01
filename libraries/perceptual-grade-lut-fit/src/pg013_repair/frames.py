"""Screen exact quantized display samples in every potentially changed native 4×4 block."""
import argparse
import json
import os
from pathlib import Path


def arguments(replay=False):
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    parser = argparse.ArgumentParser()
    for name in ("color", "opendrt", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    if replay:
        parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--input", action="append", nargs=2, required=True)
    args = parser.parse_args()
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpus[(2 * args.lane + i) % len(cpus)] for i in range(2)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args


if __name__ == "__main__":
    args = arguments()

import jax
import jax.numpy as jnp
import numpy as np

from .. import b20_render, b20_short, b21_render, b22_weights, b27_hdr as pq, linear, review_render
from ..pg013_hue import coverage, render
from . import model, study


def source(name, path):
    if name in study.CHARTS:
        return coverage.source(name, path)[0]
    pin = b22_weights.corpus()["frames"][name]
    if review_render.fingerprint(path) != pin["sha256"]:
        raise ValueError(f"Unexpected image content in {name}")
    matrix = b20_render.E_GAMUT_TO_XYZ if pin["cohort"] == "SRIC" else b21_render.AP0_TO_XYZ
    return b20_render.read_xyz(path, matrix) @ linear.XYZ_D65_TO_AP1.T


def batches(pixels):
    n = 65536
    for start in range(0, len(pixels), n):
        block = pixels[start:start+n]
        yield slice(start, start + len(block)), np.pad(block, ((0, n-len(block)), (0, 0)), mode="edge")


@jax.jit
def mask(pixels):
    q = model.pg.enter(pixels)
    j, a, b = q.T
    m = jnp.hypot(a, b)
    h = jnp.rad2deg(jnp.arctan2(b, a))
    # All four settings are identity below the earliest knee. Include a guard
    # for floating-point evaluation of the knee in the fused Output kernel.
    active = [m > .79999999 * model.pg.capacity(h, j, g) for g in study.GAMUTS]
    return jnp.stack([*active, j < 0., j == 0., j > model.spec.neutral(10000.)], axis=-1)


def affected(scene):
    flat = scene.reshape(-1, 3)
    flags = np.empty((len(flat), 6), bool)
    for span, block in batches(flat):
        flags[span] = np.asarray(mask(block))[:span.stop-span.start]
    return flags.reshape(*scene.shape[:2], 6)


def output(scene, gamut, density, role):
    api = model.evaluator({"high": model.HIGH, "p2": model.P2, "p12": model.P12,
                           "p12_matched": model.P12}[role])
    settings = dict(compression_density=density)
    if role == "p12_matched":
        settings["protection"] = model.MATCHED_12
    flat = scene.reshape(-1, 3)
    result = np.empty_like(flat)
    for span, block in batches(flat):
        result[span] = api.evaluate_stack(block, [], space="ACEScg", gamut=gamut,
                                          output=settings)[:span.stop-span.start]
    return result.reshape(scene.shape)


def sparse(scene, active):
    """A block includes all its neighbors even if only one sample could change."""
    height, width = active.shape
    shape = ((height + 3)//4, (width + 3)//4)
    padded = np.pad(active, ((0, 4*shape[0]-height), (0, 4*shape[1]-width)))
    indices = np.where(padded.reshape(shape[0], 4, shape[1], 4).any(axis=(1, 3)))
    y, x = (4*i[:, None] + np.arange(4) for i in indices)
    valid = (y[:, :, None] < height) & (x[:, None, :] < width)
    pixels = scene[np.minimum(y, height-1)[:, :, None], np.minimum(x, width-1)[:, None, :]]
    return pixels, valid, indices, shape


def reduce_blocks(codes, valid, hdr):
    light = pq._NITS[codes] if hdr else codes
    avg = (light * valid[..., None]).sum(axis=(1, 2)) / valid.sum(axis=(1, 2))[:, None]
    if hdr:
        return pq.pq(avg @ pq._RGB_LMS.T) @ pq._LMS_ICTCP.T
    return b20_short.oklab(avg / 257.)


def screen(scene, display):
    flags = affected(scene)
    counts = dict(zip((*study.GAMUTS, "negative_j", "zero_j", "above_10000"),
                      flags.sum(axis=(0, 1)).tolist(), strict=True))
    rows = []
    for i, gamut in enumerate(study.GAMUTS):
        if not counts[gamut]:
            continue
        pixels, valid, indices, shape = sparse(scene, flags[..., i])
        # Even if every active block changes, neither threshold can be met.
        if len(pixels) < min(.005 * np.prod(shape), 128):
            continue
        for density in study.DENSITIES:
            labs = {v: {} for v in study.VIEWS}
            for role in study.ROLES:
                mapped = output(pixels, gamut, density, role)
                for view in study.VIEWS:
                    hdr = view.endswith("_HDR")
                    codes = render.quantize(display.codes(view, "ap1", mapped), hdr)
                    labs[view][role] = reduce_blocks(codes, valid, hdr)
            for view, colors in labs.items():
                visibility = pq.visibility if view.endswith("_HDR") else b21_render.visibility
                for match, (a, b, _) in enumerate(study.MATCHES):
                    delta = np.zeros((*shape, 3))
                    delta[indices] = colors[a] - colors[b]
                    frame, local = visibility(delta, 0. * delta)
                    if study.eligible(frame, local):
                        rows.append(dict(gamut=gamut, view=view, density=density, match=match,
                                         frame=frame, local=local))
    return dict(size=list(scene.shape[1::-1]), counts=counts, eligible=rows)


if __name__ == "__main__":
    display = render.Display(args.color, args.opendrt)
    results = {name: screen(source(name, Path(path)), display) for name, path in args.input}
    (args.output_dir / "summary.json").write_text(json.dumps(dict(
        pipeline=display.pipeline, atlas=model.pg.calibration_sha256(), sources=results), allow_nan=False))
