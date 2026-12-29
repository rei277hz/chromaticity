"""Render matched frames and validation swatches for flagged Linear fits."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

import jax
import numpy as np
from PIL import Image, PngImagePlugin

from . import b20_render, b22_fit, b26_opendrt, linear, pg01_model as model, xyz


_DESIGN = model.design()
_VIEW = jax.jit(b26_opendrt.display_linear)
_XYZ_TO_709 = np.linalg.inv(linear.REC709_TO_XYZ_D65)
_BATCH = 65536
_ROLES = ("current", "widened")


def frame_xyz(path):
    """Keep the complete frame and filter signed scene light before grading."""
    pixels = b20_render.read_xyz(path)
    h, w = pixels.shape[:2]
    scale = 1280 / max(h, w)
    if scale >= 1.:
        return pixels
    size = (round(w * scale), round(h * scale))
    return np.stack([np.asarray(Image.fromarray(channel.astype(np.float32)).resize(size, Image.Resampling.BOX))
                     for channel in np.moveaxis(pixels, -1, 0)], axis=-1)


def predict(pixels, example, mode):
    """Apply the report matrix once, including edits outside the production ranges."""
    theta = np.array(example["theta"], dtype=float)
    matrix = np.asarray(example["matrix"], dtype=float)
    if theta.shape != _DESIGN.reset.shape or matrix.shape != (3, 3):
        raise ValueError("Expected a full PG control vector and a 3×3 XYZ matrix")
    theta[:9] = _DESIGN.reset[:9]
    transform = linear.XYZ_D65_TO_AP1 @ matrix
    flat = pixels.reshape(-1, 3)
    result = np.empty(flat.shape, dtype=float)
    # Use a common tile size for every grade, chart and frame.
    for start in range(0, len(flat), _BATCH):
        block = flat[start:start + _BATCH] @ transform.T
        padded = np.pad(block, ((0, _BATCH - len(block)), (0, 0)))
        graded, _ = model.render(theta, padded, mode=mode, design=_DESIGN)
        result[start:start + len(block)] = np.asarray(graded)[:len(block)]
    return result.reshape(pixels.shape)


def srgb(values, mode):
    """Display-grade XYZ already includes the view. Open XYZ gets OpenDRT for preview."""
    if mode == "aces":
        rgb = values @ _XYZ_TO_709.T
    elif mode == "xyz":
        rgb = np.asarray(_VIEW(values @ linear.XYZ_D65_TO_AP1.T))
    else:
        raise ValueError("Expected xyz or aces")
    if not np.isfinite(rgb).all():
        raise ValueError("Nonfinite Linear preview")
    rgb = np.clip(rgb, 0., 1.)
    code = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1. / 2.4) - .055)
    return np.rint(255. * code).astype(np.uint8)


def save_png(path, pixels):
    info = PngImagePlugin.PngInfo()
    info.add(b"sRGB", bytes([0]))
    Image.fromarray(pixels).save(path, pnginfo=info)
    return path.name


def swatches(folder, mode, examples, chart, target, mass):
    """Show both ends of the change in photo-weighted validation error."""
    support = np.flatnonzero(mass > 0.)
    expected = target[support]
    outputs = [predict(chart.pixels[support], example, mode) for example in examples]
    reference = xyz.reference_ucs(expected)
    losses = [np.sum((xyz.reference_ucs(row) - reference)**2, axis=1) for row in outputs]
    delta = mass[support] * (losses[0] - losses[1])
    order = np.argsort(-delta, kind="stable")
    # Read left to right, from greatest improvement to greatest regression.
    selected = np.r_[order[:6], order[max(6, len(order) - 6):]]
    rows = np.stack([row[selected] for row in (expected, *outputs)])
    strip = srgb(rows, mode).repeat(96, axis=0).repeat(96, axis=1)
    return dict(file=save_png(folder / "validation.png", strip), rows=["target", *_ROLES],
                columns=[dict(x=int(support[i] % chart.size), y=int(support[i] // chart.size),
                              weighted_loss_reduction=float(delta[i])) for i in selected])


def render(args):
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    cases = [case for case in json.loads(args.report.read_text())["cases"] if case["flagged"]]
    manifest = dict(view=model.VIEW, encoding="8-bit sRGB PNG", frames={}, cases=[])
    targets = {(grade, mode): Path(path) for grade, mode, path in args.target}
    if cases:
        frames = {label: frame_xyz(Path(path)) for label, path in args.frame}
        manifest["frames"] = {label: Path(path).name for label, path in args.frame}
    for case in cases:
        grade, mode = case["grade"], case["mode"]
        examples = case["examples"]
        labels = dict(zip(_ROLES, (row["label"] for row in examples), strict=True))
        chart, target, mass, _ = b22_fit.inputs(args.validation, targets[grade, mode],
                                                args.profile, mode, "photo", 512)
        folder = output / grade
        folder.mkdir()
        strip = swatches(folder, mode, examples, chart, target, mass)
        images = {}
        for label, pixels in frames.items():
            images[label] = {}
            for role, example in zip(_ROLES, examples, strict=True):
                rgb = srgb(predict(pixels, example, mode), mode)
                images[label][role] = save_png(folder / f"{label}-{role}.png", rgb)
        manifest["cases"].append(dict(grade=grade, mode=mode, directory=grade, labels=labels,
                                      images=images, swatches=strip))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "validation", "profile", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--target", action="append", nargs=3, required=True)
    parser.add_argument("--frame", action="append", nargs=2, required=True)
    render(parser.parse_args())


if __name__ == "__main__":
    main()
