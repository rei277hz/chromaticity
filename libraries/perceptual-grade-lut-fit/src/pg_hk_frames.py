"""Screen the pinned corpus and render a three-way review at native size."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from . import cpu
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    for name in ("output-dir", "color", "opendrt", "selection"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--frame", action="append", type=Path)
    parser.add_argument("--lane", type=int)
    args = parser.parse_args()
    lanes = cpu.partitions(20, 20, cpus_per_worker=1)
    os.sched_setaffinity(0, lanes[args.lane % len(lanes)])

import numpy as np
from PIL import Image

from . import b20_render, b20_short, b21_render, b22_weights, jmh_control_scenes as screen
from . import jmh_density_scenes as photos, jmh_scenes, linear, pg012_reference as ref
from . import pg_hk as hk, pg_hk_edits, pg_hk_select, pg013_toning, review_render as display


def read_frame(path, pins):
    pin = pins[path.name]
    if display.fingerprint(path) != pin["sha256"]:
        raise ValueError(f"Unexpected image content in {path.name}")
    matrix = b20_render.E_GAMUT_TO_XYZ if pin["cohort"] == "SRIC" else b21_render.AP0_TO_XYZ
    return b20_render.read_xyz(path, matrix) @ linear.XYZ_D65_TO_AP1.T


def evidence(labs, visibility, design):
    baseline = screen._evidence(*visibility(labs["original"], labs[design.BASELINE]))
    differences = {}
    for a, b in design.PAIRS:
        delta = np.linalg.norm(labs[a] - labs[b], axis=-1)
        differences[a + "/" + b] = dict(screen._evidence(*visibility(labs[a], labs[b])),
                                        rms=float(np.sqrt(np.mean(delta**2))),
                                        p995=float(np.percentile(delta, 99.5)))
    return dict(baseline=baseline, differences=differences)


def evaluate(pixels, edit, level, design):
    if design is pg013_toning:
        theta = design.parameters(edit["slot"], level)
        render = design.isolated
    else:
        theta = ref.parameters({edit["key"]: edit["amounts"][level - 1]})
        def render(block, values):
            return hk.isolated(block, values, edit["group"] == "Tone")
    n = 65536
    out = np.empty((len(design.LAWS), len(pixels), 3), np.float32)
    for start in range(0, len(pixels), n):
        block = pixels[start:start+n]
        padded = np.pad(block, ((0, n - len(block)), (0, 0)), mode="edge")
        out[:, start:start+n] = np.asarray(render(padded, theta))[:, :len(block)]
    return out


def preview(scene, processors, executable, design):
    h, w, _ = scene.shape
    size = (round(256 * w / max(w, h)), round(256 * h / max(w, h)))
    pixels = jmh_scenes._thumbnail(scene, size)

    def labs(values, look):
        codes = photos.project(values.reshape(-1, 3), look, processors, executable)
        return b20_short.oklab(np.rint(255. * codes).reshape(-1, size[1], size[0], 3))

    originals = {v: labs(pixels, v)[0] for v in design.VIEWS}
    rows = []
    for edit in design.edits():
        look = edit["look"]
        images = dict(zip(design.LAWS, labs(evaluate(pixels, edit, 2, design), look), strict=True))
        images["original"] = originals[look]
        rows.append(evidence(images, lambda a, b: screen._visibility(a, b, w), design))
    return rows


def brightness(pixels, edit, level):
    """Signed J changes on the same stratified input pixels from each native scene."""
    from . import pg012_model
    before = np.asarray(pg012_model.enter(pixels))[..., 0]
    after = np.asarray(pg012_model.enter(evaluate(pixels, edit, level, pg_hk_edits)))[..., 0]
    def summary(delta):
        return dict(mean=float(delta.mean()), mean_abs=float(np.abs(delta).mean()),
                    p995_abs=float(np.percentile(np.abs(delta), 99.5)))
    changes = {law: summary(j - before) for law, j in zip(hk.LAWS, after, strict=True)}
    for a, b in hk.PAIRS:
        changes[a + "/" + b] = summary(after[hk.LAWS.index(a)] - after[hk.LAWS.index(b)])
    return changes


def replay(scene, edit, output, processors, executable, icc, design):
    h, w, _ = scene.shape
    pixels = scene.reshape(-1, 3)
    output.mkdir()
    def save(name, values):
        codes = np.empty((len(values), 3), np.uint8)
        n = 524288
        for start in range(0, len(values), n):
            rgb = photos.project(values[start:start+n], edit["look"], processors, executable)
            codes[start:start+n] = np.rint(255. * rgb)
        path = output / (name + ".jpg")
        Image.fromarray(codes.reshape(h, w, 3)).save(path, quality=100, subsampling=0, icc_profile=icc)
        return screen._reduced(path)

    original = save("original", pixels)
    levels = {}
    for level in (2, 1):
        rendered = evaluate(pixels, edit, level, design)
        images = {law: save(law + str(level), values) for law, values in zip(design.LAWS, rendered, strict=True)}
        del rendered
        levels[str(level)] = evidence(dict(images, original=original), b21_render.visibility, design)
        if design is pg_hk_edits:
            levels[str(level)]["delta_j"] = brightness(jmh_scenes.sample(scene).reshape(-1, 3), edit, level)
    return dict(edit=edit, width=w, height=h, levels=levels)


def main(args):
    design = pg_hk_select.STUDIES[args.study]
    pins = b22_weights.corpus()["frames"]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    processors = display.processors(args.color)
    icc = (args.color / "icc/srgb_rec709_display.icc").read_bytes()
    edits = list(design.edits())
    selected = None if not args.selection else json.loads(args.selection.read_text())["selected"]
    result = {}
    for path in args.frame:
        if selected is None:
            result[path.name] = preview(read_frame(path, pins), processors, args.opendrt, design)
        elif path.name in selected:
            edit = edits[selected[path.name]["slot"]]
            result[path.name] = replay(read_frame(path, pins), edit, output / path.name, processors, args.opendrt, icc,
                                       design)
    (output / "result.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(args)
