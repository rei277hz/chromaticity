"""Replay the HDR steps in the audit through ACES 2.0's separate OCIO operations."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np
from PIL import Image, ImageDraw
import PyOpenColorIO as ocio

from . import charts as c, display_audit, render

AP0 = [.7347, .2653, 0., 1., .0001, -.077, .32168, .33767]


def apply(processor, values):
    result = np.array(values, dtype=np.float32, order="C", copy=True)
    processor.applyRGB(result)
    return result.astype(float)


def fixed(style, params, inverse=False):
    op = ocio.FixedFunctionTransform(style=style, params=params)
    if inverse:
        op.setDirection(ocio.TRANSFORM_DIR_INVERSE)
    return op


def split_hdr():
    # Get the actual clamp, limiting gamut, conversion matrices and post-encoding
    # from the same config as the blind packet. Split only the ACES rendering op.
    config = ocio.Config.CreateFromFile(render.review.ACES_CONFIG)
    view = config.getProcessor("ACEScg", "Rec.2100-PQ - Display",
                               "ACES 2.0 - HDR 1000 nits (Rec.2020)", ocio.TRANSFORM_DIR_FORWARD)
    ops = list(view.createGroupTransform())
    i, = [i for i, op in enumerate(ops) if isinstance(op, ocio.FixedFunctionTransform)
          and op.getStyle() == ocio.FIXED_FUNCTION_ACES_OUTPUT_TRANSFORM_20]
    params = list(ops[i].getParams())
    stages = dict(
        ap0=ocio.GroupTransform(transforms=ops[:i]),
        jmh=fixed(ocio.FIXED_FUNCTION_ACES_RGB_TO_JMH_20, AP0),
        tone_chroma=fixed(ocio.FIXED_FUNCTION_ACES_TONESCALE_COMPRESS_20, params[:1]),
        gamut=fixed(ocio.FIXED_FUNCTION_ACES_GAMUT_COMPRESS_20, params),
        linear_rgb=fixed(ocio.FIXED_FUNCTION_ACES_RGB_TO_JMH_20, params[1:], inverse=True),
        pq=ocio.GroupTransform(transforms=ops[i+1:]),
    )
    return view.getDefaultCPUProcessor(), {
        key: config.getProcessor(op).getDefaultCPUProcessor() for key, op in stages.items()
    }


def step(pq):
    return float(np.linalg.norm(np.diff(display_audit.perceptual(pq, True), axis=0)))


def blue_ramp(pair, processors, display, output):
    """Extend one measured AP1 difference linearly in both directions, with no PG in the path."""
    a, b = np.array(pair["scene"])
    scene = a + np.arange(-511, 513)[:, None] * (b - a)
    if scene.min() <= 0.:
        raise ValueError("The control must be entirely inside AP1")
    aces, peer = [display.codes(v, "ap1", scene) for v in c.HDR]
    np.testing.assert_allclose(aces[511:513], pair["original"], atol=1.e-6)
    tone = apply(processors["tone_chroma"], apply(processors["jmh"], apply(processors["ap0"], scene)))
    gamut = apply(processors["gamut"], tone)

    strips = np.repeat(np.stack([aces, peer]), 156, axis=0)
    (output / "blue-hdr.png").write_bytes(render.pq.encode(render.quantize(strips, True)))

    plot = Image.new("RGB", (1160, 718), "#fcfbf8")
    draw = ImageDraw.Draw(plot)
    ink, muted, teal, rust = "#152438", "#495b6c", "#007879", "#b34117"

    def label(x, y, text, size=16, color=ink, anchor="la"):
        draw.text((x, y), text, fill=color, font_size=size, anchor=anchor)

    def panel(y, title, curves, lo, hi, precision):
        label(96, y, title, 19)
        for index, (name, values, color) in enumerate(curves):
            if values.min() < lo or values.max() > hi:
                raise ValueError(f"{name} exceeds the graph limits")
            label(610+234*index, y, name, 17, color)
        y += 37
        for t in (0., .5, 1.):
            pos = y + 120 * t
            draw.line((96, pos, 1119, pos), fill="#d6dbde")
            label(85, pos, f"{hi-(hi-lo)*t:.{precision}f}", 15, muted, "rm")
        draw.line((607, y, 607, y+120), fill="#aebbc5")
        for _, values, color in curves:
            yy = y + (hi-values) * 120 / (hi-lo)
            draw.line([(x+96, v) for x, v in enumerate(yy)], fill=color, width=3)

    label(38, 21, "A smooth AP1 ramp through the blue transition", 28)
    label(38, 61, "All three scene channels change linearly. The center two samples reproduce the measured pair.", 17, muted)
    panel(102, "Scene input  /  AP1 blue", [("Linear RGB", scene[:, 2], ink)],
          scene[:, 2].min(), scene[:, 2].max(), 4)
    panel(296, "ACES 2.0  /  colorfulness M", [("After tone and chroma", tone[:, 1], teal),
          ("After gamut mapping", gamut[:, 1], rust)], 134., 142., 0)
    maximum = max(peer[:, 1].max(), aces[:, 1].max()) * 1023.
    panel(490, "Display green  /  PQ code on a 10-bit scale", [("OpenDRT v1.1.0", peer[:, 1]*1023., teal),
          ("ACES 2.0", aces[:, 1]*1023., rust)], 0., 100.*np.ceil(maximum / 100.), 0)
    for x in (1, 256, 512, 768, 1024):
        label(95+x, 663, str(x), 15, muted, "ma")
    label(607, 689, "Sample   /   Rec.2100 PQ, 1,000 nits", 16, muted, "ma")
    plot.save(output / "blue.png", icc_profile=display.profile)

    return dict(first=scene[0].tolist(), last=scene[-1].tolist(), samples=len(scene),
                peak_step={name: float(np.linalg.norm(np.diff(display_audit.perceptual(v, True), axis=0),
                                                       axis=1).max()) for name, v in zip(c.HDR, (aces, peer))})


def run(summary, output, display):
    view, processors = split_hdr()
    rows = {}
    lines = ["# ACES 2.0 HDR step replay", "",
             "These pairs come from the finest distinct float32 intervals in the AP1 audit. "
             "Each endpoint passes through the original 1,000-nit Rec.2020 PQ view and a replay "
             "with the rendering operation separated into OCIO fixed functions. "
             "The last column measures the largest discrepancy between the two paths at either endpoint "
             "in 10-bit code units. Splitting the operations can change float rounding.", "",
             "| Setting / panel | Scene RGB relative step | ΔM after tone and chroma | ΔM after gamut | "
             "Original ΔEITP | Split ΔEITP | Max code error |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label, panels in sorted(summary["panels"].items()):
        space, look, renderer = label.split("/")
        if (space, renderer) != ("ap1", "ACES_HDR"):
            continue
        for panel in c.PANELS:
            sample = panels[panel.name]
            valid = [p for p in sample.get("probe", []) if p["distinct_float32"]]
            if not valid:
                continue
            p = valid[-1]
            angles = np.array([p["start"], p["end"]])
            j, m = [col[sample["y"] - panel.top] for col in panel.levels()]
            scene = c.decode(c.compress(c.points(j, m, angles), c.LOOKS[look], space), space)
            stages = {}
            values = scene
            for name, processor in processors.items():
                values = stages[name] = apply(processor, values)
            original = np.clip(apply(view, scene), 0., render.pq.pq(1000.))
            split = np.clip(stages["pq"], 0., render.pq.pq(1000.))
            if not np.isclose(step(original), p["display_step"], atol=.001):
                raise ValueError(f"Could not reproduce the original display step {label} {panel.name}")
            error = float(1023. * np.max(np.abs(original - split)))
            key = f"{look} / {panel.name}"
            delta = {name: abs(values[1, 1] - values[0, 1]) for name, values in stages.items()
                     if name in ("jmh", "tone_chroma", "gamut")}
            rows[key] = dict(hues=angles.tolist(), scene=scene.tolist(), original=original.tolist(),
                             stages={name: values.tolist() for name, values in stages.items()},
                             original_step=step(original), split_step=step(split), delta_m=delta,
                             max_code_error=error)
            lines.append(f"| {key} | {p['relative_rgb_step']:.3g} | {delta['tone_chroma']:.4g} | "
                         f"{delta['gamut']:.4g} | {step(original):.4g} | {step(split):.4g} | {error:.3g} |")
    lines += ["", "Only interpret a split trace if it reproduces both original endpoints. "
              "The trace can localize a change to an operation. It cannot isolate an internal branch. "
              "The accompanying JSON includes the AP1 inputs and both endpoint values at every stage.", ""]
    output.mkdir(exist_ok=True, parents=True)
    ramp = blue_ramp(rows["full / lightness"], processors, display, output)
    lines += ["## Linear AP1 control", "",
              "Extend the two full-strength lightness samples in a straight line in AP1. "
              "All 1,024 RGB triples are positive and feed the display transforms directly. "
              "The PG model and its capacity table are outside this rendering path.", "",
              "![Display response to the AP1 ramp](blue.png)", "",
              f"Peak adjacent ΔEITP is {ramp['peak_step']['ACES_HDR']:.4g} for ACES 2.0 and "
              f"{ramp['peak_step']['OpenDRT_HDR']:.4g} for OpenDRT. "
              "The [HDR strips](blue-hdr.png) show ACES above OpenDRT at 1,000 nits in Rec.2100 PQ.", ""]
    (output / "aces.md").write_text("\n".join(lines))
    result = dict(study_id=summary["study_id"], ocio=ocio.__version__, traces=rows, control=ramp)
    (output / "aces.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--color", type=Path, required=True)
    parser.add_argument("--opendrt", type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.summary.read_text()), args.output_dir, render.Display(args.color, args.opendrt))
