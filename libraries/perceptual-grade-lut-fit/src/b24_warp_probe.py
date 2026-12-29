"""Trace Cyan Hue through the B24-C2 preview on signed-blue pixels."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

from tests.support import oracle

from . import b24_frames as frames, b24_study as study, review_render as render


def hue(q):
    return np.rad2deg(np.arctan2(q[..., 2], q[..., 1])) % 360.


def trace(xyz, processors, opendrt):
    source = study.appearance(xyz)
    c0 = np.hypot(source.q[:, 1], source.q[:, 2])
    inverse_ap1 = np.linalg.inv(study.AP1).T
    rows = []
    for hue_edit in (-20, 0, 20):
        settings = dict(ui_warp_radial_hue_offset_cyan=hue_edit)
        opened = oracle.run(xyz, settings)
        chart = study.appearance(opened)
        h, a, b = chart.q.T
        ap1 = opened @ study.AP1.T
        positive = np.maximum(ap1, 0.)
        visible = study.appearance(positive @ inverse_ap1)
        c = np.hypot(a, b)
        delta_hue = (hue(chart.q) - hue(source.q) + 180.) % 360. - 180.
        row = dict(
            hue_edit=hue_edit,
            median_hue_change=float(np.median(delta_hue)),
            max_ja_error=float(np.max(abs(chart.ja - source.ja))),
            max_relative_chroma_error=float(np.max(abs(c / c0 - 1.))),
            max_hk_error=float(np.max(abs(h - source.q[:, 0]))),
            median_signed_y=float(np.median(opened[:, 1])),
            median_positive_ap1=np.median(positive, axis=0).tolist(),
            blue_only=int(np.count_nonzero((positive[:, :2] == 0.).all(axis=1) & (positive[:, 2] > 0.))),
            median_positive_hk=float(np.median(visible.q[:, 0])),
            output={},
        )
        for name, density in (("bypass", None), ("c2", 0.), ("c2_dark", .35)):
            # Both open and limited-bypass modes leave Output out of the result.
            out = opened if density is None else oracle.run(xyz, settings | dict(
                ui_mode=2, ui_compression_strength=1., ui_compression_knee=.65, ui_compression_density=density))
            rgb = out @ study.AP1.T
            measurements = dict(median_y=float(np.median(out[:, 1])))
            for view in frames.VIEWS:
                codes = render.display_codes(view, rgb, processors, opendrt)
                # Both views return Rec.709 with the SDR gamma 2.4 transfer.
                y = (np.clip(codes, 0., 1.).astype(float)**2.4) @ [.2126, .7152, .0722]
                measurements[view] = float(np.median(y))
            row["output"][name] = measurements
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("blue", "color", "opendrt", "output-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    scene = frames.read(args.blue)
    processors = render.processors(args.color)
    report = {}
    lines = [
        "# Cyan Hue on signed blue", "",
        "Only Cyan Hue is edited. Clip Negative is off. C2 uses full Strength and Knee 0.65 in Forward AP1.",
        "Y after display rendering is linear Rec.709 with display white at 1.", "",
    ]
    for area, ((x, y, w, h), _) in study.REGIONS["blue"].items():
        crop = scene[y:y+h, x:x+w]
        signed = crop[study.appearance(crop).ja < 0.]
        rows = trace(signed, processors, args.opendrt)
        report[area] = dict(count=len(signed), rows=rows)
        lines.extend([
            f"## {area.title()} · {len(signed):,} negative-J_A pixels", "",
            "| Cyan Hue | Actual hue shift | Positive AP1 B | Positive HK | Blue-only pixels | ACES bypass Y | ACES C2 Y | ACES C2 Y at Density +0.35 | OpenDRT bypass Y | OpenDRT C2 Y |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in rows:
            off, c2 = row["output"]["bypass"], row["output"]["c2"]
            lines.append(
                f"| {row['hue_edit']:+d}° | {row['median_hue_change']:+.2f}° | "
                f"{row['median_positive_ap1'][2]:.6g} | {row['median_positive_hk']:.3f} | "
                f"{row['blue_only']:,} | {off['ACES']:.6g} | {c2['ACES']:.6g} | "
                f"{row['output']['c2_dark']['ACES']:.6g} | {off['OpenDRT']:.6g} | {c2['OpenDRT']:.6g} |")
        lines.extend([
            "",
            f"Maximum absolute change in chart J_A after Warp is {max(r['max_ja_error'] for r in rows):.3g}.",
            f"Maximum relative change in chroma is {max(r['max_relative_chroma_error'] for r in rows):.3g}.",
        ])
        lines.append("")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.md").write_text("\n".join(lines))
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
