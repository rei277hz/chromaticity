"""Compare radial scene gamut compression proposals without changing the PG evaluator."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np

from . import charts as c, coverage

def coefficient(k, reach, power=2.):
    """Reach is the input M/B mapped to 1. An infinite reach gives the bounded shoulder."""
    return 1. - ((1. - k) / (reach - k))**power


# Keep the edge response of one retuned PG example identical to the proposed
# full compression. This separates a cheaper repositioning of Knee from a law change.
MATCHED = 1. - (1. - .8) * (1. - 2.**-.5) / .75
CASES = {
    "PG 0.1.3": (.65, 1., .5),
    "PG matched edge": (MATCHED, 1., .5),
    "Radial p = 1.2": (.8, 1., 1.2),
    "Radial p = 2": (.8, 1., 2.),
    "Radial p = 2, through 120%": (.8, coefficient(.8, 1.2), 2.),
}
GAMUTS = {"rec709": "Rec.709", "rec2020": "Rec.2020", "ap1": "AP1"}


def compress(r, k, amount, power=2.):
    """Output M/B at fixed positive J and hue. Amount is the shoulder coefficient."""
    excess = np.maximum(r - k, 0.)
    x = excess / (1. - k)
    return np.minimum(r, k) + excess / (1. + amount * x**power)**(1. / power)


def evaluate(q, space):
    scene = c.decode(q, space)
    outside = coverage.outside(scene)
    m = np.hypot(q[:, 1], q[:, 2])
    h = np.rad2deg(np.arctan2(q[:, 2], q[:, 1]))
    b = c.capacity(space, q[:, 0], h)
    r = m / b
    keep = ~outside & (m > .1 * q[:, 0])
    cases = {}
    for label, params in CASES.items():
        new = compress(r, *params)
        gain = np.divide(new, r, where=r > 0., out=np.ones_like(r))
        out = q.copy()
        out[:, 1:] *= gain[:, None]
        residual = coverage.outside(c.decode(out, space))
        cases[label] = dict(retained=float(np.median(gain[keep])) if keep.any() else None,
                            remaining=int((residual & outside).sum()), introduced=int((residual & ~outside).sum()))
    return dict(pixels=len(q), colored=int(keep.sum()), outside=int(outside.sum()), cases=cases)


def explorer(template, output):
    # Evaluate the real JMh lookup once per selectable color so the offline
    # explorer can compare the same input across all three RGB spaces.
    samples = {str(n): {g: c.capacity(g, c.spec.neutral(n), np.arange(360)).round(6).tolist()
                        for g in GAMUTS} for n in (.1, 3.65, 36.54, 203, 1000, 10000)}
    data = json.dumps(samples, separators=(",", ":"), allow_nan=False)
    (output / "index.html").write_text(template.read_text().replace("__CAPACITY__", data))


def run(inputs, output, template):
    output.mkdir(parents=True, exist_ok=True)
    explorer(template, output)
    rows = {}
    lines = ["# JMh scene gamut compression · design comparison", "",
             "Density is zero throughout. Each candidate uses the selected working RGB cone. "
             "The two PG rows use full Strength. The matched setting moves Knee to "
             f"{MATCHED:.6f} so its response at the cone edge matches the full p = 2 candidate. "
             "The radial cases use 80% Protection and full compression except for the 120% case. "
             "The p = 1.2 row uses the ACES exponent on one JMh radius. ACES RGC itself acts per RGB channel.", "",
             "| Curve | Protected through | 100% in | 110% in | 125% in | 200% in | Slope at 125% |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label, (k, amount, p) in CASES.items():
        samples = compress(np.array([1., 1.1, 1.25, 2.]), k, amount, p)
        slope = (1. + amount * ((1.25-k)/(1.-k))**p)**(-1.-1./p)
        line = " | ".join(f"{v:.2%}" for v in samples)
        lines.append(f"| {label} | {k:.2%} | {line} | {slope:.4f} |")
    lines += ["", "Percentages in the table are fractions of the working cone at the input J and h. "
              "Slope measures the local separation of neighboring inputs. A small slope can hide differences.", "",
              "Measurements use the original EXR data windows before any display rendering or RGB clipping. "
              "Include nonblack samples with 0 < J ≤ neutral J at 10,000 nits. Outside means min RGB below "
              "−0.0001 × max |RGB| in the selected working space. Retention is median M′/M among originally "
              "inside pixels with M > 0.1 J. Residual counts use the decoded RGB values.", ""]
    lines += ["## How much of a cone corner reaches the image", "",
              "At constant J and M, dM′/dh = [f(r) − r f′(r)] × dB/dh, where M′ = B f(M/B). "
              "The multiplier below scales any change of slope in B at the same hue. "
              "It measures sensitivity before the display transform, without judging perceived smoothness.", "",
              "| Curve | At 100% | At 125% | At 200% |", "|---|---:|---:|---:|"]
    r = np.array([1., 1.25, 2.])
    for label, (k, amount, p) in CASES.items():
        slope = (1. + amount * ((r-k)/(1.-k))**p)**(-1.-1./p)
        sensitivity = compress(r, k, amount, p) - r * slope
        lines.append(f"| {label} | " + " | ".join(f"{v:.4f}" for v in sensitivity) + " |")
    lines.append("")
    for name, path in inputs:
        rgb, _ = coverage.source(name, path)
        points = np.asarray(coverage.ENTER(rgb))
        j = points[..., 0]
        q = points[(np.abs(rgb).max(-1) > 1.e-7) & (j > 0.) & (j <= c.spec.neutral(10000.))]
        rows[name] = {}
        lines += [f"## {name}", "", "| Cone | Curve | M retained | Outside before | Still outside | Newly outside |",
                  "|---|---|---:|---:|---:|---:|"]
        for key, gamut in GAMUTS.items():
            row = rows[name][key] = evaluate(q, key)
            for label, case in row["cases"].items():
                kept = "—" if case["retained"] is None else f"{case['retained']:.2%}"
                lines.append(f"| {gamut} | {label} | {kept} | {row['outside']} | {case['remaining']} "
                             f"| {case['introduced']} |")
        lines.append("")
    (output / "repair.md").write_text("\n".join(lines))
    (output / "metrics.json").write_text(json.dumps(dict(curves=CASES, sources=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs=2, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.output_dir, args.template)
