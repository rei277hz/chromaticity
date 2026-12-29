"""Compare the generated Resolve transform with its corresponding FP64 model."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

import numpy as np

from tests.support import oracle


def samples(size, reference):
    if size < 2:
        raise ValueError("Use at least two samples per axis")
    axis = np.linspace(0., 1., size)
    rgb = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    xyz = rgb @ reference.REC709.T
    rows = [xyz * gain for gain in (.01, 1., 10.)]
    rows.append(np.array([[-.2, -.1, -.35], [-.1, .2, .05], [5., 3., 4.]]))
    rows.append(reference.WHITE * np.array([[-4.], [2048.]]))
    return np.unique(np.vstack(rows).astype(np.float32), axis=0)


def metrics(actual, expected, inputs, comparison, reference):
    error = np.max(abs(actual.astype(np.float64) - expected), axis=-1)
    limit = reference.tolerance(expected)
    ratio = error / limit
    worst = int(np.argmax(ratio))
    return dict(comparison=comparison, failed_pixels=int(np.count_nonzero(~(ratio <= 1.))),
                maximum_absolute_error=float(error.max()),
                maximum_tolerance_fraction=float(ratio[worst]),
                output_minimum=float(np.min(actual)), output_maximum=float(np.max(actual)),
                worst=dict(absolute_error=float(error[worst]), tolerance=float(limit[worst]),
                           input=inputs[worst].tolist(), expected=expected[worst].tolist(),
                           actual=actual[worst].tolist()))


def run(output, size, reference):
    pixels = samples(size, reference)
    grade = reference.mixed()
    settings = {"open": grade, "inverse": grade | reference.ui(mode=1)}
    for mode, gamut in reference.GAMUTS.items():
        settings[gamut] = grade | reference.OUTPUT | reference.ui(mode=mode)
    results = {}
    for name, controls in settings.items():
        actual = oracle.run(pixels, controls)
        expected = reference.apply(pixels, controls)
        results[name] = metrics(actual, expected, pixels, "Float64 " + reference.CODE, reference)
        if name in ("open", "inverse"):
            reverse = settings["inverse" if name == "open" else "open"]
            restored = oracle.run(actual, reverse)
            comparison = "Forward then inverse" if name == "open" else "Inverse then forward"
            results[name + "_round_trip"] = metrics(restored, pixels, pixels, comparison, reference)

    errors = reference.open_round_trip_errors(pixels, grade)
    fp64 = dict(space="AP1", maximum_normalized_error=float(errors.max()),
                tolerance=reference.ROUNDTRIP_TOLERANCE,
                failed_pixels=int(np.count_nonzero(~(errors <= reference.ROUNDTRIP_TOLERANCE))))
    report = dict(model=reference.CODE, space="Linear XYZ D65, 203-nit reference white",
                  xyz_relative_limit=reference.XYZ_RELATIVE_LIMIT, xyz_absolute_floor=reference.XYZ_ABSOLUTE_FLOOR,
                  fp64_reference_round_trip=fp64,
                  samples=len(pixels), controls=settings, results=results,
                  passed=all(row["failed_pixels"] == 0 for row in results.values()))
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = ["# Perceptual Grade DCTL precision", "",
             f"## FP32 DCTL · {report['model']}", "",
             f"**{'Pass' if report['passed'] else 'Fail'}** across {len(pixels):,} synthetic XYZ D65 samples per case.",
             "The C++ host runs the generated transform in FP32. Both open round trips compare the recovered "
             "XYZ with the input. The other cases compare the output with the FP64 reference.", "",
             f"The FP32 limit is {report['xyz_relative_limit']:.1%} of the largest absolute expected XYZ channel "
             f"at each pixel, with a floor of {report['xyz_absolute_floor']:g}. "
             "The pixel with the highest error relative to its limit can differ from the one with the "
             "largest absolute error. A ratio above 100% fails.", "",
             "| Mode | Comparison | Max absolute error | Error at highest ratio | Limit at that pixel | Highest ratio | Failed pixels |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, row in results.items():
        worst = row["worst"]
        lines.append(f"| {name.replace('_', ' ')} | {row['comparison']} | "
                     f"{row['maximum_absolute_error']:.6g} | {worst['absolute_error']:.6g} | {worst['tolerance']:.6g} | "
                     f"{row['maximum_tolerance_fraction']:.3%} | {row['failed_pixels']} |")
    lines.extend(["", "## FP64 fit model · open forward then inverse", "",
                  f"**{'Pass' if fp64['failed_pixels'] == 0 else 'Fail'}** on the same synthetic colors and controls. "
                  f"The largest normalized AP1 error was **{fp64['maximum_normalized_error']:.6g}** "
                  f"against a limit of **{fp64['tolerance']:g}**. "
                  f"{fp64['failed_pixels']:,} of {len(pixels):,} pixels exceeded the limit.", "",
                  "The fitter measures `abs(recovered − input) / (1 + abs(input))` per AP1 channel. "
                  "This separate reference check covers one synthetic grade."])
    (output / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=9)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--a02", action="store_true")
    layout.add_argument("--b25", action="store_true")
    args = parser.parse_args()
    if args.a02:
        from tests.support import a02_reference as reference
    else:
        from tests.support.b22_reference import Reference

        reference = Reference(rounded=args.b25)
    run(args.output_dir, args.size, reference)
