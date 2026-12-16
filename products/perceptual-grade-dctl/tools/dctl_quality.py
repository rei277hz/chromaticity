"""Measure DCTL precision at the signed XYZ and cone-response boundaries."""
import argparse
import json
from pathlib import Path

import numpy as np
from color_tools.perceptual_grade_reference.model import rgb_matrix

from tests.support import cone_reference as cone, dctl_reference as reference, oracle
from tests.support.dctl import STAGES

XYZ = "Linear XYZ D65, 203-nit reference white"
CONE = "Raw modCAM16 cone responses"


def samples(size):
    if size < 2:
        raise ValueError("Use at least two samples per axis")
    # Linear Rec.709 colors at different exposures, followed by signed XYZ probes.
    axis = np.linspace(0., 1., size)
    rgb = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    xyz = rgb @ rgb_matrix("Linear Rec.709").T
    rows = [xyz * gain for gain in (.01, 1., 10.)]
    rows.append(np.array([[-.2, -.1, -.35], [-.1, .2, .05], [5., 3., 4.]]))
    rows.append(reference.WHITE * np.array([[-4.], [2048.]]))
    return np.unique(np.vstack(rows).astype(np.float32), axis=0)


def cases():
    return {
        "linear_new": dict(srcWhite=3, globalExposure=.2, ls=5., ba=7.),
        "input_new": {},
        "warp6": dict(exposureStops30=.25, radialSpread90=30., radialHueOffset150=8.,
                      perpendicularSpread210=-20., perpendicularHueOffset270=-7.,
                      exposureStops330=-.35),
        "tone_stage": dict(inputShadows=4., inputMidtones=43., remapFit=2, blackCompression=.25),
        "adaptation": dict(toneSAdaptanceA=.5, toneMAdaptanceA=2., toneWAdaptanceB=-1.,
                           toneHAdaptanceA=-.75, halfInfluenceSaturation=.33),
        "appearance": dict(saturationContrast=1.4, saturationPivot=.4,
                            shadowChroma=.3, highlightChroma=-.2),
        "output_rational": dict(saturationCompressionStrength=2., saturationKnee=.4,
                                subtractiveDensity=.18, gamutSoftness=.24),
        "output_exponential": dict(saturationCompressionStrength=2., saturationKnee=.4,
                                   subtractiveDensity=-.18, gamutSoftness=.24),
        "output_slope_rational": dict(saturationCompressionStrength=2., compressionSlope=.2,
                                      slopeSofteningKnee=.8, gamutSoftness=.24),
        "output_slope_exponential": dict(saturationCompressionStrength=2., compressionSlope=-.2,
                                         slopeSofteningKnee=1.2, gamutSoftness=.24),
        "output_slope_chroma_rational": dict(chromaCompressionStrength=2., compressionSlope=.2,
                                             slopeSofteningKnee=.8, gamutSoftness=.24),
    }


def metrics(actual, expected, inputs, *, comparison, space):
    error = np.max(abs(actual - expected), axis=-1)
    ratio = error / reference.tolerance(expected)
    worst = int(np.argmax(ratio))
    return dict(comparison=comparison, space=space,
                failed_pixels=int(np.count_nonzero(~(ratio <= 1.))),
                maximum_tolerance_fraction=float(ratio[worst]),
                output_minimum=float(np.min(actual)), output_maximum=float(np.max(actual)),
                worst=dict(input=inputs[worst].tolist(), expected=expected[worst].tolist(),
                           actual=actual[worst].tolist()))


def run(output, size):
    pixels = samples(size)
    wire = cone.from_xyz(pixels).astype("f4")
    settings = cases()
    results = {}
    actual_chain = expected_chain = baseline_chain = pixels
    output_stages = tuple(stage for stage in STAGES if stage.startswith("output_"))
    reversible = ("warp6", "tone_stage", "adaptation", "appearance")
    for stage in STAGES:
        inputs = wire if stage in (*reversible, *output_stages) else pixels
        space = CONE if stage in ("input_new", *reversible) else XYZ
        result = oracle.run(stage, inputs, settings[stage])
        expected = reference.apply(stage, inputs, settings[stage])
        results[stage] = metrics(result, expected, inputs, comparison="Float64 reference", space=space)
        if stage in reversible:
            inverse = dict(settings[stage], direction=1)
            restored = oracle.run(stage, result, inverse)
            results[stage + "_round_trip"] = metrics(restored, inputs, inputs,
                                                     comparison="Forward then inverse", space=space)
            restored = oracle.run(stage, oracle.run(stage, inputs, inverse), settings[stage])
            results[stage + "_inverse_first"] = metrics(restored, inputs, inputs,
                                                        comparison="Inverse then forward", space=space)
        if stage not in output_stages:
            actual_chain = oracle.run(stage, actual_chain, settings[stage])
            expected_chain = reference.apply(stage, expected_chain, settings[stage])
            if stage not in reversible:
                baseline_chain = reference.apply(stage, baseline_chain, settings[stage])

    lightness = cone.appearance(expected_chain).ja
    interior = (lightness > 0.) & (lightness < cone.CUBE_WHITE_J)
    for stage in output_stages:
        exported = oracle.run(stage, actual_chain, settings[stage])
        name = stage.replace("output_", "chain_")
        results[name] = metrics(
            exported, reference.apply(stage, expected_chain, settings[stage]), pixels,
            comparison="Float64 forward chain", space=XYZ)
        restored = oracle.run(stage, exported[interior], dict(settings[stage], direction=1))
        results[name + "_round_trip"] = metrics(
            restored, actual_chain[interior], pixels[interior],
            comparison="Forward and inverse Output on interior colors", space=CONE)
    rational_settings = settings["output_rational"]
    for stage in reversed(reversible):
        actual_chain = oracle.run(stage, actual_chain, dict(settings[stage], direction=1))
    results["chain_appearance_round_trip"] = metrics(actual_chain, baseline_chain, pixels,
                                                     comparison="Undo all four grades against float64 XYZ Input",
                                                     space=CONE)
    results["chain_export_after_undo"] = metrics(
        oracle.run("output_rational", actual_chain, rational_settings),
        reference.apply("output_rational", baseline_chain, rational_settings),
        pixels, comparison="Rational export after undoing all four grades", space=XYZ)
    report = dict(samples=len(pixels), output_round_trip_samples=int(interior.sum()),
                  controls=settings, results=results)
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = ["# Float32 DCTL quality", "",
             f"{len(pixels)} samples. Output round trips use the {interior.sum()} samples with "
             "input lightness strictly between black and cube white. The four grade stages "
             "are reversed before export on the full set.",
             "The tolerance is 0.1% of the maximum expected channel magnitude in each pixel, with an absolute floor of 1e-7.",
             "", "| Stage | Comparison | Output space | Worst error / tolerance | Pixels outside tolerance |",
             "| --- | --- | --- | ---: | ---: |"]
    for stage, row in results.items():
        lines.append(f"| {stage} | {row['comparison']} | {row['space']} | "
                     f"{row['maximum_tolerance_fraction']:.6g} | {row['failed_pixels']} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=9)
    args = parser.parse_args()
    run(args.output_dir, args.size)
