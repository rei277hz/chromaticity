# Grading image study

Datasets live under [`datasets/`](datasets/) with a `metadata.json` catalog and the image files listed there. EXRs are ignored by version control while catalogs remain visible.

The retained datasets are the [high chroma color lightness lift series](datasets/high-chroma-color-lightness-lift/metadata.json), with eight aligned Linear CIE XYZ D65 images at controls −2 through +5, and [saturation by hue and lightness](datasets/saturation-by-hue-and-lightness/metadata.json), with nine aligned images at controls −2 through +2 in 0.5 steps.

## Analyze the high chroma series

The chart analysis pairs each pixel position with the corresponding pixel in the control=0 image. It measures modCAM16 `J_A`, chroma `C`, saturation `C/|J_A|`, and hue changes at a 203-nit reference. Its report contains four binned figures and two hue-resolved figures, along with per-control summaries and coordinate-trend CSV files.

Build the 1024×1024 analysis from the repository root.

```sh
buck2 build --remote-only //libraries/grading-image-study:chart_analysis \
  --out libraries/grading-image-study/results/high-chroma-color-lightness-lift
```

Open [`study.md`](results/high-chroma-color-lightness-lift/study.md) in the output directory. The CSV files include valid counts, medians, and 10th–90th percentiles. The hue-by-saturation-and-lightness CSV compares hue behavior at similar control=0 appearance coordinates.

The retained images were graded from a previous 1024×1024 chart layout. The current chart generator uses its recorded `cube-regions` sampling profile. Generate and grade a matching chart before relying on pixel-to-coordinate correspondence across chart versions.

For 4096×4096 exports, select the larger expected size explicitly.

```sh
buck2 build --remote-only \
  --config grading-image-study.chart_size=4096 \
  //libraries/grading-image-study:chart_analysis \
  --out libraries/grading-image-study/results/high-chroma-color-lightness-lift
```

## Generate a chart

The chart generator writes a Linear CIE XYZ D65 EXR and its catalog. Store generated source charts under `results/` so the two analyzed series remain the only dataset folders.

```sh
buck2 build --remote-only \
  //libraries/grading-image-study:appearance_space_volume \
  --out libraries/grading-image-study/results/appearance-space-volume-source-4096
```

Generate the revised 1024×1024 chart. Half of its samples cover the AP1 `[0,1]³` cube, 40% cover AP1 `[0,10]³` outside `[0,1]³`, and 10% cover AP0 `[0,1024]³` outside the AP1 `[0,10]³` cube. The outer AP0 samples use logarithmic maximum-channel levels.

```sh
buck2 build --remote-only \
  //libraries/grading-image-study:appearance_space_volume_1024 \
  --out libraries/grading-image-study/results/appearance-space-volume-source-1024
```

Both charts store X, Y, and Z in the EXR's R, G, and B channels. The 4096 chart combines the AP1 `[0,1024]` RGB cube with the finite modCAM16 response volume. Each catalog records viewing conditions, sample generation, region counts, and pixel mapping.

The [LUT fitter](../perceptual-grade-lut-fit/README.md#grade-a-chart-in-another-application) uses a 256×256 version of the same 50/40/10 regional sampler. Its Buck target also writes `split.npz` with flat row-major region and holdout labels. The first half of each accepted Sobol region goes to fitting and the second half to evaluation before the common pixel shuffle. The catalog fingerprints the decoded float32 XYZ and the split together.

```sh
buck2 build --remote-only //libraries/grading-image-study:appearance_space_volume_256 \
  --out libraries/grading-image-study/results/appearance-space-volume-source-256
```

### Shadow chart for the control study

The [fit-model control study](../perceptual-grade-lut-fit/README.md#shadow-lightness-and-chroma-study) uses a separate 256×256 source. Its 32-bit float channels store linear XYZ D65 with the same 203-nit reference.

```sh
buck2 build --remote-only //libraries/grading-image-study:shadow_chart_256 \
  --out libraries/grading-image-study/results/shadow-source-256
```

| Region | Colors | Sampling |
| --- | ---: | --- |
| AP1 reference | 16,384 | Uniform volume in the unit cube |
| AP1 extended | 13,108 | Outer shell through 10 |
| AP0 extended | 3,276 | Original logarithmic outer shell |
| Log AP1 | 24,576 | Sobol RGB directions scaled to log-uniform Y |
| Near-neutral | 7,680 | Sobol RGB directions in [0.92, 1.08]³ before scaling |
| D65 ramp | 512 | 511 log-spaced grays and exact black |

The last three regions cover Y from 2⁻¹⁶ to 1, plus black. The two halves interleave the gray ramp. Exact black is held out. Each region contributes half its colors to fitting and half to evaluation. The catalog and split bind the pixel order to the profile. Grade this source separately and keep its returned EXRs under `grades/shadow-256/` in the fitter.

### Independent validation chart

Generate a fresh 512×512 source to evaluate settings chosen on the smaller charts. The generated EXR stores 32-bit float linear XYZ D65 in R, G and B. It includes negative values and highlights above 1.

```sh
buck2 build --remote-only //libraries/grading-image-study:validation_chart_512 \
  --out libraries/perceptual-grade-lut-fit/results/validation-512
```

| Region | Pixels | Samples |
| --- | ---: | --- |
| AP1 reference | 65,536 | Uniform AP1 in [0, 1]³ |
| Log AP1 | 65,536 | AP1 directions at log-uniform Y from 2⁻¹⁶ to 1 |
| Near-neutral | 32,768 | Narrow spread around gray over the same range |
| HDR AP1 | 32,768 | Positive RGB with maximum channel between 1 and 64 |
| Signed AP1 | 32,768 | All six mixed-sign patterns, maximum magnitude between 2⁻¹² and 16 |
| D65 ramp | 2,048 | Grays across 24 stops plus black and reference white |
| Hue ramps | 12,288 | 96 sweeps across six Warp anchors and six midpoints |
| Rec.709 edges | 9,216 | 12 ramps through each face of the linear unit cube |
| AP1 edges | 9,216 | 12 ramps through each face of the linear unit cube |

The Sobol scrambles and pixel permutation are independent of both 256×256 sources. Black and D65 white are the two deliberate repeats. Each ramp alternates samples between halves before shuffling. The catalog records the order and parity for reconstruction. Reserve both halves for evaluating frozen settings when comparing [control alternatives](../perceptual-grade-lut-fit/README.md#control-alternatives).

## Saturation by hue and lightness

This analysis plots median signed saturation change against control=0 hue and lightness, and in a second figure against control=0 saturation and lightness. The latter uses up to 16 equal-population bins on each axis. Both figures include a control=0 zero-change check, and both have per-cell CSV data.

```sh
buck2 build --remote-only \
  //libraries/grading-image-study:saturation_by_hue_lightness \
  --out libraries/grading-image-study/results/saturation-by-hue-and-lightness
```

## Saturation slider response by hue

This analysis pairs the nine aligned EXRs by pixel position and uses the
control-0 image as the source. Its first two figures are 3×3 plots with one
panel per slider setting and hue-direction curves overlaid in each panel. Hue comes from the
baseline modCAM16 coordinates. Baseline lightnesses are pooled within each
15° hue sector, and baseline saturation is grouped into up to 16 tie-preserving
equal-population bins. The first figure plots destination saturation against
source saturation. The second plots destination-minus-baseline `J_A` against
source saturation. A third figure plots signed hue shift against baseline hue,
with nine panels for equal-population baseline `J_A` bands from 0 to 200 and
nine slider-setting curves in each panel. It includes baseline pixels with
modCAM16 chroma `C ≥ 1`. CSV files retain each bin's p10–p90 spread and sample
count.

The analysis defaults to the retained nine-image saturation dataset while the
new EXRs are prepared. Select a different dataset directory with
`grading-image-study.saturation_response_dataset`.

Place the selected dataset under `datasets/` with a `metadata.json` catalog and
exactly nine EXRs. Each image entry gives its numeric slider value and filename.
Set `baseline_value` to `0` and `input_encoding` to `Linear CIE XYZ D65`.
Store X, Y, and Z in each EXR's R, G, and B channels. All nine images must have
matching data and display windows so pixels can be paired by position. The
catalog may set `viewing_reference_nits`, which defaults to 203.

```sh
buck2 build --remote-only \
  //libraries/grading-image-study:saturation_response \
  --out libraries/grading-image-study/results/saturation-response
```

```sh
buck2 build --remote-only \
  --config grading-image-study.saturation_response_dataset=your-dataset-directory \
  //libraries/grading-image-study:saturation_response \
  --out libraries/grading-image-study/results/your-dataset-directory
```

## Analyze another RGB series

The general `analysis` target supports catalogs whose `input_rgb` names a color space supported by `libraries/color-core`. Select a dataset explicitly because the retained datasets use Linear CIE XYZ D65 and are handled by the specialized targets above.

```sh
buck2 build --remote-only \
  --config grading-image-study.dataset=your-dataset-directory \
  //libraries/grading-image-study:analysis \
  --out libraries/grading-image-study/results/your-dataset-directory
```
