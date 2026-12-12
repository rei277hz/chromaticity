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

## Saturation by hue and lightness

This analysis plots median signed saturation change against control=0 hue and lightness, and in a second figure against control=0 saturation and lightness. The latter uses up to 16 equal-population bins on each axis. Both figures include a control=0 zero-change check, and both have per-cell CSV data.

```sh
buck2 build --remote-only \
  //libraries/grading-image-study:saturation_by_hue_lightness \
  --out libraries/grading-image-study/results/saturation-by-hue-and-lightness
```

## Analyze another RGB series

The general `analysis` target supports catalogs whose `input_rgb` names a color space supported by `libraries/color-core`. Select a dataset explicitly because the retained datasets use Linear CIE XYZ D65 and are handled by the specialized targets above.

```sh
buck2 build --remote-only \
  --config grading-image-study.dataset=your-dataset-directory \
  //libraries/grading-image-study:analysis \
  --out libraries/grading-image-study/results/your-dataset-directory
```
