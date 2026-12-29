# Evaluation and interpolation

The PG 0.1 evaluator in `libraries/perceptual-grade-lut-fit` is the numerical
reference for both Blender and Resolve. Its `evaluate_xyz`, `evaluate_ap1` and
`evaluate_rgb` functions use physical controls and return the same linear
encoding as their input.

## From appearance to RGB

Linear comes first. The model opens the signed chart and applies Hue and
Density, Tone, Regional Saturation, Black Level, Toning, Saturation and
Warp Exposure. Optional [Output](hk-guard.md) uses the destination gamut.
The [Resolve DCTL](../development/architecture.md#resolve-dctl-product)
accepts and returns scene-linear XYZ D65. Open Forward and Open Inverse
skip Output. Forward gamut modes support AP1, Rec.2020 and Rec.709.

Blender Stack entries pass open-range ACEScg RGB to the next entry. Blender
samples that sequence on a fixed ACEScg grid using CPU or GPU, then applies
the Stack's Output settings once in the scene working space. The float64
`evaluate_stack` function composes open grades with a direction per entry.
An inverse stack reverses the order and flips every direction. A final
Output is available only in the forward direction.

## Approximate the complete function

A sampled table approximates the ordered grading function over its sampling
domain. Sampling and interpolation add their own error. The [direct and
sampled evaluation chapter](lut.md) describes the grid and interpolation.
The Resolve DCTL evaluates its equations directly.

## Keep results tied to their settings

A completed Blender resource is valid only for the settings and model that
produced it. A changed function requires a replacement resource. A last-good
result may remain visible with an updating indication. If the current kernel
cannot be built or recovered, the product shows an error and alpha-preserving
magenta output. A 33³ preview is identified as incomplete until the current
65³ final table is ready. Render preflight reconciles current settings before
rendering.

The [runtime policies](../development/policies.md) document publication,
reconciliation and render-preflight contracts.
