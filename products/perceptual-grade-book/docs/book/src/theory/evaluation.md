# Evaluation and interpolation

Blender follows the forward stages and inverse contract of
`libraries/perceptual-grade-reference`. It prepares a native Grade graph
and samples complete ordered Grade Stacks into a cube. Resolve evaluates
the A02 model in one DCTL.

## From appearance to RGB

The Blender and reference order is Linear, cone encoding and chart opening, Warp, Tone,
Adaptance, Appearance and chart closing. After decoding to linear RGB, optional Output measures
each channel's deficit relative to the largest channel. The reference XYZ
adapter defaults to AP1 and also supports Rec.2020 and Rec.709.
Blender uses the scene working space. The default mapping clips negatives.
Raising a Limit lets the corresponding channel start lifting before zero.
Disabling Limit to Gamut preserves the signed open-range decode.

The [Resolve DCTL](../development/architecture.md#resolve-dctl-product)
accepts and returns signed, scene-linear XYZ D65 in its default Open Forward
mode. A02 opens the chart once, applies its nonlinear operations, then
closes and decodes the result. The limited forward modes add a quadratic
RGB shoulder in AP1, Rec.2020 or Rec.709 before returning XYZ D65.

Blender Stack entries pass open-range ACEScg RGB to the next entry. Blender
samples that sequence on a fixed ACEScg grid using CPU or GPU, then applies
the Stack's Output settings once in the scene working space. The reference
Stack passes the RGB result of each configured model to the next. Its
`BakeStack` evaluates on CPU and rejects GPU requests.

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
