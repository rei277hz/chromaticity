# Evaluation and interpolation

The analytic reference in `libraries/perceptual-grade-reference` defines the
forward stages and inverse contract. A Resolve chain uses six common DCTL
files followed by one XYZ Output DCTL. Blender prepares a native Grade graph
and samples complete ordered Grade Stacks into a cube.

## From appearance to RGB

The shared order is Linear, cone encoding and chart opening, Warp, Tone,
Adaptance, Appearance and chart closing. The shared Output mapping works
at fixed achromatic lightness and hue. It measures chroma relative to the
local capacity in the target RGB cube. Resolve and the reference default to
AP1 and also support Rec.2020 and Rec.709. Blender uses the scene working
space. The default mapping clips at the boundary. Raising a Limit allows
compression to start inside the gamut. Turning Limit to Gamut off preserves
the signed open-range decode.

Between XYZ Input and XYZ Output, the DCTLs pass three signed cone responses
with magnitudes strictly below 400. Warp, Tone, Adaptation and Appearance
each open those responses into grading coordinates when they need to change
a pixel, then close the result for the next node. The reference opens the
chart once for the four operations and closes it afterward. The DCTL node
boundaries introduce additional float32 rounding.

Blender Stack entries pass open-range ACEScg RGB to the next entry. Blender
samples that sequence on a fixed ACEScg grid using CPU or GPU, then applies
the Stack's Output settings once in the scene working space. The reference
Stack passes the RGB result of each configured model to the next. Its
`BakeStack` evaluates on CPU and rejects GPU requests.

## Approximate the complete function

A sampled table approximates the ordered grading function over its sampling
domain. Sampling and interpolation add their own error. The [direct and
sampled evaluation chapter](lut.md) describes the grid and interpolation.
The Resolve DCTL chain evaluates its stages directly.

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
