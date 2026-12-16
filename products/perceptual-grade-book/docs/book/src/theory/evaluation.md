# Evaluation and interpolation

The analytic reference in `libraries/perceptual-grade-reference` defines the
forward stages and inverse contract. A Resolve chain uses six common DCTL
files followed by one of three XYZ Output variants. Blender prepares a native
Grade graph and samples complete ordered Grade Stacks into a cube.

## From appearance to RGB

The shared order is Linear, cone encoding and chart opening, Warp, Tone,
Adaptance, Appearance and chart closing. Blender and the default reference
model then use the final physical chart energy for H–K repair, followed by
Density, optional saturation compression and decoding. The reference accepts
signed input and its forward path has no default AP1 cube projection.
Resolve accepts and returns scene-linear XYZ D65. Its [Output variants](hk-guard.md)
operate directly on the signed physical chart and can limit the result to a
selected RGB gamut. Blender converts through its selected working RGB space.

After the Output effects, Blender's standalone Shader and Compositor
Grades apply a boundary in linear ACEScg/AP1. With an identity Grade (including
zero Density), a source already inside \([0,1024]^3\) in AP1 passes through
exactly. Otherwise, nonpositive energy maps to black and energy at or above
the cube-white endpoint maps to white. At intermediate energies, an in-cube
decode passes through. For an out-of-range decode the guard projects toward a
cube face, with a neutral fallback at that energy. The result is converted to
scene RGB, where Linear Rec.709
components, for example, can still be negative. Blender Stack entries use
the open-range decode and can pass signed or above-range ACEScg to the next
entry.

Between XYZ Input and XYZ Output, the DCTLs pass three signed cone responses
with magnitudes strictly below 400. Warp, Tone, Adaptation and Appearance
each open those responses into grading coordinates when they need to change
a pixel, then close the result for the next node. The reference opens the
chart once for the four operations and closes it afterward. The DCTL node
boundaries introduce additional float32 rounding.

Blender and the reference compose a Stack by evaluating each complete entry to
RGB and passing that result to the next entry. Each entry therefore includes
its own Output effects and decode. Blender samples the complete sequence once
in a fixed ACEScg Stack grid. The reference `BakeStack` evaluates on CPU and
rejects GPU requests. Blender provides its own CPU and GPU Stack baking paths.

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
