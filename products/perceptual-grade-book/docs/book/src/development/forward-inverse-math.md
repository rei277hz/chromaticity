# Forward and inverse math

Both products use [PG 0.1](architecture.md#resolve-dctl-product).
Linear and chart opening precede Hue and Density. Tone maps brightness,
regional saturation adjusts shadows and highlights, Black Level lifts
shadows, Toning offsets opponent coordinates and global saturation adjusts
contrast and chroma gain. Warp Exposure acts
immediately before closing the chart and decoding back to linear color.

The DCTL boundary is scene-linear XYZ D65. Blender converts its working RGB
to and from the Grade coordinates. The reference supports its documented RGB
spaces and XYZ, with D65 and a 203-nit reference. Its optional Output
supports AP1, Rec.2020 or Rec.709. The
[appearance coordinates](../theory/structure.md),
[Tone](../theory/tone.md), [color operations](../theory/color.md), and
[Output](../theory/hk-guard.md) chapters give the stage equations.

Blender applies the same Output mapping in its scene working space, once
at the end of a Stack. Each Stack entry uses open-range RGB for its
forward and inverse operations.

At magnitudes up to 200, opening and closing preserve the cone response.
For a bounded response \(q\) with \(200<|q|<400\), the opened response is
\(r=\operatorname{sgn}(q)\,40000/(400-|q|)\). Closing a response with
\(|r|>200\) returns \(\operatorname{sgn}(r)(400-40000/|r|)\), inside the
physical response pole. Stages use the signed achromatic coordinate directly.

## Warp inverse and admissibility

Undo Warp Exposure first. Its common positive scale leaves both hue and
saturation unchanged, so the inverse can recover the same gain. Hue and
Density are reversed just before Linear. The angular map has six positive
destination gaps totaling one turn. Invert its monotone rational quadratic
on the destination half-sector to recover the source hue, divide by the
interpolated positive density gain and restore H–K brightness. See
[Warp](../theory/color.md) for the anchor and midpoint rules.

## Tone and color inverses

After undoing Warp Exposure, divide by the global saturation gain and use
reciprocal contrast around the same 0.45 pivot. Toning preserves achromatic lightness,
so its inverse subtracts the same interpolated cone-opponent offset.

Black Level inverts the rational lift on the positive branch and the
monotone cubic on the negative branch. The boundary between these branches
in the output is the lifted black value.

Regional saturation preserves H–K magnitude. This lets the inverse recover
the same fade weight and choose the same shadow or highlight control.
Transform to globally adjusted saturation, solve the single quadratic
for the original saturation, undo the global adjustment and restore the
preserved magnitude. Zero achromatic lightness bypasses this edit.

The Tone inverse chooses a segment by its output bounds, solves its
rational quadratic for input H–K magnitude and restores the magnitude
along the recovered ray. Beyond Highlights the segment inverts linearly.
None of these inverses requires iterative root finding.

## Forward-only Output

[Output](../theory/hk-guard.md) compresses chroma against the estimated
gamut capacity along a density ray. Clip Negative can map several RGB
values to zero even when Strength is zero. Both Stack directions operate
before Output. In Resolve, **Open Inverse** reverses the open Grade with
matching settings, ending with the inverse Linear matrix.
This requires an invertible matrix and a color in the open transform's
range. Clipped channels cannot be recovered.

## Reference full-grade inverse

Pass `inverse=True` to `evaluate_xyz`, `evaluate_ap1` or `evaluate_rgb`
with the same controls and `gamut=None`. The float64 reference rejects
a singular Linear matrix, inverse requests with Output, invalid settings
and nonfinite values. Reversing a sequence with `evaluate_stack` also
reverses entry order and toggles each direction.

## Analytic checks

The `//products/perceptual-grade-blender:pg01_proof` target checks real-number properties in Lean. In
`Chart.lean`, the two chart inverse theorems cover conversion between
normalized cone triples and the signed chart, including the opened branch
and eccentricity correction. In `BlackLevel.lean`, `black_physical_strict`
establishes strict monotonicity across both branches and the unchanged
exterior for any positive fade endpoint and normalized lift in \([0,1)\).
`Spline.lean` proves strict monotonicity across joined rational quadratic
segments. `Regional.lean` establishes strict monotonicity of the faded
saturation map and reversibility in its brightness-dependent coordinates.
`Grade.lean` composes the stages and proves that a reachable open
Grade or mixed-direction Stack target has a unique preimage under the
stated matrix, spline and physical parameter conditions. The inverse
relation is empty outside the reachable image.

`Output.lean` bounds the full-strength shoulder by the input chroma and
the supplied capacity. It bounds the strength blend between compressed
and original chroma and proves that clipping is nonnegative and idempotent.
The capacity estimate has its own approximation error, so these bounds
alone cannot guarantee a nonnegative RGB result before clipping.
Floating-point error and Stack sampling error require separate numerical
measurements.

## Grade Stack inverse

Blender composes complete entries in order, passing RGB between entries. Its
Stack LUT samples that sequence in a fixed ACEScg grid. An inverse entry
constructs a candidate from the reversed stage operations. Both the CPU
and GPU bakers check the result through
the complete open forward Grade. For a target ACEScg triple \(y\), the normalized residual
is the maximum absolute channel error divided by
\(\max(3\times10^{-5},10^{-4}\max_i|y_i|)\). Each bake counts grid
vertices where any inverse entry exceeds one and records the largest
normalized residual. A nonfinite inverse result fails the bake.
The [Stack guide](../guide/inverse-stack.md) describes the resulting diagnostics
and lifecycle.
