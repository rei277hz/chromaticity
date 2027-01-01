# Forward and inverse math

Both products use [PG 0.1.3](architecture.md#resolve-dctl-product).
Linear and chart opening precede Hue and Density. Tone maps brightness,
regional saturation adjusts shadows and highlights, Black Level lifts
shadows, Toning offsets opponent coordinates and global saturation adjusts
contrast and chroma gain. Warp Exposure completes the open Grade.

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

The [signed chart](../theory/structure.md) extends the cone response at
half magnitude. The inverse uses a rational map up to that point and a
linear map above it before reversing the power law. Both branches agree
at the join. No polar conversion is needed to recover a neutral.

## Linear inverse

The [Linear matrix](../theory/linear.md) uses unit-Y Rec.709 red and blue
as its directional references. It rotates and scales their linear Cb/Cr
vectors about D65. The vectorscope's encoded 75% targets serve as guides.
After reversing the appearance stages and closing the chart, invert the
complete Linear matrix, including Balance, source-white adaptation and
exposure. A collapsed axis or collinear chroma directions lose information
and prevent inversion.

## Warp inverse and admissibility

Undo Warp Exposure first. Its common positive scale leaves both hue and
saturation unchanged, so the inverse can recover the same gain. Hue and
Density are reversed just before Linear. The angular map has six positive
destination gaps totaling one turn. Invert its monotone rational quadratic
on the destination half-sector to recover the source hue. Apply the
reciprocal density gain and restore the same \(J^2 + 50M\) with the
positive scale. See
[Warp](../theory/color.md) for the anchor and midpoint rules.

## Tone and color inverses

After undoing Warp Exposure, divide by the global saturation gain and use
reciprocal contrast around the same raw saturation pivot of 0.54. The
corresponding chroma pivot is \(0.54 |J|\). Toning preserves achromatic
lightness, so its inverse subtracts the same interpolated cone-opponent offset.

Black Level inverts the rational lift on the positive branch and the
monotone cubic on the negative branch. The boundary between these branches
in the output is the lifted black value.

Regional saturation uses \(|J|\) to choose the fade weight \(w\) and
control \(d\). It leaves lightness unchanged. The inverse divides the
opponent pair by \(2^{wd}\), including at zero lightness.
The Gizmo's saturation projection has no role in either direction.

The Tone inverse selects a segment by its output bounds and solves
its rational quadratic for the original absolute lightness. Apply the
same positive scale to signed lightness and both opponent coordinates.
At zero use the reciprocal of the initial slope. Beyond Highlights the
segment inverts linearly. No stage needs iterative root finding.

## Forward-only Output

[Output](../theory/hk-guard.md) applies the shoulder at the incoming hue
and lightness. Density changes signed lightness while retaining the
compressed fraction of the new gamut capacity. This requires at most two
direct capacity lookups. Clip Negative can map several RGB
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
normalized cone triples and the signed chart, including the opened branch. In `BlackLevel.lean`, `black_physical_strict`
establishes strict monotonicity across both branches and the unchanged
exterior for any positive fade endpoint and normalized lift in \([0,1)\).
`Spline.lean` proves strict monotonicity across joined rational quadratic
segments. `Regional.lean` proves the raw saturation multiplier lies in
\([1/4,4]\) for controls from −2 to +2 stops and fade weights in \([0,1]\).
It proves the identity cases and shows that negating the selected control
reverses the regional edit. The adaptive Black Level endpoint and its
normalized lift are covered by the black bounds theorem.
`Grade.lean` composes the stages and proves that a reachable open
Grade or mixed-direction Stack target has a unique preimage under the
stated matrix, spline and physical parameter conditions. The inverse
relation is empty outside the reachable image.

`Output.lean` proves that relative chroma cannot increase with Strength
when both capacities are positive. At full Strength, final chroma is at
most the capacity at the adjusted lightness. The lightness multiplier
stays positive and cannot increase with Density. The proof also
establishes that clipping is nonnegative and idempotent.
Separately, `pg012_capacity.py` checks the [capacity slope bounds](../theory/hk-guard.md)
that keep absolute chroma from increasing with Strength at fixed Knee
and Density across the current three gamut tables.
The capacity estimate has its own approximation error, so these bounds
alone cannot guarantee a nonnegative RGB result before clipping.
Floating-point error and Stack sampling error require separate numerical
measurements.

## Grade Stack inverse

Blender composes complete entries in order, passing RGB between entries. Its
Stack LUT samples that sequence in a fixed ACEScg grid. An inverse entry
constructs a candidate from the reversed stage operations. The CPU baker rounds the
candidate to the float32 vertex that the LUT stores. The GPU baker
already computes in float32. Both check that vertex through the
complete open forward Grade. For a target ACEScg triple \(y\), the normalized residual
is the maximum absolute channel error divided by
\(\max(3\times10^{-5},10^{-4}\max_i|y_i|)\). Each bake counts grid
vertices where any inverse entry exceeds one and records the largest
normalized residual. A nonfinite inverse result fails the bake.
The [Stack guide](../guide/inverse-stack.md) describes the resulting diagnostics
and lifecycle.
