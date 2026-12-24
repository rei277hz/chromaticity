# Forward and inverse math

The analytic reference `Model` and Blender Grade share the following order.
The [Resolve DCTL](architecture.md#resolve-dctl-product) follows A02 and has
a distinct processing order.

$$
\text{Linear}\to\text{cone encode and open chart}\to\text{Warp6}
\to\text{Tone}\to\text{Adaptance}\to\text{Appearance}
\to\text{close chart}\to\text{decode}\to\text{optional Output}.
$$

The DCTL boundary is scene-linear XYZ D65. Blender converts its working RGB
to and from the Grade coordinates. The reference supports its documented RGB
spaces and XYZ, with D65 and a 203-nit reference. Its separate XYZ Output adapter defaults
to AP1 and can select Rec.2020, Rec.709, or no limiting. The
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
physical response pole. The signed energy
\(E=J_A|J_A|\) carries information that could be lost if reconstructed from
rounded H–K lightness and chroma.

## Warp inverse and admissibility

For an input hue, Warp interpolates two adjacent anchor matrices \(A(h)\)
and Exposure stops \(e(h)\). With raw modCAM16 saturation
\(S=C/|J_A|\) and shared Neutral Protection setting \(s\), the exposure gain
is \(2^{e(h)S^2/(S^2+s^2)}\). The matrix acts on the opponent plane. The
gain scales that result and \(J_A\) together. Exact neutrals retain unit gain.

The local inverse first finds the source hue whose interpolated matrix maps
onto the destination hue, then undoes that matrix. The common exposure gain
cancels from the saturation ratio, allowing the source weight and gain to be
recovered. Settings require positive determinant and positive angular
change in each sector and degree-one winding. The conservative real-valued
witness and the runtime checks are described in [Warp](../theory/color.md).
They concern Warp's map, not global uniqueness of the complete grade.

## Tone and color inverses

Tone's monotone scalar curve and rational Black Compression have scalar
inverses. Tone recovers the ray scale from the mapped magnitude while
preserving the ratio of chroma to signed achromatic lightness. Adaptance
preserves signed achromatic lightness. For output \(q\), recover the input
opponent vector by subtracting the same interpolated target \(T(|J_A|)\)
that the forward step added.

Appearance first expands the [rational chroma shoulder](../theory/color.md#rational-chroma-slope)
along its hue-preserving path. A nonpositive inverse denominator marks an
unreachable target. At the recovered lightness, invert the faded stop gain
on chroma radius, then undo Saturation Contrast. The radial derivative of
the faded gain is positive throughout the full ±4-stop range.
The [Lean proofs](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-next-blender/proofs/PerceptualGrade/GradeCurves.lean)
establish exact inversion of Adaptance and monotonicity of the faded
chroma gain in real arithmetic.

## Forward-only Output

[Output](../theory/hk-guard.md) can map several negative inputs to zero.
The reference `Model` and both Stack directions operate on signed linear
color before this lossy step. In Resolve, **Open Inverse** reverses the
A02 grade with matching settings, ending with the inverse Linear matrix.
This requires an invertible matrix and a color in the open transform's
range. Clipped channels cannot be recovered.

## Reference full-grade inverse

`Model.inverse_xyz` first tries an analytic prior and checks it against the
complete open forward path. When needed, it searches a fixed multistart set in
asinh canonical RGB coordinates with up to 128 damped least-squares iterations.
Candidates are evaluated through the complete forward transform. A result is
`root` when its scaled maximum residual is at most \(2\times10^{-10}\),
`approximate` for the best finite candidate outside that tolerance, and
`invalid` for nonfinite input. Among roots found by the search it selects the
one nearest the linear prior. This finite search does not establish global
uniqueness or enumerate every possible preimage.

## Grade Stack inverse

Blender composes complete entries in order, passing RGB between entries. Its
Stack LUT samples that sequence in a fixed ACEScg grid. An inverse entry
constructs a candidate from the reversed stage operations and evaluates it
through the full open-range forward Grade. If the candidate fails or exceeds
tolerance, both the CPU and GPU bakers can choose a linear prior with a
smaller error. For a target ACEScg triple \(y\), the normalized residual
is the maximum absolute channel error divided by
\(\max(3\times10^{-5},10^{-4}\max_i|y_i|)\). Each bake counts grid
vertices where any inverse entry exceeds one and records the largest
normalized residual. A nonfinite inverse result fails the bake.
The [Stack guide](../guide/inverse-stack.md) describes the resulting diagnostics
and lifecycle. The reference Stack likewise passes RGB between complete
entries and requires verified roots for inverse entries. Its `BakeStack`
currently supports CPU only.
