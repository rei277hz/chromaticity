# Forward and inverse math

The analytic reference `Model`, Resolve DCTL chain, and Blender Grade share
the following order. The products adapt input and output coordinates and use
finite-precision implementations.

$$
\text{Linear}\to\text{cone encode and open chart}\to\text{Warp6}
\to\text{Tone}\to\text{Adaptance}\to\text{Appearance}
\to\text{close chart}\to\text{Output}\to\text{decode}.
$$

The DCTL boundary is scene-linear XYZ D65. Blender converts its working RGB
to and from the Grade coordinates. The reference supports its documented RGB
spaces and XYZ, with D65 and a 203-nit reference. Its default forward path
accepts signed values without an AP1 cube projection. Output evaluates H–K
repair against final physical energy, applies Density and optional saturation
compression, and then decodes. The [appearance coordinates](../theory/structure.md),
[Tone](../theory/tone.md), [color operations](../theory/color.md), and
[Output](../theory/hk-guard.md) chapters give the stage equations.

In Blender, standalone Grade also tests decoded output against the
ACEScg/AP1 cube \([0,1024]^3\) before scene-space conversion. The
complete-Grade inverse contracts below apply to the reference or to the
open-range Blender Stack.

At magnitudes up to 200, opening and closing preserve the cone response.
For a bounded response \(q\) with \(200<|q|<400\), the opened response is
\(r=\operatorname{sgn}(q)\,40000/(400-|q|)\). Closing a response with
\(|r|>200\) returns \(\operatorname{sgn}(r)(400-40000/|r|)\), inside the
physical response pole. The signed energy
\(E=J_A|J_A|\) carries information that could be lost if reconstructed from
rounded H–K lightness and chroma.

## Warp inverse and admissibility

For an input hue, Warp interpolates two adjacent anchor matrices \(A(h)\)
and stops \(e(h)\). With pre-matrix chroma \(C\) and half-influence \(s\),
its exposure gain is \(2^{e(h)C^2/(C^2+(s|J_A|)^2)}\). The matrix and
common gain act on the opponent plane, and the same gain acts on \(J_A\).
Exact neutrals retain unit gain.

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
preserving the ratio of chroma to signed achromatic lightness. Adaptance keeps
the coordinate perpendicular to its target \(T\). For output \(q\) and
nonzero \(T\), bisect \(m=W(q-mT)\) on \([0,5/4]\) and recover the input
as \(q-mT\). The forward coordinate along \(T\) is strictly increasing, so
the bracket contains exactly one root.
Appearance first inverts the faded stop gain on chroma radius, then undoes
Saturation Contrast. The radial derivative is positive
throughout the full ±4-stop range. The [Lean proofs](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-next-blender/proofs/PerceptualGrade/GradeCurves.lean)
establish both monotonicity results in exact arithmetic. Output's optional
saturation shoulder and Density have inverse operations within their valid
ranges. H–K repair can alter the state, so a candidate assembled from local
inverses must be evaluated against the complete forward Grade.

In Resolve, reverse XYZ Output first, then Appearance, Adaptation, Tone
and Warp. Inverse XYZ Output converts XYZ D65 to cone responses and retraces
the same chroma path. Keep the Output variant and settings matched. A
detected invalid inverse produces magenta.

For both Direct Focus paths, the output preserves the neutral intercept
and the knee intersection. The inverse recovers them from the mapped point,
undoes the rational shoulder and restores lightness along the same path.
The [Lean proof](https://github.com/rei277hz/chromaticity/blob/main/libraries/perceptual-grade-reference/proofs/PerceptualGrade/DirectFocusOutput.lean)
shows that with limiting off this recovers signed lightness and chroma at
fixed hue in exact arithmetic, including zero steering and horizontal paths.

With limiting enabled, the proof requires lightness strictly between black
and cube white and a compressed color strictly inside the selected RGB cube.
For nonzero chroma it also requires a radius below the fitted atlas limit
after correction against the cube faces. Neutrals skip the atlas lookup.
Under these conditions the limiter leaves the color unchanged. Clipping
loses information.

## Reference full-grade inverse

`Model.inverse_xyz` first tries an analytic prior and checks it against the
complete forward path. When needed, it searches a fixed multistart set in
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
