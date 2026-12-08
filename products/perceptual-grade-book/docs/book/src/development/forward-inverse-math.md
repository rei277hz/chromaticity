# Forward and inverse math

This chapter specifies the current Perceptual Grade model and the adapter
contracts used by its products. The analytic reference in
`libraries/perceptual-grade-reference` is the authority for appearance-space
operations. Blender and Resolve adapt that model to different execution and
export boundaries, so their complete transforms are not interchangeable.

The equations below describe real-valued operations. Product kernels evaluate
them in finite precision and may use bounded numerical solvers. An inverse
claim always names the map and domain it covers.

## Model overview

For an RGB input (x), a reference forward grade has this structure:

$$
x \xrightarrow{\text{Linear}} x_1
\xrightarrow{\text{appearance encode}} (J_A,a,b,E)
\xrightarrow{\text{Tone and chroma}} q_2
\xrightarrow{\text{Color and Warp}} q_3
\xrightarrow{\text{H--K repair}} q_g
\xrightarrow{\text{decode and export}} y.
$$

The reference default is Original Unified Chroma, which integrates Tone and
chroma as 2–3A. Nondefault legacy Tone/J/C settings select a compatibility
path. Optional Stage 3B ChartWarp follows 2–3A when configured. The detailed
[Tone](../theory/tone.md), [Color](../theory/color.md),
[H--K repair](../theory/hk-guard.md), and
[Grade Stack](../guide/inverse-stack.md) chapters cover the model and product
boundaries.

| Product path | Forward operations | Inverse contract |
| --- | --- | --- |
| Analytic reference `Model` | Linear, appearance encoding, default Original Unified Chroma 2–3A, optional Stage 3B ChartWarp, and reference RGB boundary handling | Full RGB inverse searches and forward-validates candidates. 2–3A has a uniqueness proof; optional Stage 3B has component monotonicity results and bounded scalar inverse routines. |
| Blender Grade Stack | Ordered Grade entries in fixed AP1-D65 coordinates, then one sampled Stack LUT and the scene boundary | The Stack inverse uses a bounded 12-iteration damped fit where needed. The LUT records approximation residuals for affected vertices. |
| Resolve DCTL chain | Linear, XYZ Input, Warp, Tone, Adaptation, Appearance, then XYZ Output with H--K repair and optional output effects | Warp, Tone, Adaptation, and Appearance expose local Direction controls. Apply inverses in reverse stage order. |

## Coordinates and carried state

The appearance chart is represented by

$$
q=(H,a,b),\qquad C=\sqrt{a^2+b^2},\qquad
E=J_A\lvert J_A\rvert.
$$

Here (J_A) is the achromatic lightness and (H=J_{\mathrm{HK}}) includes
the chroma contribution. (E) is carried separately because recovering it
from rounded (H) and (C) can lose small signed values. With

$$
B=\sqrt{66C},\qquad M=\sqrt{J_A^2+66C},
$$

the signed H--K coordinate is

$$
H=\begin{cases}
M,&J_A\ge0,\\
2B-M,&J_A<0.
\end{cases}
$$

Tone and tonal selection use (M), not the reflected negative-side (H).
Chroma changes scale ((a,b)) along its current direction. The signed
appearance state retains both (J_A) and (E) across operations that need
them.

## Linear and appearance encoding

Let (P) convert the selected scene-linear RGB space to XYZ, (W_s) be the
source white, (W_d) the Grade white, and (A) the CAT16 matrix. The white
adaptation is

$$
M_{\mathrm{CAT}}=A^{-1}
\operatorname{diag}\!\left(\frac{AW_d}{AW_s}\right)A.
$$

Directional balance, spread, and heading form a white-preserving matrix
\(M_{\mathrm{dir}}\). Exposure (e), in stops, completes Stage 1:

$$
M_1=2^e M_{\mathrm{dir}}M_{\mathrm{CAT}},\qquad
X_1=M_1 P x.
$$

The complete reference currently fixes the Grade white to D65 and its viewing
reference to 203 nits. Its linear settings may supply a complete XYZ matrix
instead of the control-derived matrix. See [Linear](../theory/linear.md) for
the directional basis and the product-specific scene-space adapters.

For appearance encoding, normalize CAT16 cone responses by the destination
white. For a normalized cone value (n_i), the signed response is

$$
p_i=(F_L\lvert n_i\rvert)^{0.42},\qquad
r_i=\operatorname{sgn}(n_i)\frac{400p_i}{27.13+p_i}.
$$

The achromatic response (A_c=2r_R+r_G+0.05r_B) yields

$$
J_A=100\operatorname{sgn}(A_c)
\left\lvert\frac{A_c}{A_w}\right\rvert^\gamma.
$$

The opponent rows convert ((r_R,r_G,r_B)) to a preliminary pair
\((a_o,b_o)\). modCAM16's hue eccentricity factor \(\epsilon(\theta)\)
then sets the chart radius and direction:

$$
(a,b)=\frac{1204\epsilon(\theta)}{A_w}(a_o,b_o).
$$

Exact neutrals use (a=b=0). The encoder also handles the response pole with
retained response margins. The [Color theory chapter](../theory/color.md)
defines those eccentricity and opponent terms in full.

## Integrated Tone and Chroma

The reference's default 2–3A map applies its Tone curve first, then evaluates
both chroma maps at the resulting achromatic lightness. For input
\((J_{A,0},a_0,b_0)\), let

$$
C_0=\sqrt{a_0^2+b_0^2},\qquad
M_0=\sqrt{J_{A,0}^2+66C_0}.
$$

$$
R(C;G_l,G_h,k)=C\frac{G_lk+G_hC}{k+C},
$$

The Tone map below supplies \(J_{A,T},C_T,a_T,b_T\) used by these chroma
controls. Here \(C\) and the opponent direction refer to the post-Tone state.
The radial map has positive endpoint gains \(G_l,G_h\) and knee \(k\ge0\).
For Muted/Vivid gains \(g_m,g_v\) in stops, the saved Saturation Crossover
coordinate (\xi_c\in[0,0.99]) defaults to 0.5. It uses the HDR Color Picker's
compressed saturation representation. Decode it to the raw radius ratio

$$
\rho_c=\frac{34.09902169100728}{75}
\frac{\xi_c}{\sqrt{1-\xi_c^2}},
$$

where the constant is `RADIUS_K` produced by
`//libraries/hdr-color-picker-core:radius_fit`. The radial knee is

$$
G_l=2^{g_m},\qquad G_h=2^{g_v},\qquad
k_c=\lvert J_{A,T}\rvert\rho_c\sqrt{\frac{G_h}{G_l}},\qquad
C_1=R(C_T;G_l,G_h,k_c),
$$

At a positive crossover and nonzero \(J_{A,T}\), the curve applies the geometric
mean gain \(\sqrt{G_lG_h}\) at \(C=|J_{A,T}|\rho_c\). When \(k_c=0\), the map is
the linear gain \(G_h\). Exact neutrals stay neutral. For positive \(k_c\), the gain
tends toward the Muted endpoint as chroma approaches zero.

Shadow and Highlight Chroma apply a second radial map. Define

$$
u=\min\!\left(1,\left\lvert\frac{\lvert J_{A,T}\rvert}{J_c}-1\right\rvert\right),
\qquad s(u)=u^2(3-2u),
$$

where \(J_c=100c_T\) is the Tone Crossover. Its normalized control
\(c_T\in[0.1,1.4]\) defaults to \(0.45\). The amount \(d\) is the Shadow
setting below the crossover and the Highlight setting above it, multiplied by
\(s(u)\). Then

$$
k_T=\frac{35}{75}\frac{|J_{A,T}|}{9},\qquad
C_2=R\!\left(C_1;1,2^d,k_T\right),\qquad
(a_2,b_2)=\frac{C_2}{C_T}(a_T,b_T),
$$

with the zero-chroma case defined as \((a_2,b_2)=(0,0)\). This fade reaches
unity at the crossover and approaches the selected Shadow or Highlight amount
away from it. Both chroma maps use post-Tone \(J_{A,T}\); the second receives
the first map's output \(C_1\).

Let \(x_i\) be the strictly increasing source knots after Black compression
and normalization by the compressed Highlights anchor, and let \(y_i\) be
their fixed normalized targets. The Tone curve slope and residual rises are

$$
m=\min_i\frac{y_{i+1}-y_i}{x_{i+1}-x_i},\qquad
r_i=y_{i+1}-y_i-m(x_{i+1}-x_i)\ge0.
$$

With Fit (f\in[-2,2]), set (w=0.05\,2^{-f}). For each adjacent knot
pair, define the integrated sigmoid window

$$
K_i(t)=\int_0^t\left[
\sigma\!\left(\frac{v-x_i}{w}\right)-
\sigma\!\left(\frac{v-x_{i+1}}{w}\right)\right]dv,
\qquad
F(t)=mt+\sum_i r_i\frac{K_i(t)}{K_i(1)}.
$$

The nonnegative residuals and positive \(m\) make \(F\) strictly increasing.
Input Black compression first maps normalized \(z\ge0\) to

$$
B_b(z)=z\frac{z+b}{z+2b},
$$

where \(b\) is the black parameter in normalized J, with identity when
\(b=0\). If \(S\) is the compressed normalized Highlights source anchor, the
curve argument for input \(M_0\) is \(t=B_b(M_0/100)/S\), and its output
magnitude is \(M_T=100F(t)\). One positive ray gain gives

$$
g_T=\frac{2M_T^2}
{\operatorname{hypot}(66C_0,2J_{A,0}M_T)+66C_0},\qquad
(J_{A,T},a_T,b_T)=g_T(J_{A,0},a_0,b_0),\qquad C_T=g_TC_0.
$$

The same positive gain scales \(C_0\) and \(|J_{A,0}|\), preserving
modCAM16 saturation when \(J_{A,0}\ne0\). The zero denominator uses the
black limit. Tone landmarks and effective peak selection are described in
[Saturation-preserving Tone](../theory/tone.md).

### Inverse of the integrated map

For fixed post-Tone \(J_{A,T}\), solving \(y=R(C;G_l,G_h,k)\) gives

$$
G_hC^2+(G_lk-y)C-yk=0.
$$

When \(G_l,G_h>0\), its radial derivative is positive for \(C\ge0\). It has
one nonnegative solution, including the \(k=0\) limit \(C=y/G_h\). The implementation
uses a scaled, cancellation-resistant quadratic evaluation. The inverse undoes
the Shadow/Highlight map, then the Muted/Vivid map, using \(J_{A,T}\). It then
inverts Tone and recovers the input ray scale.

Black compression is strictly increasing on (z\ge0), and the Tone curve
has positive slope everywhere. Its inverse therefore has one nonnegative
solution. The implementation brackets and bisects this scalar root, then
recovers the input ray scale. Thus the integrated stage has a unique
real-valued inverse even though its Tone calculation uses a numerical solve.
The exact-real result is proved in
`libraries/perceptual-grade-reference/proofs/PerceptualGrade/UnifiedChroma.lean`.
The proof covers this integrated map and ends at its handoff to Color/Warp.

## Stage 3B Warp and H--K boundaries

Stage 3B operates on signed appearance triples (J_A,a,b). Its four tonal rows
use six Rec.709 hue handles. Hue rotations and positive cyclic gap ratios set
the target hue ring; chroma stops and Scale stops are specified per handle;
Adaptance has one a/b destination per tonal row. The reference's
`ChartWarp` is optional. The legacy five-stage Resolve chain follows this
Stage 3B model. Its seven-stage successor uses the two-axis Warp described
under [Resolve DCTL](#resolve-dctl).
Blender's Stage 3 Warp is a separate TonalWeb and Adaptance implementation,
described under [Product boundaries](#product-boundaries).

The reference ChartWarp applies its components in this order:

$$
\text{hue/chroma web}\;\to\;\text{Adaptance}\;\to\;\text{radial Scale}.
$$

Tonal fields use a C² quintic interpolation between the four anchors. The hue
map preserves cyclic order within each row and fades to identity at neutral.
Chroma uses positive monotone radial maps with a neutral toe. Adaptance moves
the opponent pair toward its tonal destination. Scale integrates positive
tone- and hue-dependent slopes along the appearance ray, producing a strictly
increasing radial map. See [Color](../theory/color.md) for the control layout
and component contracts.

The optional reference `ChartWarp` does not invoke the legacy internal H--K
guard, even when `Model` is created with `hk_guard=True`. Its three maps are
separate from H--K repair. Resolve performs H--K repair in XYZ Output after
Warp; Blender's separate Stage 3 Warp has its own H--K guard. The legacy
reference Color path retains its guarded ordering for compatibility. See
[Bounded H--K guard](../theory/hk-guard.md) for the guard map and export cube.

## Product boundaries

### Reference and Blender

The reference's full RGB entry applies the AP1 input repair required by its
Blender-compatible boundary. Its exported RGB path decodes the carried
appearance state and, when requested, applies the actual-decoder cube guard in
([0,1024]^3). That projection is lossy. Appearance-state Stack handoffs
carry repaired state directly and avoid an intermediate RGB export.

The Blender extension integrates Tone and Chroma in Stage 2. Its Stage 3 Warp
uses the product's prepared TonalWeb and Adaptance fields with its own H--K
guard; it is distinct from the reference `ChartWarp` and Resolve Cone Warp
model. A Stack composes entries in fixed AP1-D65 coordinates and samples the
whole sequence once. Forward and inverse entries can hand off appearance
state without decoding it between entries. Only final export uses the AP1
boundary. The [Stack guide](../guide/inverse-stack.md) describes its LUT
lifecycle and user-visible approximation report.

### Resolve DCTL

Resolve uses seven serial DCTLs. Linear adjusts scene-linear XYZ D65. XYZ Input
converts to signed cone responses. Cone Warp transforms the opponent plane
and applies hue-dependent Exposure. Cone Tone applies the saturation-preserving
tone curve. Cone Adaptation applies tonal a/b targets interpolated linearly in
post-Tone absolute (J_A). Cone Appearance applies Saturation Contrast around a
pivot, Muted Gain, and tonal chroma controls. XYZ Output performs H--K repair,
applies Subtractive Density to achromatic lightness, optionally compresses
saturation, and decodes to XYZ D65.

At each of the six Warp anchors (30°, 90°, …, 330°), let \(r\) be the unit
vector at that hue and \(p\) its counterclockwise perpendicular. Spread and
Hue Offset independently scale and rotate each vector to give \(r'\) and
\(p'\). The anchor matrix in the common opponent basis is
\(A=r'r^\mathsf{T}+p'p^\mathsf{T}\). Warp linearly interpolates the
neighboring matrices and Exposure stops by incoming hue. At 0° it uses an
equal blend of the 330° and 30° anchors.
It applies the interpolated matrix to \((a,b)\). It then multiplies both
opponent coordinates and signed \(J_A\) by the same exposure gain. Exact
neutrals pass through with unit gain. For source chroma \(C>0\), Warp
multiplies the interpolated stops by \(C^4/(C^4+(h|J_A|)^4)\). The Warp
half-influence saturation \(h\) defaults to 0.25. Inverse Warp first undoes
the opponent matrix. The common gain cancels from the weight, so the inverse
can recover the exposure by negating the same weighted stops.

Subtractive Density scales \(|J_A|\) by \(10^{-D s^2/(s^2+p^2)}\) for
nonzero \(J_A\), where \(s=C/|J_A|\), \(D\) is Subtractive Density, and
\(p\) is Density Pivot. The operation preserves the sign of \(J_A\), chroma,
and hue. Subtractive Density defaults to 0 (off) and ranges from 0 to 0.60.
Density Pivot defaults to 0.50 and ranges from 0.05 to 8. Saturation
Compression uses the resulting saturation and defaults to off.
Resolve does not apply the Blender AP1 input repair or AP1 cube boundary.
Signed and above-range XYZ values are retained by the cone chain.

Resolve applies H--K repair at XYZ Output. The
optional reference ChartWarp has no internal H--K repair, and the Blender
extension has its own adapter. A Color-node inverse must be evaluated within
the matching product chain, not substituted for another product's inverse.

## Inverse contracts

### Reference full-grade inverse

`Model.inverse_xyz` searches for candidates to the complete exported forward
map. It works in asinh canonical RGB coordinates, uses a fixed multistart set,
and applies damped least-squares updates with a 128-iteration cap. Every result
is evaluated again through the complete forward path. A row is reported as
`root` only when its scaled maximum residual is at most \(2\times10^{-10}\).
Otherwise it reports the best candidate as `approximate`; nonfinite rows are
`invalid`.

Among the roots found, the solver chooses the one nearest its linear prior.
The seed set is finite, so it does not enumerate every possible preimage or
prove that a closer root was not missed. The separate reference Stack oracle
searches inside the nonnegative AP1 cube and also reports residuals rather than
claiming uniqueness.

### Blender Stack inverse

The Stack inverse reverses Tone/Chroma analytically where possible. It uses
the quadratic radial inverses and a bounded bisection for the Tone curve. If
the direct candidate does not reproduce the target closely enough, Blender
uses a bounded 12-iteration damped fit over the three appearance coordinates
at the input to its own Warp. It then undoes Tone/Chroma and validates each
candidate through the complete forward Grade against the requested appearance
or RGB target. A Stack LUT may therefore contain approximate inverse
vertices. The product reports their count and worst residual instead of
treating an approximation as an exact root.

The 2–3A uniqueness proof is specific to signed appearance triples and does
not by itself prove the full Blender Stack inverse unique. Blender's damped
fit and the reference's full RGB inverse validate candidates against their
complete forward paths; neither claims global uniqueness.

### Resolve DCTL Direction

Warp, Tone, Adaptation, and Appearance can each be placed in inverse Direction.
Their local inverse branches reverse their corresponding forward operations.
The Warp inverse solves for the source hue whose interpolated matrix maps to
the destination hue, then undoes the matrix at that source hue. At this
point the chroma-to-lightness ratio equals its original value because the
common Exposure gain cancels. The inverse can then reconstruct and remove
that gain, including within the near-neutral fade. Warp requires positive
matrix determinants throughout each sector and a strictly increasing hue map
covering exactly one turn. Both directions propagate the invalid diagnostic
when the settings fail these checks. To undo the complete
grade, apply inverse Appearance, Adaptation, Tone, then Warp before XYZ Output.
Final H--K repair, Subtractive Density, and optional saturation compression
occur after those inverses.

The distinction is between a unique inverse for the integrated 2–3A map on
signed appearance triples and a full product inverse. Only the former has the
exact-real uniqueness theorem. A measured residual establishes reproduction
for a particular candidate; it does not establish global uniqueness.
