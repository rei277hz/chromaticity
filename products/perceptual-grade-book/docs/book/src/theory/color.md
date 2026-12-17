# Warp, Adaptance and Appearance

The current grading chain applies Warp before Tone, then Adaptance and
Appearance. The reference, Resolve DCTL and Blender implement these stages in
the same order. They operate on the opened appearance chart with signed
achromatic lightness \(J_A\) and opponent coordinates \((a,b)\).

## Six-anchor Warp

Warp uses six fixed input hue anchors at 30°, 90°, 150°, 210°, 270° and
330°. At each anchor, radial and perpendicular Spread and Hue Offset form a
2×2 matrix. Neighboring matrices and Exposure stops interpolate linearly by
input hue, including across the 330°–30° boundary. Resolve, the LUT fitter
and the reference also interpolate Exposure Bend radii independently by
the same hue. The matrix acts on the opponent pair. Exposure scales
\(J_A\), \(a\), and \(b\) together using pre-matrix saturation \(S=C/|J_A|\).

$$
F(x)=\frac{S^2}{S^2+x^2},\qquad
w=F(h)+2(0.5-r)\,4F(r)(1-F(r)),\qquad g=2^{ew}.
$$

Here \(e\) is the interpolated Exposure in stops, \(h\) is the shared
Half-Influence Saturation for the base curve, and \(r\) is the interpolated
Exposure Bend radius. The base curve defaults to \(h=0.25\). Bend defaults to
\(r=0.50\) at all six anchors and ranges from 0.35 to 1.00. The added term
peaks at \(S=r\), fades quadratically toward neutral, and tends to zero at
high saturation. The weight can exceed one or turn negative. With zero
lightness and positive chroma, the weight is one. Exact neutrals receive
unit gain. The common scale preserves the post-matrix chroma-to-lightness ratio.

![Warp Exposure effectiveness for three Bend radii](../assets/figures/warp-exposure-bend.svg)

<p class="figure-caption">At a shared half-influence saturation of 0.25, moving Bend inward to 0.35 can amplify the chosen stops. Moving it outward to 1.00 can reverse their sign at middle saturations.</p>

Every accepted Warp must have positive sector determinants, positive angular
derivative and one turn around the hue circle. Blender projects edits onto
its certified reachable region. The DCTL checks admissibility and propagates
an invalid result for settings that fail. A conservative exact-real witness
covers all anchors simultaneously with spreads within ±10%, hue offsets
within ±12°, and the full allowed Exposure and half-influence ranges. The
wider runtime checks use sector-specific bounds. See the
[Warp projection policy](../development/policies.md#warp-projection-certify-each-complete-grade)
and [forward and inverse mathematics](../development/forward-inverse-math.md).

## Adaptance

After Tone, Adaptance interpolates four a/b destinations at the output
Shadows, Midtones, White and Highlights anchors using \(|J_A|\). Below the
first anchor the destination fades linearly to zero at black. Above the last
anchor it remains constant. A bounded scalar displacement moves neutral
colors to the selected destination and limits its reach into chromatic colors.
Write \(p=(a,b)\), let \(T\) be the interpolated target, and set
\(R=h|J_A|\) using Adaptance's own Half-Influence Saturation. The forward
step for a nonzero target is

$$
W(p)=\frac{R^2+\tfrac54\|T\|^2}
{R^2+\|T\|^2+\|p+T/2\|^2},\qquad p'=p+T\,W(p).
$$

A zero target gives the identity. A nonzero target maps \(0\) to \(T\)
and \(-T\) to \(0\), keeping the perpendicular coordinate and signed energy.
In the small-tint limit the weight approaches \(R^2/(R^2+C^2)\), the
complement of Warp's base exposure weight for the same slider value. A finite
target broadens and recenters this profile. Forward evaluation uses only
arithmetic. The inverse solves for one scalar in \([0,5/4]\).

![Adaptance destinations across tone](../assets/figures/adaptance-targets.svg)

<p class="figure-caption">Four destinations interpolate by post-Tone absolute achromatic lightness and fade toward zero below Shadows.</p>

## Appearance

Appearance changes chroma at fixed \(J_A\) and hue. It applies
**Saturation Contrast** around the **Saturation Pivot**. Contrast holds the
pivot fixed and defaults to 1. For picker pivot \(u\) and \(j=|J_A|\), the pivot
chroma is

$$
C_p=j\,\frac{34.09902169100728}{75}\frac{u}{\sqrt{1-u^2}}.
$$

For nonzero input chroma \(C\) and contrast multiplier \(g\), contrast
maps the radius to

$$
C_c=
\begin{cases}
\displaystyle\frac{C}{g(1-C/C_p)+C/C_p}, & C<C_p,\\[4pt]
g(C-C_p)+C_p, & C\ge C_p.
\end{cases}
$$

Shadow and Highlight Chroma act on \(C_c\).
Let \(m\) be the Tone Crossover in normalized lightness (default 0.45)
and \(w\) its width multiplier (default 1). The offset \(z\) selects the
Shadow setting below the crossover and the Highlight setting above it.
For the selected stop setting \(T\), the effective amount \(t\) is

$$
z=\frac{j/(100m)-1}{w},\qquad v=\min(1,|z|),\qquad
t=T\,v^2(3-2v).
$$

The resulting chroma is

$$
k=\frac{35}{75\cdot9}j,\qquad
C_{\rm out}=C_c\,2^{t\,C_c/(C_c+k)}.
$$

At nonzero lightness this adjustment fades near gray and approaches the
selected stop gain at high chroma. At \(C_c=k>0\), a +2-stop setting
at full tonal influence gives +1 stop. Exact neutrals stay neutral. Both tonal
adjustments default to zero.

![Appearance chroma mapping](../assets/figures/appearance-chroma.svg)

<p class="figure-caption">Saturation Contrast shapes the radius before the tonal chroma adjustment.</p>

After the chart closes, Resolve, the fitter and the reference model share
the [horizontal gamut limiter](hk-guard.md#resolve-xyz-output).
