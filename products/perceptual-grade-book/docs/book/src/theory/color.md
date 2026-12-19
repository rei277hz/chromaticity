# Warp, Adaptance and Appearance

The current grading chain applies Warp before Tone, then Adaptance and
Appearance. The reference, Resolve DCTL and Blender implement these stages in
the same order. They operate on the opened appearance chart with signed
achromatic lightness \(J_A\) and opponent coordinates \((a,b)\).

## Six-anchor Warp

Warp uses six fixed input hue anchors at 30°, 90°, 150°, 210°, 270° and
330°. At each anchor, radial and perpendicular Spread and Hue Offset form a
2×2 matrix. Neighboring matrices and Exposure stops interpolate linearly by
input hue, including across the 330°–30° boundary. The matrix acts on the
opponent pair. Exposure scales \(J_A\), \(a\), and \(b\) together using
pre-matrix saturation \(S=C/|J_A|\).

$$
w=\frac{S^2}{S^2+h^2},\qquad g=2^{ew}.
$$

Here \(e\) is the interpolated Exposure in stops and \(h\) is the shared
Half-Influence Saturation, which defaults to 0.25. At \(S=h\), half the
selected exposure applies. The curve starts at zero for neutral colors and
approaches one as saturation increases. At zero lightness, chromatic colors
receive the full exposure. Exact neutrals receive unit gain. The common scale
preserves the post-matrix chroma-to-lightness ratio.

![Warp Exposure effectiveness across saturation](../assets/figures/warp-exposure-effectiveness.svg)

<p class="figure-caption">Exposure effectiveness fades from zero at neutral to one at high saturation, with half influence at the selected saturation.</p>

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

Appearance preserves hue. Its first two adjustments hold \(J_A\) fixed.
The last adjustment can also change lightness. First, apply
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
C_t=C_c\,2^{t\,C_c/(C_c+k)}.
$$

At nonzero lightness this adjustment fades near gray and approaches the
selected stop gain at high chroma. At \(C_c=k>0\), a +2-stop setting
at full tonal influence gives +1 stop. Exact neutrals stay neutral. Both tonal
adjustments default to zero.

![Appearance chroma mapping](../assets/figures/appearance-chroma.svg)

<p class="figure-caption">Saturation Contrast shapes the radius before the tonal chroma adjustment.</p>

### Rational chroma slope

The final shoulder starts at the **Saturation Knee**. Decode its compressed
position \(u\) to a raw saturation \(s\) using the same scale as the pivot.

$$
s=\frac{34.09902169100728}{75}\frac{u}{\sqrt{1-u^2}}.
$$

For \(C_t\le s j\), or strength \(q=0\), the shoulder is the identity.
Otherwise, let \(r\) be **Compression Slope**, \(A<B\) the shadow and
highlight transitions, and \(W\approx1094.68337\) the neutral lightness at
linear \(Y=1024\). For \(0<j<W\), the path holds \(F(j)-r C\) constant.

$$
F(j)=\begin{cases}
2A-A^2/j, & j<A,\\
j, & A\le j\le B,\\
2B-W+(W-B)^2/(W-j), & B<j<W.
\end{cases}
$$

The reciprocal tails join the middle segment with unit derivative.
The lightness change per unit chroma is \(r/F'(j)\), which tends to zero
at either endpoint. At \(j=0\) or \(j\ge W\), the path is horizontal.
The upper endpoint places no cap on lightness.

Find the path’s intersection with \(C=s j\). Its chroma is \(C_0=s j_0\),
where \(F(j_0)-r s j_0=F(j)-r C_t\) on the interior and \(j_0=j\)
on a horizontal path. The constraint \(|r|s\le0.90\) ensures a unique
intersection because \(F'(j)\ge1\). Compress the excess \(e=C_t-C_0\).

$$
C_{\rm out}=C_0+\frac{e}{1+q e/100},\qquad
F(j_{\rm out})=F(j)+r(C_{\rm out}-C_t).
$$

Restore the input sign of \(J_A\) and scale the opponent coordinates by
the chroma ratio. Inverse Appearance finds the same intersection and
recovers \(e=e_{\rm out}/(1-q e_{\rm out}/100)\) before undoing the
two earlier adjustments. A nonpositive denominator means the requested
chroma lies outside the shoulder’s range.

After the chart closes, Resolve, Blender, the fitter and the reference model
share the same [RGB Output compression](hk-guard.md).
