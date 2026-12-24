# Warp, Adaptance and Appearance

Blender and the analytic reference apply Warp before Tone, then Adaptance
and Appearance. They operate on the opened appearance chart with signed
achromatic lightness \(J_A\) and opponent coordinates \((a,b)\).
The [Resolve DCTL](../development/architecture.md#resolve-dctl-product) uses
the A02 operations described below.

## Resolve A02

Hue uses a monotone rational quadratic through six primary hues and the
six intervening midpoints. Density interpolates gain linearly on each half
of a sector. A midpoint trim of \(m\) stops sets the gain to
\(2^m\sqrt{g_0g_1}\) between primary gains \(g_0,g_1\). A ray adjustment
restores H–K brightness.

After Tone and Black Level, Toning interpolates offsets in cone opponent
coordinates before eccentricity correction. The five anchors are −7, −3.5,
−2 and 0 stops relative to 203 nits, followed by 1,000 nits. The offsets
fade smoothly to zero at black and extrapolate linearly above Highlights.
Saturation Contrast uses a fixed compressed pivot of 0.50, followed by an
overall gain in stops. Chroma compression uses a half-power shoulder and a
shadow slope transition at \(|J_A|=80\). Warp Exposure comes last and
uses the hue and saturation at that point. The remaining sections describe
the Blender and analytic reference equations.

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
Neutral Protection setting, which defaults to 0.25. At \(S=h\), half the
selected exposure applies. The curve starts at zero for neutral colors and
approaches one as saturation increases. At zero lightness, chromatic colors
receive the full exposure. Exact neutrals receive unit gain. The common scale
preserves the post-matrix chroma-to-lightness ratio.

![Warp Exposure effectiveness across saturation](../assets/figures/warp-exposure-effectiveness.svg)

<p class="figure-caption">Exposure effectiveness fades from zero at neutral to one at high saturation, with half influence at the selected saturation.</p>

Every accepted Warp must have positive sector determinants, positive angular
derivative and one turn around the hue circle. Blender projects edits onto
its certified reachable region. A conservative exact-real witness
covers all anchors simultaneously with spreads within ±10%, hue offsets
within ±12°, and the full Exposure and Neutral Protection ranges. The
wider runtime checks use sector-specific bounds. See the
[Warp projection policy](../development/policies.md#warp-projection-certify-each-complete-grade)
and [forward and inverse mathematics](../development/forward-inverse-math.md).

## Adaptance

After Tone, Adaptance interpolates four a/b destinations at the output
Shadows, Midtones, White and Highlights anchors using \(|J_A|\). Below the
first anchor the destination fades linearly to zero at black. Above the last
anchor it remains constant. For opponent coordinates \(p=(a,b)\) and
interpolated target \(T(|J_A|)\), the forward and inverse steps are

$$
p'=p+T(|J_A|),\qquad p=p'-T(|J_A|).
$$

Signed achromatic lightness and energy stay fixed, so the inverse uses the
same target. A neutral moves to \(T\) and \(-T\) moves to neutral.
At a given lightness, the distance between any two opponent vectors stays
constant even when their individual hues and chromas change.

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
Otherwise, let \(r\) be **Compression Slope**. For \(j>0\), the path holds
\(F(j)-r C\) constant, with a fixed join at \(A=60\).

$$
F(j)=\begin{cases}
2A-A^2/j, & 0<j<A,\\
j, & j\ge A.
\end{cases}
$$

The reciprocal curve meets the straight line with unit derivative.
The lightness change per unit chroma is \(r(j/A)^2\) below the join and
\(r\) above it. The slope eases to zero at black. It stays constant through
highlights, including values beyond the LUT cube’s white point.

Find the intersection with \(C=s j\) by solving
\(F(j_0)-r s j_0=F(j)-r C_t\). The constraint \(|r|s\le0.90\)
ensures a unique solution because \(F'(j)\ge1\). For zero lightness,
take \(j_0=j_{\rm out}=0\) and change only chroma.

With \(C_0=s j_0\), compress the excess \(e=C_t-C_0\) and recover lightness.

$$
C_{\rm out}=C_0+\frac{e}{1+q e/100},\qquad
F(j_{\rm out})=F(j)+r(C_{\rm out}-C_t)\quad(j>0).
$$

Restore the input sign of \(J_A\) and scale the opponent coordinates by
the chroma ratio. Inverse Appearance finds the same intersection and
recovers \(e=e_{\rm out}/(1-q e_{\rm out}/100)\) before undoing the
two earlier adjustments. A nonpositive denominator means the requested
chroma lies outside the shoulder’s range.

After the chart closes, Blender and the analytic reference can apply
[RGB Output compression](hk-guard.md).
