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
opponent pair. Exposure scales \(J_A\), \(a\), and \(b\) together, using
pre-matrix chroma \(C\):

$$
w=\frac{C^4}{C^4+(h|J_A|)^4},\qquad g=2^{ew}.
$$

Here \(e\) is the interpolated Exposure in stops and \(h\) is the
half-influence saturation, default 0.25. Exact neutrals receive unit gain.
The common scale preserves the post-matrix chroma-to-lightness ratio.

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
The reach is controlled by half-saturation times \(|J_A|\), with a default
half-saturation of 0.25. Adaptance preserves \(J_A\) and its signed energy.

![Adaptance destinations across tone](../assets/figures/adaptance-targets.svg)

<p class="figure-caption">Four destinations interpolate by post-Tone absolute achromatic lightness and fade toward zero below Shadows.</p>

## Appearance

Appearance changes chroma at fixed \(J_A\) and hue. It applies Chroma
Contrast around the Saturation Pivot, then Chroma Gain. The English DCTL
labels these two multipliers **Saturation Contrast** and **Muted Gain**.
Contrast holds the pivot fixed and Gain scales the resulting radius. Both
multipliers default to 1. For picker pivot \(u\) and \(j=|J_A|\), the pivot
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

Shadow and Highlight Chroma act on \(C_1=\text{Chroma Gain}\cdot C_c\).
Let \(m\) be the C Tone Crossover in normalized lightness (default 0.45)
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
C_{\rm out}=C_1\left(1+(2^t-1)\frac{C_1}{C_1+k}\right).
$$

At nonzero lightness this adjustment fades near gray and approaches the
selected stop gain at high chroma. Exact neutrals stay neutral. Both tonal
adjustments default to zero.

![Appearance chroma mapping](../assets/figures/appearance-chroma.svg)

<p class="figure-caption">Chroma Contrast and Gain shape the radius before the tonal chroma adjustment.</p>

Output closes the chart, performs H–K repair, and applies Density and optional
saturation compression before decoding. Its equations are in
[H–K repair and Output](hk-guard.md).
