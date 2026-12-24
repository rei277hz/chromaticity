# Warp, Toning and Appearance

The A02_1000 reference and both host implementations operate in the open
chart \((J_A,a,b)\). Warp has two positions in the sequence. Hue and
Density precede [Tone](tone.md). Exposure follows chroma compression.

## Six-anchor Warp

The input hue anchors are Red, Yellow, Green, Cyan, Blue and Magenta at
30°, 90°, 150°, 210°, 270° and 330°. Add each Hue offset to its anchor.
Successive destinations must be distinct and their positive wrapped gaps
must total 360°. Each midpoint subdivides one gap, with the destination
fraction ranging from 0.05 to 0.95. The monotone rational quadratic through
the twelve hues uses harmonic means of adjacent angular rates as its knot
derivatives. Its inverse solves one quadratic in the destination half-sector.

Density uses positive anchor gains \(g=1+p/100\) for percentage \(p\).
A midpoint adjustment of \(m\) stops sets the gain between two primary
anchors to \(2^m\sqrt{g_0g_1}\). Interpolate gain linearly on each half of
the source sector. Rotate the opponent pair, scale by this gain, then
restore the original H–K magnitude along the new ray. The inverse recovers
the source angle first, so it can use the same density interpolation.
See the [Warp certificate](../development/policies.md#warp-projection-certify-each-complete-grade).

## Toning

Black Level precedes Toning. The five anchors are −7, −3.5, −2 and 0 stops
relative to 203 nits, then 1,000 nits. Convert these to neutral lightness.
Remove the hue-dependent eccentricity gain from each target pair and from
the pixel's opponent coordinates. Interpolate the resulting offsets in
\(|J_A|\) and add the offset to the pixel. Then reapply eccentricity at
the resulting hue.

From black to Shadows the interpolation fraction \(u\) becomes
\(u^2(3-2u)\). The remaining segments are linear, including extrapolation
above Highlights. The inverse subtracts the same offset because Toning
leaves signed \(J_A\) unchanged.

![Toning destinations across lightness](../assets/figures/toning-targets.svg)

<p class="figure-caption">Five Toning targets shift neutral colors. The first segment fades smoothly to black and the final segment extends beyond Highlights.</p>

## Appearance

Appearance preserves hue. Its first two adjustments hold \(J_A\) fixed.
The last adjustment can also change lightness. First, apply
**Saturation Contrast** around the fixed compressed pivot of 0.50. Contrast holds the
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

**Saturation** applies the global stop gain \(C_t=C_c\,2^t\).
Inverting the operation removes this gain before applying reciprocal
contrast at the same pivot.

![Appearance chroma mapping](../assets/figures/appearance-chroma.svg)

<p class="figure-caption">Saturation Contrast of 0.7 followed by Compression with a strength control of 0.5.</p>

### Half-power chroma shoulder

The final shoulder starts at the **Saturation Knee**. Decode its compressed
position \(u\) to a raw saturation \(s\) using the same scale as the pivot.

$$
s=\frac{34.09902169100728}{75}\frac{u}{\sqrt{1-u^2}}.
$$

For \(C_t\le s j\), or square-root strength control \(q=0\), the shoulder is the identity.
Otherwise, let \(r\) be **Compression Slope**. For \(j>0\), the path holds
\(F(j)-r C\) constant, with a fixed join at \(A=80\).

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
C_{\rm out}=C_0+\frac{e}{(1+q\sqrt{e/100})^2},\qquad
F(j_{\rm out})=F(j)+r(C_{\rm out}-C_t)\quad(j>0).
$$

Restore the input sign of \(J_A\) and scale the opponent coordinates by
the chroma ratio. Inverse Appearance finds the same intersection and
recovers \(e=e_{\rm out}/(1-q\sqrt{e_{\rm out}/100})^2\) before undoing the
two earlier adjustments. A nonpositive factor before squaring means the requested
chroma lies outside the shoulder’s range.

## Warp Exposure

Use the final hue to interpolate Exposure stops linearly between the six
primary angles. The weighting depends on saturation after compression,
\(S=C/|J_A|\). For interpolated stops \(e\) and Neutral Protection \(h\),

$$
w=\frac{S^2}{S^2+h^2},\qquad g=2^{ew}.
$$

Scale all three open coordinates by \(g\). At \(S=h\), half the selected
stops apply. The default \(h\) is 0.25. With zero lightness a chromatic
color receives full exposure, while neutrals always receive unit gain.
The scale preserves hue and saturation so the inverse can divide by it.

![Warp Exposure effectiveness across saturation](../assets/figures/warp-exposure-effectiveness.svg)

<p class="figure-caption">Exposure effectiveness rises from zero at neutral to one at high saturation.</p>

After closing and decoding the chart, a forward grade may apply
[RGB Output compression](hk-guard.md).
