# Warp, Toning and Appearance

The PG 0.1 reference and both host implementations operate in the open
chart \((J_A,a,b)\). Warp has two positions in the sequence. Hue and
Density precede [Tone](tone.md). Exposure follows global saturation.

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

Black Level precedes Toning. The five anchors are −9.5, −4.25, −1 and 0 stops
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

Global saturation preserves hue and \(J_A\). Apply
**Saturation Contrast** around the fixed compressed pivot of 0.45. Contrast holds the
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

<p class="figure-caption">Shadow Saturation of 0.5 and Saturation Contrast of 0.7 at three input lightnesses.</p>

## Regional saturation

Before Black Level, map the H–K magnitude to a smooth coordinate that
places white at 0.8 and the 1,000-nit reference at 1. Shadow Saturation
fades out from 0.075 to the neutral point 0.525 with a bend at 0.325.
Highlight Saturation fades in from 0.525 to 1 with a bend at 0.7.
The weight \(w\) varies between zero and one. Each branch integrates
a smoothstep on either side of the bend.

For the active adjustment \(d\) between −1.6 and 1.6, set
\(a=1-d/2,\ b=1+d/2\). Apply the global saturation mapping temporarily
to measure compressed saturation \(u\) and remap it to

$$
v=(1-w)u+w\frac{bu}{a(1-u)+bu}.
$$

Both terms are monotone, and the end values stay at 0 and 1. Undo the
temporary global mapping, then restore H–K magnitude along the new ray.
The inverse uses the same weight because that magnitude is unchanged.
It solves a quadratic in \(u/(1-u)\) analytically. A neutral or a pixel
at zero \(J_A\) passes through unchanged.

## Warp Exposure

Use the final hue to interpolate Exposure stops linearly between the six
primary angles. The weighting depends on saturation after Toning and global adjustments,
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
