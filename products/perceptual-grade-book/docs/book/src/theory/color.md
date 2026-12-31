# Warp, Toning and Appearance

The PG 0.1.3 reference and both host implementations operate in the open
chart \((J,a,b)\). Warp has two positions in the sequence. Hue and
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
the source sector. Evaluate both halves as offsets from their common
midpoint so that roundoff near a half-sector cannot select the opposite
endpoint. Rotate the opponent pair, multiply it by \(g\), then scale
all three coordinates by \(s\) to preserve \(J^2+50M\). For a nonblack
pixel the positive solution of \(J^2 s^2+50gMs=J^2+50M\) is

$$
r=\sqrt{J^2+50M},\qquad t=25gM/r,\qquad
s=\frac{r}{\sqrt{J^2+t^2}+t}.
$$

This flat Helmholtz–Kohlrausch compensation acts only in Warp Density.
For positive J, raising Density lowers J as M increases. The sign of J
is preserved. On the J = 0 plane, M stays fixed. Black stays black.
The inverse recovers the source hue and applies the same rule with the
reciprocal gain at that hue.
See the [Warp certificate](../development/policies.md#warp-projection-certify-each-complete-grade).

## Toning

Black Level precedes Toning. The five anchors are −9.5, −5.25, −2 and 0 stops
relative to 203 nits, then 1,000 nits. Convert these to neutral lightness.
Interpolate the five Cartesian opponent offsets in \(|J|\) and add
the resulting pair directly to the pixel's \(a,b\) coordinates.

From black to Shadows the interpolation fraction \(u\) becomes
\(u^2(3-2u)\). The remaining segments are linear, including extrapolation
above Highlights. The inverse subtracts the same offset because Toning
leaves signed \(J\) unchanged.

![Toning destinations across lightness](../assets/figures/toning-targets.svg)

<p class="figure-caption">Five Toning targets shift neutral colors. The first segment fades smoothly to black and the final segment extends beyond Highlights.</p>

## Appearance

Global saturation preserves hue and \(J\). **Saturation Contrast** defaults
to 1 and holds native saturation \(p=0.54\) fixed. The pivot chroma
depends only on this constant and the pixel's absolute lightness.

$$
M_p=|J|\,p.
$$

For nonzero input chroma \(M\) and contrast multiplier \(g\), contrast
maps the radius to

$$
M_c=
\begin{cases}
\displaystyle\frac{M}{g(1-M/M_p)+M/M_p}, & M<M_p,\\[4pt]
g(M-M_p)+M_p, & M\ge M_p.
\end{cases}
$$

**Saturation** applies the global stop gain \(M_t=M_c\,2^t\).
Inverting the operation removes this gain before applying reciprocal
contrast at the same pivot.

![Appearance chroma mapping](../assets/figures/appearance-chroma.svg)

<p class="figure-caption">Shadow Saturation of 0.5 and Saturation Contrast of 0.7 at three input lightnesses.</p>

## Regional saturation

Before Black Level, map \(|J|\) to a smooth coordinate with White at
0.8 and the 1,000-nit reference at 1. Shadow Saturation applies fully
through 0.075 and fades to zero at 0.375, bending at 0.15. Highlight
Saturation rises from 0.375 to 1, bending at 0.5. Each ramp integrates
a smoothstep on either side of its bend, joining with continuous curvature.

Both controls range from −2 to +2 stops. For active value \(d\) and
weight \(w\) between zero and one, the new opponent coordinates are

$$
(a',b')=2^{d w} (a,b).
$$

At full weight +1 doubles chroma. The same gain applies at \(J=0\),
even though the saturation ratio is undefined there. Neutrals stay neutral.
The inverse reads the same lightness and negates the stops. Black Level,
Toning and global saturation follow. Only the Gizmo converts saturation
to a display position.

## Warp Exposure

Use the final hue to interpolate Exposure stops linearly between the six
primary angles. The weighting depends on saturation after Toning and global adjustments,
\(S=M/|J|\). For interpolated stops \(e\) and the **Exposure · Protect Gray** threshold \(h\),

$$
w=\frac{S^2}{S^2+h^2},\qquad g=2^{ew}.
$$

Scale all three open coordinates by \(g\). At \(S=h\), half the selected
stops apply. The default \(h\) is 0.25. With zero lightness a chromatic
color receives full exposure, while neutrals always receive unit gain.
The scale preserves hue and saturation so the inverse can divide by it.

![Warp Exposure effectiveness across saturation](../assets/figures/warp-exposure-effectiveness.svg)

<p class="figure-caption">Exposure effectiveness rises from zero at neutral to one at high saturation.</p>

After Warp Exposure, a forward grade may apply
[RGB Output compression](hk-guard.md) in the same appearance coordinates.
