# Saturation-preserving tone curve

The analytic model remaps the nonnegative magnitude \(M=\sqrt{J_A^2+66C}\), then scales \(J_A\) and the opponent pair together. This preserves hue and signed modCAM16 saturation. Three editable neutral-nits landmarks, a fixed 203-nit White knot, and a fixed black origin define the mapping. Fixed tone targets come from the reference and peak calibration.

Resolve uses an exact rational quadratic spline for A02. Its destination
knots in neutral nits are 0, 203/1024, 50.75, 203 and 1,000. Each editable
source equals its destination multiplied by \(2^{\mathrm{EV}}\). The
terminal segment continues linearly. After mapping brightness, Color
Follows Contrast scales chroma by \(2^{f(e^2-1)/(e^2+1)}\), where \(f\)
is the slider and \(e\) is the local logarithmic slope, and restores
the mapped brightness. Black Level follows the spline. The rest of this
chapter describes the Blender and analytic reference curve.

## Build a monotone curve

Convert the fixed black origin and four neutral-nits inputs to \(J_A/100\),
which equals \(M/100\) on positive neutrals. Neighboring knots have a minimum spacing of 0.001. The Midtones and
Highlights limits preserve this gap on either side of White. Apply Black
Compression and divide each result by compressed Highlights to get the knots
\(u_i\). With corresponding targets \(y_i\), the minimum interval slope
\(m\) and residual rises \(r_i\) are

$$
m=\min_i\frac{y_{i+1}-y_i}{u_{i+1}-u_i},\qquad
r_i=y_{i+1}-y_i-m(u_{i+1}-u_i),\qquad w=0.05\,2^{-\mathrm{Fit}}.
$$

Each interval contributes a smooth integrated sigmoid window:

$$
K_i(t)=\int_0^t\left[
\operatorname{sigmoid}\left(\frac{v-u_i}{w}\right)
-\operatorname{sigmoid}\left(\frac{v-u_{i+1}}{w}\right)\right]dv,
\qquad F(t)=mt+\sum_i r_i\frac{K_i(t)}{K_i(1)}.
$$

Since every window derivative and \(r_i\) is nonnegative, the curve remains monotone. It reaches the Highlights target at \(t=1\) and has a linear asymptote beyond the landmarks. Intermediate targets are soft. Fit changes how concentrated the interval transitions are.

![Tone curves at several Fit settings](../assets/figures/tone-curves.svg)

<p class="figure-caption">The four curves use inputs of approximately 3.15, 55, 203 and 1400 nits. Crosses mark their targets. Higher Fit concentrates the transitions around each landmark. The dotted guides mark reference-white lightness on each axis.</p>

Black Compression is an optional rational mapping applied before the curve.
For normalized input \(z\ge0\) and compression parameter \(b\), it is

$$
B_b(z)=z\frac{z+b}{z+2b}.
$$

At \(b=0\) it is identity. Convert the Black Compression control from neutral
nits to \(J_A/100\) to obtain \(b\). The control ranges from 0 to 10 nits
and defaults to zero. The
mapping keeps black at zero and is strictly increasing above it. Default
landmarks with zero compression take an identity branch. Fit alone at reset
leaves that identity intact.

## Preserve saturation through the H–K relation

For this fixed dark surround, signed modCAM16 saturation is \(s=75C/J_A\), defined when \(J_A\ne0\). The positive-branch H–K relation is:

$$
s=75\frac{C}{J_A},\qquad H^2=J_A^2+66C.
$$

On the positive branch, to reach a desired \(H_2\) while preserving \(k=C_1/J_{A,1}\), solve the positive quadratic root:

$$
J_{A,2}=\sqrt{H_2^2+(33k)^2}-33k,
\qquad C_2=kJ_{A,2},\qquad h_2=h_1.
$$

The implementation evaluates a rationalized, scaled version to avoid cancellation and division by tiny \(J_A\). Its equivalent form scales the pair by a single gain rather than recomputing \(J_A\):

$$
g=\frac{2H_2^2}{\operatorname{hypot}(66C_1,\ 2J_{A,1}H_2)+66C_1},
\qquad J_{A,2}=gJ_{A,1},\qquad C_2=gC_1.
$$

Both expressions select the same root on this branch; the second keeps \(C/J_A\) exact by construction. A neutral naturally keeps \(C=0\). Black uses the zero output limit.

The signed reference applies the same saturation-preserving scale to either sign. Let \(M_1=\sqrt{J_{A,1}^2+66C_1}\) and let the curve map it to \(M_2\). Then

$$
g=\frac{2M_2^2}{\operatorname{hypot}(66C_1,\ 2J_{A,1}M_2)+66C_1},\qquad
J_{A,2}=gJ_{A,1},\qquad (a_2,b_2)=g(a_1,b_1),\qquad C_2=gC_1.
$$

The gain is positive for a nonblack output, preserving the sign of \(J_A\), hue and \(C/|J_A|\) when defined. Black maps to the zero output, including the zero-denominator limit. The output coordinate is recomputed with the signed H–K map: \(H_2=M_2\) for \(J_{A,2}\ge0\), and \(H_2=2\sqrt{66C_2}-M_2\) for \(J_{A,2}<0\). Tone uses magnitude \(M_2\). Adaptance and Appearance use post-Tone \(|J_A|\) for tonal selection.

![Tone remaps chroma while preserving saturation across a chroma sweep](../assets/figures/tone-saturation.svg)

<p class="figure-caption">At fixed \(J_A=50\), input chroma sweeps from 0 to 160. Tone remaps chroma while preserving \(C/|J_A|\) along the ray.</p>

The complete analytic `Model` fixes Grade white at D65 and Reference Nits at
203. The shared Tone stage offers peak choices of 500, 1000, 2000 and 4000
nits. Shadows, Midtones and Highlights default to approximately 3.148, 36.54 and
1000 nits. Input White is fixed at 203 nits. Fit is an integer from −2 to +2.

## Targets

Black is fixed at zero. Midtones targets 18% of 203 nits, White targets
normalized lightness 1, and Highlights targets the selected peak. Shadows
targets the reference neutral lightness at

$$
0.015507796089266005\cdot203\approx3.148\ \mathrm{nits}.
$$

The landmarks shape a smooth curve with overlapping influence. The chosen
peak sets the Highlights target.
