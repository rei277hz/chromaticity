# J–C gamut compression at Output

After Appearance, the grading chart closes to physical cone responses.
Resolve, the reference model, the LUT fitter and Blender share one Output
mapping. Turning Limit to Gamut off bypasses both compression and clipping
and preserves the signed open-range decode.

## Boundary capacity

With limiting on, Output changes chroma \(C\) along a ray of constant
achromatic lightness \(J_A\) and hue. The atlas supplies boundary chroma
\(C_b\) for this ray in the target RGB cube \([0,1024]^3\). At or below
black, Output returns black. At or above cube white, it returns cube white.
A neutral between those endpoints retains its lightness.

The curve's controls follow the selected gamut. Decode the boundary color to
RGB, let \(A=\max(R,G,B)\), and define the deficits
\(d=(A-R,A-G,A-B)\). The weights for Cyan, Magenta and Yellow are

$$
w_C=\frac{d_R^4}{D},\qquad
w_M=\frac{d_G^4}{D},\qquad
w_Y=\frac{d_B^4}{D},\qquad
D=d_R^4+d_G^4+d_B^4.
$$

If \(D=0\), use equal thirds. Two equal largest deficits have equal weights.
Each weight is nonnegative and the weights sum to one. The
weighted Threshold \(T\) and Limit \(L\) therefore stay within the ranges
of the respective slider values. For example, at a magenta secondary the
green deficit dominates and selects the Magenta pair.

## Parametric shoulder

Write \(x=C/C_b\) for input chroma relative to local capacity, \(y\) for
the output ratio and \(p\) for Roll-off. At the default \(L=1\), or at
\(T=1\), Output clips at the boundary, \(y=\min(x,1)\). Otherwise, \(y=x\)
up to \(T\), and \(y=1\) at or above \(L\). Between those points,

$$
k=1-\left(\frac{1-T}{L-T}\right)^p,\qquad
y=T+\frac{x-T}{\left(1+k\left(\frac{x-T}{1-T}\right)^p\right)^{1/p}}.
$$

The result has chroma \(yC_b\). A final check corrects a radius that would
cross an RGB cube face because of atlas interpolation. The
[inverse](../development/forward-inverse-math.md#output-inverse) recovers
unclipped colors on both the identity segment and the shoulder.

The shoulder uses the ACES 1.3 parametric equation. ACES applies it to each
AP1 channel's distance below the largest channel, normalized by the magnitude
of that largest channel. Here a single ratio \(C/C_b\) sets the distance for
the whole color. A color can exceed an ACES channel threshold while its J–C
ratio is still below that same number. Even above the threshold, the two
measures can put that color at different points on the shoulder. The same
slider values can therefore produce less compression here, depending on
the color and the target gamut.

## Resolve XYZ Output

XYZ Output returns scene-linear XYZ D65. Resolve and the reference default
to ACEScg (AP1) and also support linear Rec.2020 and linear Rec.709. Blender
uses the scene working space for the boundary. Stack entries exchange
open-range RGB and Blender applies Output once to the final result.

![J–C Output compression at fixed lightness and hue](../assets/figures/output-jc-compression.svg)

<p class="figure-caption">Input and output chroma are shown as multiples of local boundary capacity. At Limit 1.25 and Roll-off 1.2, lowering Threshold starts the shoulder sooner. All three curves reach the boundary at 1.25. Limit 1.0 gives hard clipping.</p>
