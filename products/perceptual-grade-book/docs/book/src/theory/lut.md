# Direct and sampled evaluation

Perceptual Grade uses analytic appearance operations with product-specific
execution. Blender's Grade node binds prepared settings to a native graph. A
Grade Stack evaluates its ordered entries into one sampled transform. The
Resolve DCTL chain evaluates its stages serially and does not use the Blender
Stack table.

## Blender Stack grid

The Stack cube uses fixed linear ACEScg and ACES-white coordinates. Each RGB
axis contains 65 samples over \([0,1024]\), spaced by the plain log1p shaper
with \(\kappa=0.01\). The 33-sample preview uses every other coordinate of
the final grid. The range describes the Stack sampling domain, not a display
range or a clamp on stored output values.

For \(R=1024\), define

$$
A=\ln(1+R/\kappa),\qquad
S(x)=\frac{\ln(1+x/\kappa)}{A},\qquad
S^{-1}(u)=\kappa\left[\exp(Au)-1\right].
$$

The vertices are \(x_i=S^{-1}(i/64)\), for \(0\le i\le64\), with exact
zero and upper endpoints. A Stack cube stores the ordered entry transforms at its
vertices. Each entry evaluates its Linear and cone stages and passes the
open-range RGB result to the next entry. Final Stack Output acts once on the
interpolated result in the scene working space.

![Nonuniform input samples across the Stack domain](../assets/figures/lut-input-grid.svg)

<p class="figure-caption">The 65-point AP1 axis covers the full Stack domain. The second panel enlarges the spacing near black.</p>

## Tetrahedral interpolation

For each channel, clamp the input to the sampled range to locate its cell.
Use the original linear RGB value to compute its fraction.

$$
x_b=\operatorname{clamp}(x,0,R),\qquad
i=\min\!\left(\left\lfloor64S(x_b)\right\rfloor,63\right),\qquad
f=\frac{x-x_i}{x_{i+1}-x_i}.
$$

Order the three fractions as \(f_1\ge f_2\ge f_3\). The tetrahedron's
vertices follow that channel order from the lower corner to the upper corner.
The implementation evaluates the equivalent difference form

$$
v=v_0+f_1(v_1-v_0)+f_2(v_2-v_1)+f_3(v_3-v_2).
$$

This form reproduces affine functions in exact arithmetic. Both Blender
editors store the base value and the forward R, G and B edge differences in
four atlas planes. The lookup selects the edges in descending fraction
order. Shader stores raw float RGB. Compositor packs each signed RGB triple
with a shared binary exponent for half-float transport.

![Stack address and interpolation coordinates](../assets/figures/lut-interpolation.svg)

<p class="figure-caption">The logarithmic shaper selects a nonuniform cell. Tetrahedral interpolation uses the input's physical fraction within that cell.</p>

Below zero or above 1024, the edge-cell fraction extends outside the unit
interval. The lookup extrapolates and converts the result from ACEScg back
to scene RGB.

## Prepared Grade resources

The Blender Grade graph binds current prepared values through a fixed native
template. Complete parameter banks are staged and validated before the active
selector changes. A failed update restores the prior bank metadata or selects
the visible error path. The [runtime policies](../development/policies.md)
describe admission, receipts, freshness, and recovery.

Blender's CPU and GPU Stack bakers evaluate preview and final resolutions
separately. A matching preview is identified as incomplete until the final
cube is ready. An inverse entry may yield a finite approximation. Blender
reports the count of affected vertices and the largest error in multiples
of tolerance. A nonfinite solution fails the bake. The reference
`BakeStack` supports CPU only and requires a verified root for every inverse
entry. See the
[forward and inverse specification](../development/forward-inverse-math.md)
and [Grade Stack guide](../guide/inverse-stack.md) for their contracts.
