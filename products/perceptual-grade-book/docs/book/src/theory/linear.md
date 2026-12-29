# Linear correction

The analytic reference builds the Linear stage as an XYZ matrix. A change of basis gives the equivalent matrix in working RGB. Exposure contributes one control degree of freedom, source-white adaptation contributes two, and the six directional controls shape color relationships around a fixed destination white.

## Separate the nine degrees of freedom

Global Exposure supplies one degree of freedom: a common gain that changes luminance without changing chromaticity. Source White supplies two more, placing the neutral at the chosen destination white.

The remaining six controls shape color relationships around that fixed white. Both Balance controls change colored-pixel luminance. Both Spread and both Heading controls also preserve luminance when Balance is zero.

These are independent control roles, not a claim that their matrices are orthogonal under a Euclidean matrix inner product. Exposure controls the global scale; adaptation places the neutral; directional correction shapes the colors around that neutral. The combined working-RGB matrix is

$$
M_{\mathrm{RGB}}=2^e N^{-1}M_{\mathrm{dir}}M_{\mathrm{CAT}}N,
$$

where \(N\) converts grading RGB to XYZ. In the complete reference Model, the destination Grade white is fixed at D65. Product adapters handle working-space conversion around this model boundary.

Many RGB mixers offer a preserve-luminance option. Preserving the white is a separate constraint: changing colored relationships should not move a neutral off the white you just established. Here every directional adjustment fixes that white by construction. This is the practical advantage of the six-control layout over editing nine unconstrained mixer coefficients.

Luminance and white preservation should not be conflated. The two Balance controls deliberately change the luminance of colored pixels while retaining white. Holding both an arbitrary white vector and every pixel’s \(Y\) fixed leaves four matrix degrees of freedom, not six.

## Adapt white with CAT16

Let \(W_s\) and \(W_d\) be unit-Y source and destination XYZ whites, and \(A\) be the CAT16 matrix. Complete adaptation scales the three cone responses to map \(W_s\) to \(W_d\):

$$
M_{\mathrm{CAT}}=A^{-1}\operatorname{diag}
\left(\frac{AW_d}{AW_s}\right)A.
$$

The source-white controls supply its two chromaticity coordinates. The reference clamps them to \([0,.9]^2\), then projects to the nearest point in the CAT16-positive polygon, which keeps cone gains positive with a small safety margin. Nonfinite source coordinates are errors. The complete reference maps that source white to D65. Exposure then supplies the independent overall luminance scale.

The reference evaluates the equivalent form

$$
M_{\mathrm{CAT}}=I+A^{-1}\operatorname{diag}(r-1)A,\qquad r=\frac{AW_d}{AW_s}.
$$

This makes equal source and destination whites an exact identity without a tolerance check. The ratio form above is algebraically equivalent; the forms can differ only through floating-point rounding.

## Shape color while keeping white

The vectorscope places its fixed targets at the Cb/Cr coordinates of
encoded 75% Rec.709 color bars. The red and blue bars each have one
channel at 0.75 and the others at zero. Decoding either bar to linear
light changes only its amplitude. Normalizing to \(Y=1\) removes that
amplitude and gives the corresponding Rec.709 primary.

| Axis | Encoded reference RGB | Unit-Y reference xy |
|---|---|---|
| Cyan–Red | (0.75, 0, 0) | (0.640, 0.330) |
| Yellow–Blue | (0, 0, 0.75) | (0.150, 0.060) |

Let \(F\) map an XYZ vector to \((Y,C_b,C_r)\). Keep the XYZ luminance
\(Y\). Convert XYZ to linear Rec.709 \((R,G,B)\) and compute

$$
L=0.2126R+0.7152G+0.0722B,\qquad
C_b=\frac{B-L}{1.8556},\qquad C_r=\frac{R-L}{1.5748}.
$$

The rounded coefficients in \(L\) define only the chroma coordinates.
The D65 white \(W_d\) maps to \((1,0,0)\). For each reference \(V_i\),
write \(F V_i=(1,\mathbf c_i)\). Spread scales the radius about white.
Positive Heading rotates counterclockwise with \(C_b\) to the right
and \(C_r\) up. Balance scales the resulting XYZ vector in stops.

$$
\mathbf c'_i=
\left(1+\frac{\mathrm{Spread}_i}{100}\right)
R_{\mathrm{Heading}_i}\mathbf c_i,
\qquad V'_i=2^{-\mathrm{Balance}_i}F^{-1}(1,\mathbf c'_i).
$$

For each axis the implementation precomputes the quarter-turn vector
\(Q_i=F^{-1}(0,-C_{r,i},C_{b,i})\). At Heading \(\theta\), the rotated
XYZ displacement is \((V_i-W_d)\cos\theta+Q_i\sin\theta\). Both terms
have zero luminance. This lets the kernel construct its matrix directly
in XYZ, with no per-pixel conversion to Cb/Cr.

White and the two unit-Y reference vectors form the basis for the
directional correction.

$$
B=[W_d\ V_r\ V_b],\qquad
M_{\mathrm{dir}}=[W_d\ V'_r\ V'_b]B^{-1},\qquad
M_{\mathrm{dir}}W_d=W_d.
$$

With both Balance controls zero, all three output basis columns retain their input \(Y\), so every linear combination also retains \(Y\). The four Spread/Heading parameters then change chromatic relationships while preserving both luminance and white. Balance adds the other two degrees of freedom without releasing the white constraint.

![White-fixed directional basis and CAT16 gains](../assets/figures/linear-basis.svg)

<p class="figure-caption">The left plot runs from the opposite direction through D65 at zero to the unit-Y primary at +1. Both axes have the same Balance response. The right plot shows CAT16 adaptation to the working white.</p>

At \(\mathrm{Spread}=-100\), one chroma vector collapses to zero.
Heading can also make the two chroma vectors collinear. Either case
makes the directional matrix singular. Cone input encoding follows this
correction before the appearance-space stages begin.

## Implementation domain

The complete reference Model fixes the Grade white to D65. Its `LinearSettings` can also carry an authoritative finite \(3\times3\) XYZ matrix; when supplied, this matrix replaces the control construction and may be singular. This override is part of the reference API, not one of the nine controls. Product interfaces define their own supported control ranges.
