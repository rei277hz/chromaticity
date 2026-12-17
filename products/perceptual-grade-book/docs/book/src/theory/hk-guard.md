# H–K repair and Output

After Appearance, the grading chart closes to physical cone responses.
Resolve, the reference model and the full LUT fit use
[horizontal gamut limiting](#resolve-xyz-output) by default.

Blender encodes those responses as signed
achromatic energy \(E=J_A|J_A|\), H–K lightness \(H\), and an opponent pair
of radius \(C\). It uses this final energy for H–K repair before decoding.

## Repair in physical coordinates

For a nonnegative requested \(H\), let \(X=H^2\), \(D=X-66C\), and
\(E_0=\max(E,0)\). The knee is \(\delta=E_0X/(E_0+X)\), with value zero
when both arguments are zero. The implementation avoids subtracting two nearly
equal squared values by using the carried energy. With \(B=\sqrt{66C}\) and
\(u=E/(\sqrt{|E|+66C}+B)\), the deficit is \(E\) on the nonnegative-energy
branch and \(E+2u^2\) on the negative branch. At black use \(u=0\).

Negative requested \(H\) bypasses repair. When \(D\ge\delta\), the
appearance and its energy pass through. When \(D<\delta\) and \(\delta>0\),
the general guard computes

$$
t=(\delta-D)/\delta,\qquad E_g=\delta(1+4t+10t^2)^{-1/4}.
$$

The zero-knee limit is \(E_g=\max(D,0)\). In the current chain, the final
energy itself supplies the knee reference. Positive energy already meets the
knee. An active repair therefore occurs on the negative-energy branch with
nonnegative \(H\), negative deficit and a zero knee. This yields \(E_g=0\).

The guard allocates part of the missing energy to a lightness lift. Write
\(Z=\max(E_g-D,0)\), \(L=0.44X\) and
\(G=LZ/\sqrt{4L^2+Z^2}\), with \(G=0\) at a zero denominator. Then

$$
H_g=\sqrt{X+G},\qquad C_g=(X+G-E_g)/66.
$$

Opponent coordinates scale by \(C_g/C\) when chroma is nonzero. On an
active repair, \(H\le H_g\le1.2H\) and \(0\le C_g\le C\). The bounds
apply to the repair itself.

Blender Stack entries use an open-range decode. An
ordinary Blender Grade checks the decoded value in ACEScg (AP1). It projects
out-of-range colors into the cube from 0 to 1024 per channel before converting
to scene RGB.

## Resolve XYZ Output

Resolve shapes exposure by hue in [Warp](color.md#six-anchor-warp).
XYZ Output converts physical cone responses to XYZ D65 and can limit
colors to a selected RGB cube.

Limit to Gamut acts at constant \(J_A\) and hue. A fitted capacity atlas caps
chroma along each hue ray for the \([0,1024]^3\) cube in ACEScg (AP1), linear
Rec.2020 or linear Rec.709. The candidate is checked against the cube faces
and chroma is reduced if needed. Lightness at or below black maps to black,
and lightness at or above cube white maps to cube white. The limiter defaults
to enabled with AP1 selected.
Turning it off preserves signed values. The [inverse contract](../development/forward-inverse-math.md)
describes the strict interior required for an unchanged limited inverse.

![Chroma limits for AP1, Rec.2020 and Rec.709](../assets/figures/output-gamut-limit.svg)

<p class="figure-caption">At achromatic lightness 80 and hue 0°, the three curves follow the input until they reach the selected gamut boundary. Lightness and hue stay fixed.</p>
