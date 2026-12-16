# H–K repair and Output

After Appearance, the grading chart closes to physical cone responses.
Blender and the default reference model encode those responses as signed
achromatic energy \(E=J_A|J_A|\), H–K lightness \(H\), and an opponent pair
of radius \(C\). They use this final energy for H–K repair, then apply
Subtractive Density and optional Saturation Compression before decoding.
The complete reference `Model`
returns signed scene-linear values without a default AP1 cube projection.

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
apply to the repair itself. The remaining Output effects use this repaired
state.

## Subtractive Density

For repaired chroma \(C\) and nonzero \(J_A\), let \(s=C/|J_A|\), \(p\) be
Density Pivot and \(d\) the selected Density. Output darkens signed achromatic
lightness according to

$$
w=\frac{s^2}{s^2+p^2},\qquad J'_A=10^{-dw}J_A.
$$

The opponent pair is preserved. Exact neutrals receive unit gain, and zero
achromatic lightness stays zero. Density defaults to 0.05 with a pivot of
0.70. At the pivot, half the selected logarithmic density applies. Setting
Density to zero disables it.

![Density attenuation by saturation](../assets/figures/output-density.svg)

<p class="figure-caption">Density acts on the magnitude of signed achromatic lightness. Increasing saturation increases its influence.</p>

## Saturation Compression

This optional shoulder follows Density. Let \(j=|J'_A|\), \(k\) be the
Saturation Knee, and \(c\) the Saturation Ceiling. For \(C\le jk\) the
opponent pair passes through. Above the knee, with \(x=C-jk\) and
\(w=j(c-k)\), the output radius is

$$
C'=jk+\frac{wx}{w+x}.
$$

The shoulder preserves achromatic lightness and hue wherever the output
radius is positive. For \(j>0\), saturation approaches the ceiling from
below. At \(j=0\), the shoulder sends chromatic inputs to zero radius. The
control defaults off, with knee 0.70 and ceiling 0.90. The reference and
Blender Stack entries use an open-range decode. An
ordinary Blender Grade checks the decoded value in ACEScg (AP1). It projects
out-of-range colors into the cube from 0 to 1024 per channel before converting
to scene RGB.

![Saturation compression above the knee](../assets/figures/output-compression.svg)

<p class="figure-caption">Saturation Compression retains low saturation and rolls off the upper range toward the chosen ceiling.</p>

## Resolve XYZ Output

Resolve skips H–K repair. Choose one Output DCTL. Rational and Exponential
compress saturation and scale both signed lightness and chroma according to
the fraction of saturation removed and the selected Subtractive Density.
The three slope variants adjust lightness as chroma decreases. Slope Rational
and Slope Exponential roll off saturation. Slope Chroma Rational rolls off
chroma in absolute units. All five variants default to zero strength.

To compare the Rational shoulder with the formula above, set Density to zero,
disable Limit to Gamut and use the same knee \(k\). Strength \(a=1/(c-k)\)
gives the same width \(w=j/a\) when \(a\) lies in the slider range from 0
to 4. Zero strength disables compression. For signed colors, the comparison
uses the reference model with H–K repair disabled.

Limit to Gamut acts after compression and before XYZ D65 export. The limiter
uses the \([0,1024]^3\) cube in ACEScg (AP1), linear Rec.2020 or linear
Rec.709. At the default settings it clips to the AP1 boundary. Increasing
Gamut Softness starts the roll-off inside the cube.
