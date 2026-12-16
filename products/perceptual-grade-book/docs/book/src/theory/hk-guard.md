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

Resolve skips H–K repair. Choose one of three Rational chroma paths.
With \(L=|J_A|\), all preserve hue and the sign of lightness before gamut
limiting. Above \(C=kL\), let \(C_0\) be the chroma where the path meets
that knee. For Chroma Compression Strength \(q>0\), the result is

$$
C'=C_0+\frac{C-C_0}{1+q(C-C_0)/100}.
$$

The width is \(100/q\) in absolute chroma units across all lightnesses.
The default strength of zero leaves the color unchanged before limiting.

**Slope Chroma Rational** lets the user set a slope from −1 to +1 in the \(C,L\) plane.
It transitions toward horizontal near black and the limiter's cube white.
With a slope of +0.2, a loss of ten chroma units reduces \(L\) by two
between the transitions.

**Focus Chroma Rational** uses the selected gamut's \([0,1]^3\) cusp
lightness \(F_c\) at the color's hue. Six cyclic adjustments interpolate
to \(u\) between −1 and 1. With cube white \(H\), the adjusted focus is

$$
F=H\frac{(1+u)F_c}{(1+u)F_c+(1-u)(H-F_c)}.
$$

**Direct Focus Chroma Rational** sets \(F\) with six absolute lightness
handles at 30°, 90°, 150°, 210°, 270° and 330°. They range from 0 to 100
and default to 50. Both focus variants use the periodic blend
\(t^2(3-2t)\) across each sector. Direct Focus interpolates the lightness
values directly, independently of Output Gamut.

All three variants use a lightness axis \(Y(L)\) that equals \(L\) between
the shadow and highlight transitions. The reciprocal tails of this axis
flatten the physical paths toward black and cube white. Each path keeps
the neutral intercept \(I=Y(L)-mC\) constant. Both focus variants use Maximum Slope
\(S\) and Focus Distance \(D\) to set

$$
m=S\frac{I-Y(F)}{54D+|I-Y(F)|}.
$$

Removing chroma raises \(L\) below focus and lowers it above focus.
The path stays continuous through unit white and becomes horizontal
at black and at or above cube white. Setting all six offsets to −100%
gives \(m=+S\), while +100% gives \(m=-S\). Output Gamut selects the
cusp even with limiting off. Direct Focus reaches the positive slope
endpoint with six zero handles. Its range ends at unit white. Peak Nits
has no role in compression.

Maximum Slope ranges from 0 to 1. The absolute fixed slope or Maximum
Slope multiplied by \(k\) must be at most 0.90. This ensures
\(Y'(L)-mk\ge 0.10\), so each interior path meets the knee exactly once.
Invalid settings give magenta even when compression is disabled.

Limit to Gamut acts after compression and before XYZ D65 export. The limiter
uses the \([0,1024]^3\) cube in ACEScg (AP1), linear Rec.2020 or linear
Rec.709. At the default settings it clips to the AP1 boundary. Turn off
limiting to preserve signed values and avoid irreversible clipping.
