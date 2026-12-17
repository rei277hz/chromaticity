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

Resolve skips H–K repair. Choose among four Rational chroma paths.
With \(L=|J_A|\), all preserve hue and the sign of lightness before gamut
limiting. Above \(C=kL\), let \(C_0\) be the chroma where the path meets
that knee. For Chroma Compression Strength \(q>0\), the result is

$$
C'=C_0+\frac{C-C_0}{1+q(C-C_0)/100}.
$$

The width is \(100/q\) in absolute chroma units across all lightnesses.
The default strength of zero leaves the color unchanged before limiting.
For an output above the knee, write \(e'=C'-C_0\). When
\(q e'/100<1\), the shoulder inverse is

$$
C=C_0+\frac{e'}{1-qe'/100}.
$$

[ACES 2 gamut compression](https://docs.acescentral.com/system-components/output-transforms/technical-details/gamut-compression/)
derives its knee and compression range from gamut boundaries. Here the
same \(100/q\) width applies in every output gamut. For example, at \(q=2\),
an excess of 50 chroma units maps to 25 at any lightness.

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
and default to 50. The focus paths interpolate neighboring handles using
the periodic blend \(t^2(3-2t)\) across each sector. Direct Focus blends the
lightness values directly, independently of Output Gamut.

**Direct Focus Density Rational** keeps the six Direct J handles. One
**Focus Density** control replaces Maximum Slope, Focus Distance and both
slope transitions. Its value \(\rho\) ranges from 0 to 1 and defaults to 0.4.
At zero, the shoulder still compresses chroma when \(q>0\), but lightness
stays fixed. Increasing density steers compressed colors more strongly
toward the selected focus. With Saturation Knee \(k\), the slope limit is

$$
S=\rho\frac{0.9}{\max(k,0.9)}.
$$

At the default knee of 0.4, \(S=\rho\). At the highest knee of 2,
\(S=0.45\rho\). This keeps \(Sk\le0.9\) across the full control range.
The path uses Focus Distance \(D=1\) and fixed shadow and highlight
transitions of 10 and 985. Its default steering matches Direct Focus.

All four paths use a lightness axis \(Y(L)\) that equals \(L\)
between the shadow and highlight transitions. Reciprocal tails flatten the
physical paths toward black and cube white. Each path keeps the neutral
intercept \(I=Y(L)-mC\) constant. The focus paths use the slope

$$
m=S\frac{I-Y(F)}{54D+|I-Y(F)|}.
$$

For Focus and Direct Focus, the controls set Maximum Slope \(S\) and Focus
Distance \(D\). As the intercept moves away from focus, the slope magnitude
approaches \(S\) smoothly. Removing chroma raises \(L\) below focus and
lowers it above focus.
The path stays continuous through unit white and becomes horizontal
at black and at or above cube white. In the cusp-relative Focus path, six
offsets of −100% give \(m=+S\), while +100% gives \(m=-S\). Output Gamut
selects that path's cusp even with limiting off. Both Direct Focus paths
reach \(m=+S\) with six zero handles. Peak Nits has no role in compression.

ACES 2 blends the hue's gamut cusp lightness toward middle gray to set the
focus. Its slope depends on the neutral intercept's distance from focus
and from black below focus or peak white above it. An additional gain
reduces steering in the highlights.

Direct Focus Density eases steering with the reciprocal tails alone.
The physical slope
\(dL/dC=m/Y'(L)\) is \(m(L/10)^2\) below 10 and
\(m((H-L)/(H-985))^2\) between 985 and cube white \(H\).
It approaches zero smoothly at each endpoint. Keeping \(m\) constant
along a path allows an analytic inverse.

In Slope, Focus and Direct Focus, the fixed slope or Maximum Slope ranges
from 0 to 1 in magnitude. Its magnitude multiplied by \(k\) must be at most
0.90. This ensures
\(Y'(L)-mk\ge 0.10\), so each interior path meets the knee exactly once.
Invalid settings give magenta even when compression is disabled.

Limit to Gamut acts after compression and before XYZ D65 export. It uses
a fitted atlas to cap chroma along each hue ray for the \([0,1024]^3\)
cube in ACEScg (AP1), linear Rec.2020 or linear Rec.709. It then checks the
candidate against the cube faces and reduces chroma if needed. Turning
limiting off preserves signed values and avoids irreversible clipping.
The [inverse contract](../development/forward-inverse-math.md) describes
the admissible interior with limiting enabled.
