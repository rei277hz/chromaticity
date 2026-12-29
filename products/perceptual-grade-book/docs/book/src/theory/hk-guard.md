# RGB gamut compression at Output

Output acts once on a forward result. Open Forward and Open Inverse
preserve signed color. The gamut modes use the same controls in AP1,
Rec.2020 or Rec.709. Blender uses the scene working space.

## Measure gamut capacity

For hue \(h\) and absolute lightness \(j=|J_A|\), write \(B(h,j)\)
for the estimated chroma at which a channel reaches zero. A calibrated
table interpolates inverse radii on the three arcs between primary hues.
The color volume is a cone without a fixed peak. The 1,024 upper bound on
Blender's Stack lattice plays no part in the gamut definition.

**Relative Chroma** measures chroma \(C\) as a fraction of the incoming
capacity \(B=B(h,j)\). A ratio \(C/B=1\) places a positive-lightness color
at the estimated boundary. For negative \(J_A\), the model uses the same
capacity at \(|J_A|\) and preserves the sign of lightness.

## PG 0.1 Output shoulder

Compression Knee \(K\) selects a start \(s=K B\). Chroma at or below
the start passes through. Above it, the half-power shoulder uses excess
\(e=C-s\) and width \(w=B-s\). Compression Strength \(S\) blends the
full-strength target \(C_f\) with the input, both at the incoming lightness.

$$
C_f=s+\frac{\min(e,w)}{(1+\sqrt{\min(e,w)/\max(e,w)})^2},
\qquad U=(1-S)C+S C_f.
$$

At full Strength, an input at the boundary retains one quarter of the
span above Knee. For the default \(K=0.65\), this gives \(U/B=0.7375\).
The fraction approaches one as excess grows. Partial Strength can leave
it above one. If \(B=0\), use \(C'=(1-S)C\) and leave \(J_A\) unchanged.

![Red deficit before and after RGB Output](../assets/figures/output-rgb-compression.svg)

<p class="figure-caption">Input green and blue stay at one in AP1. Three knees at full Strength and zero Density are compared with clipping alone.</p>

## Adjust lightness at fixed relative chroma

For \(B>0\), Compression Density \(D\in[-0.6,1]\) scales signed lightness
according to the change in the compact coordinate \(C/(C+B)\).
The product form avoids subtracting two nearly equal fractions.

$$
\Delta=\frac{U}{U+B}-\frac{C}{C+B}
=-\frac{C-U}{C+B}\frac{B}{U+B},
\qquad J_A'=J_A\,2^{4D\Delta}.
$$

As \(\Delta\le 0\), positive Density darkens compressed colors with
positive lightness and negative Density brightens them. Use the capacity
at the new lightness to restore the same fraction at unchanged hue.

$$
C'=\frac{U}{B}\,B(h,|J_A'|).
$$

Moving Density leaves the knee and compressed fraction unchanged.
Lowering Density can increase absolute chroma as the color brightens.
Both lookups use the same table. At zero Density the DCTL reuses the first value.

## Why Density stops at −0.6

Hold the input, Knee and Density fixed and increase Strength. The fraction
\(x=U/B\) decreases or stays constant. With negative Density, a falling
fraction also brightens a positive-lightness color. Where brightening
raises capacity, the lower limit keeps that increase small enough that
absolute chroma cannot rise in the current table model.

To see the condition, let \(E\) be the slope of \(\ln B(h,j)\) against
\(\ln j\) at the adjusted lightness \(j=|J_A'|\), holding hue fixed.
Where the derivative exists and \(x>0\),

$$
\frac{d\ln C'}{d\ln x}=1+4D\ln(2)\frac{x}{(1+x)^2}\,E.
$$

The factor \(4x/(1+x)^2\) is at most one. A sufficient condition for
the derivative to remain nonnegative across both ends of the slider is

$$
-\frac{1}{\ln 2}\le E\le\frac{1}{0.6\ln 2}.
$$

The capacity audit bounds \(E\) across all 9,216 interpolation cells of
the three gamuts, from about −0.179 to 2.351. Both limits lie inside
the required interval of about −1.443 to 2.404. Continuity extends the
result across cell boundaries. This conclusion applies before clipping
in exact arithmetic. Floating-point rounding can affect very small steps.

## Apply Output once

The reference call <code>evaluate_stage("output", xyz, controls, gamut="ap1")</code>
accepts and returns XYZ D65. In Blender, a Grade applies Output after
the open transform. A Stack applies it after interpolation, so changing
a node's Output leaves its LUT unchanged.

Clip Negative can set negative RGB channels to zero after decoding,
even at zero Strength. Colors with negative \(J_A\) can become very dark
after clipping. Open inversion excludes both compression and clipping.
