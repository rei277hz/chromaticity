# RGB gamut compression at Output

Output acts once on a forward result. Open Forward and Open Inverse
preserve signed color. The gamut modes use the same controls in AP1,
Rec.2020 or Rec.709. Blender uses the scene working space.

## Measure gamut capacity

For hue \(h\) and absolute lightness \(j=|J|\), write \(B(h,j)\)
for the estimated chroma at which a channel reaches zero. A calibrated
table interpolates inverse radii on the three arcs between primary hues.
The 33 rows use the coordinate \(r/(r+0.5)\), where
\(r=A_w(j/100)^{1/\gamma}\) is the absolute achromatic response.
Each row holds three moving primary hues and 96 samples of the reciprocal
of \(M/r\). Calibration finds the first zero offline. Evaluation uses
direct table interpolation. The color volume is a cone without a fixed peak. The 1,024 upper bound on
Blender's Stack lattice plays no part in the gamut definition.

**Relative Chroma** measures chroma \(M\) as a fraction of the incoming
capacity \(B=B(h,j)\). A ratio \(M/B=1\) places a positive-lightness color
at the estimated boundary. For negative \(J\), the model uses the same
capacity at \(|J|\) and preserves the sign of lightness.

## PG 0.1.3 Output shoulder

Compression Knee \(K\) selects a start \(s=K B\). Chroma at or below
the start passes through. Above it, the half-power shoulder uses excess
\(e=M-s\) and width \(w=B-s\). Compression Strength \(S\) blends the
full-strength target \(M_f\) with the input, both at the incoming lightness.

$$
M_f=s+\frac{\min(e,w)}{(1+\sqrt{\min(e,w)/\max(e,w)})^2},
\qquad U=(1-S)M+S M_f.
$$

At full Strength, an input at the boundary retains one quarter of the
span above Knee. For the default \(K=0.65\), this gives \(U/B=0.7375\).
The fraction approaches one as excess grows. Partial Strength can leave
it above one. If \(B=0\), use \(M'=(1-S)M\) and leave \(J\) unchanged.

![Red deficit before and after RGB Output](../assets/figures/output-rgb-compression.svg)

<p class="figure-caption">Input green and blue stay at one in AP1. Three knees at full Strength and zero Density are compared with clipping alone.</p>

## Adjust lightness at fixed relative chroma

For \(B>0\), Compression Density \(D\in[-0.6,1]\) scales signed lightness
according to the change in the compact coordinate \(M/(M+B)\).
The product form avoids subtracting two nearly equal fractions.

$$
\Delta=\frac{U}{U+B}-\frac{M}{M+B}
=-\frac{M-U}{M+B}\frac{B}{U+B},
\qquad J'=J\,2^{4D\Delta}.
$$

As \(\Delta\le 0\), positive Density darkens compressed colors with
positive lightness and negative Density brightens them. Use the capacity
at the new lightness to restore the same fraction at unchanged hue.

$$
M'=\frac{U}{B}\,B(h,|J'|).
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
\(\ln j\) at the adjusted lightness \(j=|J'|\), holding hue fixed.
Where the derivative exists and \(x>0\),

$$
\frac{d\ln M'}{d\ln x}=1+4D\ln(2)\frac{x}{(1+x)^2}\,E.
$$

The factor \(4x/(1+x)^2\) is at most one. A sufficient condition for
the derivative to remain nonnegative across both ends of the slider is

$$
-\frac{1}{\ln 2}\le E\le\frac{1}{0.6\ln 2}.
$$

The capacity audit bounds \(E\) across the 9,216 interpolation cells of
the three gamuts. With the current tables the resulting lower bound on
\(d\ln M'/d\ln x\) is about 0.211. Continuity extends the result across
cell boundaries. The audit also probes 96,256 positions per gamut,
including both sides of the primary ridges. Sampled boundary coverage is
empirical. Floating-point rounding can affect very small steps.

## Apply Output once

The reference call <code>evaluate_stage("output", xyz, controls, gamut="ap1")</code>
accepts and returns XYZ D65. In Blender, a Grade applies Output after
the open transform. A Stack applies it after interpolation, so changing
a node's Output leaves its LUT unchanged.

Clip Negative can set negative RGB channels to zero after decoding,
even at zero Strength. Colors with negative \(J\) can become very dark
after clipping. Open inversion excludes both compression and clipping.
