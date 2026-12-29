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

For chroma \(C\), set \(p=C/(C+B(h,j))\). With Compression Density \(D\)
the shared path crosses its boundary at

$$
j_b=j 2^{4D(0.5-p)},\qquad C_b=B(h,j_b).
$$

## PG 0.1 Output shoulder

Compression Knee \(K\) selects a start \(s=K C_b\). Chroma at or below
the start passes through. For excess \(e=C-s\) and width \(w=C_b-s\),
the full-strength result is

$$
C_f=s+\frac{\min(e,w)}{(1+\sqrt{\min(e,w)/\max(e,w)})^2}.
$$

Compression Strength blends linearly from \(C\) to \(C_f\). At full
strength the shoulder approaches the boundary as excess grows. Where
capacity is zero, full strength removes chroma. With nonzero Density the
implementation interpolates a 64-cell table along the occupied half of
the path to recover position \(t\). Lightness keeps its sign and is
scaled by \(2^{4D(t-p)}\). Positive Density darkens compressed positive
lightness. Clip Negative can clamp remaining negative RGB channels after
decoding. Neither compression nor clipping participates in open inversion.

![Red deficit before and after RGB Output](../assets/figures/output-rgb-compression.svg)

<p class="figure-caption">Green and blue stay at one. Three knees at full strength are compared with clipping alone.</p>

## Apply Output once

The reference call <code>evaluate_stage("output", xyz, controls, gamut="ap1")</code>
accepts and returns XYZ D65. In Blender, a Grade applies Output after
the open transform. A Stack applies it after interpolation, so changing
a node's Output leaves its LUT unchanged.
