# Stage 3B Warp

The current reference model uses Original Unified Chroma for integrated
Tone/J/C work in Stage 2. This chapter describes optional reference Stage 3B
ChartWarp and the product adapters. The older reference Tone/J/C coefficient
path remains available for compatibility with nondefault legacy settings; it
is not the current 2–3A control model. See
[Forward and inverse math](../development/forward-inverse-math.md) for its
inverse boundary.

ChartWarp operates on signed appearance triples
\((J_A,a,b)\), with \(C=\sqrt{a^2+b^2}\) and hue
\(h=\operatorname{atan2}(b,a)\). The reference exposes it as optional
`ColorSettings.stage3b`, and Resolve's Cone Warp DCTL follows this Stage 3B
model. Blender's Stage 3 Warp is a separate TonalWeb implementation with its
own prepared fields and H--K boundary; it does not use the reference
`ChartWarp` implementation.

## Control layout

Four tonal rows are derived from the Tone model's Shadows, Midtones, White and
Highlights anchors. Each row uses six ordered Rec.709 hue handles: red,
yellow, green, cyan, blue and magenta. Stage 3B settings are:

| Control | Shape | Effect |
| --- | --- | --- |
| `hue_rotation` | Four values, one per row | Rotates the complete target hue ring for that tonal row. |
| `hue_gap_ratios` | Four rows of five positive ratios | Redistributes the cyclic gaps between the six ordered hue handles. The closing gap uses ratio 1. |
| `chroma_stops` | Four rows of six values | Sets the radial chroma gain at each target hue handle. |
| `adaptance` | Four rows of a/b destinations | Moves the opponent pair toward a tonal neutral destination. |
| `scale_stops` | Four rows of six values | Sets the tonal and hue-dependent radial scale field. |
| `half_saturation` | One value | Controls how far Adaptance reaches into chromatic colors. |

Effect controls default to identity. `half_saturation` defaults to 0.25 and
has no effect until an Adaptance destination is authored. Tonal fields
interpolate with the quintic smootherstep

$$
S_5(t)=6t^5-15t^4+10t^3,\qquad 0\le t\le1.
$$

The four rows are selected by \(|J_A|\). Hue angles interpolate directly,
while the six reference radii interpolate in log space. Values remain constant
outside the endpoint rows.

## Hue and chroma web

At each row, the six positive hue gaps of the Rec.709 source ring are multiplied
by their authored ratios and normalized to one full turn. `hue_rotation` sets
the ring's overall rotation. The map between source and target handles is a
periodic quintic curve with positive slope. It preserves cyclic hue ordering.
Hue influence fades smoothly to identity as chroma approaches the neutral toe,
where hue has no defined direction.

Chroma uses a hue-dependent positive gain \(g\) and toe \(\tau\):

$$
A(C)=\left(1+(C/\tau)^4\right)^{-1/4},\qquad
F(C)=C\left[g+(1-g)A(C)\right].
$$

The gain is interpolated over the target hue ring from the per-handle stop
values. The toe keeps near-neutral behavior bounded, with
\(F(C)=C+O(C^5)\). Its derivative is positive for every supported positive
gain, so the radial map is strictly increasing. A separate toe is prepared
from the relevant source and target radii for hue, chroma and Scale.

## Adaptance and Scale

Adaptance moves \((a,b)\) along the direction of its interpolated tonal
destination. Its travel is limited by the color's distance from that neutral
and by `half_saturation * |J_A|`. The reference solves the positive quartic
travel equation with bounded bisection. The inverse uses the same scalar solve
with reversed travel. Adaptance leaves \(J_A\) unchanged.

Scale interpolates positive slopes from `scale_stops` over both tone and hue.
The field fades to identity near the neutral axis. Rather than multiply each
coordinate by a locally selected gain, ChartWarp integrates the positive
slopes along the appearance ray. This makes the radial result strictly
increasing and gives it a unique scalar inverse. The Scale field acts on
\((J_A,a,b)\) together, so it can change lightness as well as chroma.

The forward order is:

$$
\text{hue/chroma web}\;\to\;\text{Adaptance}\;\to\;\text{Scale}.
$$

Inverse Direction reverses the order: Scale, Adaptance, then the web. The
reference implements bounded 64-step scalar bisections for its radial, hue,
Adaptance and integrated Scale inverses. They are numerical inverses, not
closed-form analytic formulas.

## H–K and proof boundaries

The optional reference `ChartWarp` maps the signed appearance triple directly
and does not invoke the legacy internal H–K guard, even when `Model` is created
with `hk_guard=True`. H–K repair is a separate operation. Resolve performs it
in XYZ Output after Warp. Blender's Stage 3 Warp uses prepared TonalWeb and
Adaptance fields with its own H–K guard and export boundary. This differs from
reference `ChartWarp`. The RGB cube guard is also separate.

[`TonalWebHue.lean`](https://github.com/rei277hz/chromaticity/blob/main/libraries/perceptual-grade-reference/proofs/PerceptualGrade/TonalWebHue.lean)
proves positive slope for the quintic hue sectors. `Stage3B.lean` proves
positive weighted hue gaps, strict monotonicity of the radial map for positive
gain, and strict monotonicity of the scalar primitive used by Adaptance's
travel equation when its toe parameter is positive. It also proves ordered
Scale anchor radii and strict monotonicity of the integrated Scale function on
each anchor interval. Its generic composition theorem assumes inverse
functions for the web, Adaptance and Scale; it does not prove those component
inverses or prove the complete `ChartWarp` bijective. These proofs do not
formalize the executable float32 DCTL implementation or establish global
uniqueness of the full RGB or Stack inverse. Reference and DCTL tests check
correspondence and round trips for selected settings.

The older `ColorSettings.web` and Adaptance path remains in the reference
compatibility implementation. Its guard ordering and stored controls differ
from optional Stage 3B ChartWarp, so its equations are not used here as the
current Warp specification.
