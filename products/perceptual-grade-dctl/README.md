# Perceptual Grade for DaVinci Resolve

Seven stages grade scene-linear **XYZ D65**, with reference white at Y = 1
(203 nits). They convert to signed modCAM16 cone responses, apply Warp, Tone,
Adaptation, and Appearance in separate nodes, then decode to linear XYZ D65.

| DCTL | Adjustments |
| --- | --- |
| `Perceptual-Grade-1-Linear.dctl` | Exposure, CAT16 source white, and balance, spread and heading on the cyan–red and yellow–blue axes |
| `Perceptual-Grade-1B-XYZ-Input.dctl` | Converts linear XYZ D65 to signed cone responses |
| `Perceptual-Grade-2-Cone-Warp.dctl` | Six hue anchors with Exposure, radial and perpendicular Spread and Hue Offset, and one Half-Influence Saturation control for Exposure |
| `Perceptual-Grade-3-Cone-Tone.dctl` | Tone curve, Black Compression (0 to 10 nits), Peak Nits, direction, and optional curve overlay |
| `Perceptual-Grade-4-Cone-Adaptation.dctl` | Four tonal a/b targets, Half-Influence Saturation, Peak Nits, and direction |
| `Perceptual-Grade-5-Cone-Appearance.dctl` | Saturation Contrast and tonal chroma |
| `Perceptual-Grade-6-XYZ-Output-Rational.dctl` | Rational saturation compression, coupled Subtractive Density, and soft gamut mapping, with linear XYZ D65 output |
| `Perceptual-Grade-6-XYZ-Output-Exponential.dctl` | The same output controls with an Exponential saturation shoulder |
| `Perceptual-Grade-6-XYZ-Output-Slope-Rational.dctl` | Rational saturation compression with a signed lightness slope and optional final gamut mapping |
| `Perceptual-Grade-6-XYZ-Output-Slope-Exponential.dctl` | The same slope controls with an Exponential shoulder |
| `Perceptual-Grade-6-XYZ-Output-Slope-Chroma-Rational.dctl` | Rational roll-off in chroma units, with a saturation knee, signed slope, and optional gamut mapping |

## Install and use

1. Build both locales. Buck prints the directory containing 22 DCTL files,
   eleven English files and eleven Simplified Chinese files.

   ```sh
   buck2 build --remote-only //products/perceptual-grade-dctl:dctl --show-output
   ```

2. In Resolve's **Project Settings → Color Management → Lookup Tables**, open
   the LUT folder and install the eleven English files or the eleven Simplified
   Chinese files with the `-zh-HANS` suffix. Choose **Update Lists**. On the
   Color page, add the DCTL effects on serial nodes in the order shown above.
   Use one Appearance node and choose one of the five Output variants in a node chain.
3. If your node graph works in RGB or log, place a Color Space Transform before
   Linear to convert the working gamut and gamma to **CIE XYZ** with **Linear**
   gamma and D65 white. After XYZ Output, use the reverse transform to return to
   the working gamut and gamma. Set tone mapping and gamut mapping to **None**
   on both transforms. Keep display rendering and RGB operations outside the
   cone-response nodes.
4. Match **Peak Nits** across Tone and Adaptation. The default is 1000 nits.
   Warp, Tone, Adaptation, and Appearance pass valid input through at reset.
   At reset, XYZ Output limits to ACEScg AP1 with compression strength and
   **Gamut Softness** both at zero.

## Color and export

Use the **Direction** menu on each stage to audition its inverse. To undo the
complete grade, place inverse copies in reverse order: XYZ Output, Appearance,
Adaptation, Tone, then Warp. In inverse mode, XYZ Output takes linear XYZ and
restores cone responses for the preceding node.
Use matching settings and Peak Nits. With gamut limiting enabled, inverse
Output requires a color inside the cube. With limiting off, only Slope
Chroma Rational supports inversion at zero lightness.

Warp has six fixed input hues at 60° intervals in the modCAM16 opponent plane:
30°, 90°, 150°, 210°, 270°, and 330°. **Radial Spread** (−100% to +150%) and **Radial Hue Offset**
(−180° to +180°) change the length and direction of the anchor's own color
axis. **Perpendicular Spread** (−95% to +150%) and **Perpendicular Hue Offset**
(−90° to +90°) adjust the axis 90° counterclockwise from it. Adjust the radial
controls to move a color on the anchor. Adjust the perpendicular controls to shape nearby hues while keeping
the anchor color in place. Between anchors, Warp blends the two axis
transforms linearly by incoming hue. At 0°, the 330° and 30° anchors contribute
equally.

**Exposure** (−0.5 to +0.5 stop) scales signed lightness and both opponent
coordinates together. Warp interpolates the stops between adjacent input hues
and applies zero stops to exact neutrals. **Half-Influence Saturation** sets the
input saturation `C / |J_A|` at which half the interpolated stops apply. It
ranges from 0.05 to 1.00 and defaults to 0.25. With that default, an input
with `C = 10` and `J_A = 40` receives +0.25 stop from a +0.5-stop edit.
The fraction of the interpolated stops is `C² / (C² + (h |J_A|)²)`. Warp measures saturation before Spread and Hue Offset, and its slider
operates independently of Adaptation.

Cone Tone requires strictly increasing input levels. The ranges in nits are
0.01–50 for Shadows, 0.1–202.4 for Midtones, and 203.6–10000 for Highlights.
The White landmark is fixed at 203 nits. Remap Fit ranges from −2 to +2.

Adaptation uses its own **Half-Influence Saturation** setting. At signed
achromatic lightness `J_A`, let `R = h |J_A|` and let `T` be the interpolated
a/b tint target. An opponent vector `p` receives the displacement `W T` with
`W = (R² + 1.25 |T|²) / (R² + |T|² + |p + T/2|²)`. Neutral moves exactly
to the target and `−T` moves exactly to neutral. As the tint approaches zero,
its weight approaches `R² / (R² + C²)`, the complement of Warp Exposure’s
weight at the same slider value. Both reach half influence at `C / |J_A| = h`
in that limit. Larger tints broaden the Adaptation falloff and move its
center to `−T/2`. Forward grading evaluates the fraction directly.
Inverse grading recovers its source displacement with a bounded scalar solve.

In Appearance, **Tone Crossover** sets the lightness where Shadow Chroma and
Highlight Chroma both reach zero. **Tone Crossover Width** scales the fade
distance on both sides from 0.25× to 2×. At the default 1× and a crossover of
0.45, the tonal weights reach full strength at normalized lightness 0 and
0.90. At 0.5× they reach full strength closer to the crossover, at 0.225
and 0.675. Shadow and Highlight Chroma blend their stop amounts toward zero
near neutral before converting stops to a multiplier.

XYZ Output returns linear XYZ D65 in every mode. **Output Gamut** selects a
linear RGB cube with channel bounds from 0 to
1024. The default is native ACEScg AP1, using Bradford adaptation from D65
to ACES white for the boundary test. Rec.2020 and Rec.709 use D65 directly.
Invalid cone data propagates through
the cone nodes to the magenta diagnostic at XYZ Output. Both Warp directions
trigger this diagnostic across the image if any sector collapses, folds, or
cannot be certified invertible.

**Saturation Compression Strength** ranges from 0 to 4, defaults to zero, and
increases compression as it rises. **Saturation Knee** defaults to 0.4.
For saturation `s = C / |J_A|` above knee `k`, let `e = s − k` and let `q` be
the strength. The Rational DCTL uses `k + e / (1 + q e)`. The Exponential DCTL
uses `k + (1 − exp(−q e)) / q`, with its continuous zero-strength limit equal to
the input saturation. Both curves approach the same asymptotic saturation
`k + 1/q`. At knee 0.4 and strength 2, this is 0.9.

**Limit to Gamut** is on by default and clips chroma along the current
appearance-space hue ray to the
selected RGB boundary. **Gamut Softness** ranges from 0 to 0.5 and defaults to
zero. Zero is direct boundary clipping. Higher values reserve that fraction of
legal lightness and chroma capacity for a smooth Rational or Exponential
roll-off. When Limit to Gamut is off, gamut and softness controls have no
effect.

**Subtractive Density** is an Output control from −0.3 to +0.3, defaulting to
zero. It is tied only to saturation removed by the compression shoulder. Let
`s_in` be the input saturation and `s_shoulder` the saturation after that
shoulder. The removed fraction is `w = clamp(1 − s_shoulder / s_in, 0, 1)`.
Output scales signed `J_A` and both opponent coordinates by
`10^(−D × w)`. Positive values lower lightness while compression removes
saturation. Negative values raise it. With compression strength zero, density
has no effect.

### Slope Rational and Slope Exponential

These variants preserve hue and use the same Saturation Knee and Strength
curves. Chroma `C = hypot(a, b)` is always nonnegative. Both signs of `J_A`
follow the same path in `L = |J_A|` versus `C`. The original sign is restored
before gamut limiting.

| Control | Range | Default | Effect |
| --- | --- | --- | --- |
| Compression Slope | −0.40 to +0.40 | 0 | Sets `ΔL / ΔC` in the straight region. At +0.20, losing 10 units of chroma lowers `L` by 2. At −0.20 it raises `L` by 2. |
| Slope Softening Knee | 0 to 2 | 1 | Sets the saturation `C / L` above which the path gradually flattens. Saturation Knee independently sets the start of compression. |
| Shadow Slope Transition | 1 to 1093 | 10 | Below this absolute `L`, the path flattens toward black. |
| Highlight Slope Transition | 2 to 1094 | 985 | Above this absolute `L`, the path flattens toward cube white at about 1095. |

Set the shadow transition below the highlight transition. Invalid settings
produce the magenta diagnostic. At or above cube white, compression keeps
`L` fixed. Zero slope gives the same forward result as zero Subtractive
Density. Zero strength, neutrals, and colors at or below Saturation Knee
bypass the slope. At `J_A = 0`, positive strength collapses chroma to zero.

For a straight segment, let `m` be the slope, `s` the input saturation and
`t` the compressed saturation. The output is
`L′ = L (1 − m s) / (1 − m t)` and `C′ = t L′`. To soften the direction,
the ratio uses `v(s)` and `v(t)` in place of the two saturations. With
`K` equal to Slope Softening Knee, `v(s) = s` up to `K`. Above it,
`v(s) = K + (s − K) / (1 + (s − K) / (2.25 − K))`. This keeps
`1 − m v(s)` at least 0.1 throughout the slider range. The final chroma
still uses the original shoulder result `t`.

The lightness transitions use a continuous coordinate `U(L)`. With shadow
and highlight transitions `A` and `B` and cube white `H`, its three pieces are

```text
0 < L < A     ln(A) + 1 − A / L
A ≤ L ≤ B     ln(L)
B < L < H     ln(B) + ((H − B) / B) (L − B) / (H − L)
```

The path keeps `U(L) + ln(1 − m v(s))` constant. Each piece has a direct
inverse. Reversing the saturation shoulder and exchanging the two
saturations retraces the path without a numerical search.

**Limit to Gamut** runs last, including at zero strength. It maps nonpositive
lightness to black. When disabled, signed and over-white colors remain in
the open range. Inverse Slope Output first undoes gamut compression of
chroma at the returned lightness, then recovers lightness and reverses the
slope. Hard clipping and rounding to a shoulder asymptote can destroy
information and prevent an exact round trip.

### Slope Chroma Rational

Use this variant to keep more chroma in shadows and roll off highlights
more strongly at equal saturation. For a direct comparison, turn **Limit
to Gamut** off, leave **Compression Slope** at zero, set **Saturation Knee**
to 0.4 and set each variant's strength to 2.

| Input `J_A` | Input `C` | Slope Rational output `C` | Slope Chroma Rational output `C` |
| ---: | ---: | ---: | ---: |
| 25 | 25 | 16.82 | 21.54 |
| 100 | 100 | 67.27 | 67.27 |
| 200 | 200 | 134.55 | 115.29 |

**Chroma Compression Strength** ranges from 0 to 4. The default of zero
bypasses compression. Above the saturation knee `k`, the path crosses
`C = k L` at chroma `C₀`. For strength `q > 0`, the shoulder width is
`100 / q` chroma units at every lightness. With `e = C − C₀`, the result is
`C′ = C₀ + e / (1 + q e / 100)`. Inverse uses `e′ = C′ − C₀` and
`C = C₀ + e′ / (1 − q e′ / 100)`. Values at or above the asymptote have
no finite inverse.

[ACES 2.0 gamut compression](https://docs.acescentral.com/system-components/output-transforms/technical-details/gamut-compression/#compression)
applies this Rational curve to colorfulness `M`, with the knee and width
derived from gamut boundaries. This DCTL applies it to modCAM16 chroma
`C` with a user-set knee, width and slope. Gamut limiting remains a separate
final step.

The signed slope and transition controls use the ranges above. The
straight region keeps `ΔL / ΔC = m`. The slope starts easing at
`C = K L` and tapers over a fixed scale of 100 chroma units. For
`0 < L < H`, the path holds the following quantity constant.

```text
P = Y(L) − m / (1 − m K) × V(C − K L)
V(d) = d / (1 + max(d, 0) / 100)

0 < L < A     Y(L) = A + A (L − A) / L
A ≤ L ≤ B     Y(L) = L
B < L < H     Y(L) = B + (H − B) (L − B) / (H − L)
```

Intersecting this path with the knee and then with the requested chroma
requires only linear or quadratic equations. Forward and inverse use the
same path and preserve hue and the sign of `J_A`. At and above cube white,
the path is horizontal. With limiting off, `J_A = 0` uses a horizontal path
with `C₀ = 0`. With limiting on, nonpositive lightness maps to black and
inverse at black produces the magenta diagnostic.

## Tone curve overlay

Enable **Show Tone Curve** in Tone to see how the four source
levels, Black Compression, Remap Fit, and Peak Nits shape the
neutral tone curve. The lower-left graph plots input J against output J.
Both axes run from zero to the normalized J of 4000 nits, with 203 nits
at J = 1. Selecting **Inverse** swaps the plotted input and output.

Hollow rings mark the Shadows, Midtones, White, and Highlights targets.
Filled dots mark the fitted values. A chevron at the plot edge indicates an
anchor beyond the axis limit.
The checkbox is off by default. Turn it off for clean playback and delivery
because the enabled overlay is drawn into the image.

## Verification

The DCTL test harness compiles the generated float32 entry points, compares
them with independent float64 calculations, and checks color ordering and
round trips. The portability suite checks both locales with C++ and OpenCL.

```sh
buck2 test --remote-only \
  //products/perceptual-grade-dctl/tests:interface \
  //products/perceptual-grade-dctl/tests:numerical \
  //products/perceptual-grade-dctl/tests:portability
buck2 build --remote-only //products/perceptual-grade-dctl:quality_report --show-output
```

The DCTL product uses the root [MIT](../../LICENSE-MIT) or
[Apache-2.0](../../LICENSE-APACHE) license, at your option.
