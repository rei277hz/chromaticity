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
| `Perceptual-Grade-5-Cone-Appearance-Density-After.dctl` | The same Appearance controls with Subtractive Density applied after them |
| `Perceptual-Grade-5-Cone-Appearance-Density-After-Gradual.dctl` | After ordering with a slower rational Subtractive Density curve |
| `Perceptual-Grade-6-XYZ-Output-Rational.dctl` | Optional H–K repair, Rational saturation compression, and gamut limiting, with linear XYZ D65 output |
| `Perceptual-Grade-6-XYZ-Output-Exponential.dctl` | The same output controls with an Exponential saturation shoulder |

## Install and use

1. Build both locales. Buck prints the directory containing 18 DCTL files,
   nine English files and nine Simplified Chinese files.

   ```sh
   buck2 build --remote-only //products/perceptual-grade-dctl:dctl --show-output
   ```

2. In Resolve's **Project Settings → Color Management → Lookup Tables**, open
   the LUT folder and install the nine English files or the nine Simplified
   Chinese files with the `-zh-HANS` suffix. Choose **Update Lists**. On the
   Color page, add the DCTL effects on serial nodes in the order shown above.
   Use one Appearance variant in a node chain.
3. If your node graph works in RGB or log, place a Color Space Transform before
   Linear to convert the working gamut and gamma to **CIE XYZ** with **Linear**
   gamma and D65 white. After XYZ Output, use the reverse transform to return to
   the working gamut and gamma. Set tone mapping and gamut mapping to **None**
   on both transforms. Keep display rendering and RGB operations outside the
   cone-response nodes.
4. Match **Peak Nits** across Tone and Adaptation. The default is 1000 nits.
   Warp, Tone, Adaptation, and Appearance pass valid input through at reset.
   At reset, XYZ Output limits to ACEScg AP1 with **H–K Repair** off and
   **Saturation Compression** at zero. For an open-range float32 XYZ round trip,
   turn off **Limit to Gamut**.

## Color and export

Use the **Direction** menu on Warp, Tone, Adaptation, and Appearance to audition
their inverses. To undo the complete grade before XYZ Output, place inverse
copies in reverse order: Appearance, Adaptation, Tone, then Warp. Use matching
settings and Peak Nits.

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

XYZ Output returns linear XYZ D65 in every mode. **Limit to Gamut** defaults
on. **Output Gamut** selects a linear RGB cube with channel bounds from 0 to
1024. The default is native ACEScg AP1, using Bradford adaptation from D65
to ACES white for the boundary test. Rec.2020 and Rec.709 use D65 directly.
Turning off the limit allows signed and HDR values beyond that cube.
Invalid cone data propagates through
the cone nodes to the magenta diagnostic at XYZ Output. Both Warp directions
trigger this diagnostic across the image if any sector collapses, folds, or
cannot be certified invertible.

**H–K Repair** defaults to off. When enabled, the standard H–K guard runs
before Saturation Compression and Limit to Gamut. When disabled, the output
mapping receives the incoming appearance directly.

**Subtractive Density** is in both Appearance variants and works independently
of Saturation Compression. Density `D` ranges from −1 to +1 and
defaults to zero. **Density Knee** defaults to 0.4. For modCAM16 saturation
`s = C / |J_A|`, its weight is zero through the knee and rises as
`1 − exp(−((s − knee) / 0.4)²)` above it. The curve has zero slope at the knee
and approaches a weight of 1 asymptotically. Appearance scales signed `J_A`
and both opponent coordinates by `10^(−D × weight)`, preserving hue and
saturation. Negative density lifts lightness. Reverse applies the reciprocal
gain directly. Both variants apply density after the other Appearance
controls. The fast variant uses the exponential curve above. The gradual
variant uses `u = max(s − knee, 0) / 0.4` and
`weight = u² / (1 + u²)`. This keeps the same knee and transition scale while
the weight rises more gradually toward 1.

**Saturation Compression** is an amount slider from 0 to 4, defaults to zero,
and increases compression as it rises. **Saturation Knee** defaults to 0.4.
For saturation `s = C / |J_A|` above knee `k`, let `e = s − k` and let `a` be
the amount. The Rational DCTL uses `k + e / (1 + a e)`. The Exponential DCTL
uses `k + (1 − exp(−a e)) / a`, with its continuous zero-amount limit equal to
the input saturation. Both curves approach the same asymptotic saturation
`k + 1/a`. At knee 0.4 and amount 2, this is 0.9. The two files let you
compare how each shoulder approaches that asymptote.

| Limit to Gamut | Saturation Compression amount | Mapped result |
| --- | --- | --- |
| Off | Zero | Decode the optionally H–K-repaired appearance directly. |
| Off | Positive | Apply the selected shoulder without boundary mapping. At zero achromatic lightness, chromatic input maps to black. |
| On | Zero | Preserve colors inside the cube. Project an outside color to the boundary at the same achromatic lightness and hue. |
| On | Positive | Compare the shoulder result with the directional boundary and map to the boundary if the shoulder would exceed it. |

When limiting is on, nonpositive achromatic lightness maps to black and
lightness at or above the cube white maps to neutral white. At intermediate
lightness, an input outside the cube maps directly to the boundary when that
boundary is at or below the knee. Otherwise the selected shoulder is evaluated
first and its result is compared with the boundary. Boundary mapping stays
active when compression amount is zero.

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
