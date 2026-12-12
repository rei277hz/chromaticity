# Perceptual Grade for DaVinci Resolve

Seven DCTLs grade scene-linear **XYZ D65**, with reference white at Y = 1
(203 nits). They convert to signed modCAM16 cone responses, apply Warp, Tone,
Adaptation, and Appearance in separate nodes, then decode to linear XYZ D65.

| DCTL | Adjustments |
| --- | --- |
| `Perceptual-Grade-1-Linear.dctl` | Exposure, CAT16 source white, and balance, spread and heading on the cyan–red and yellow–blue axes |
| `Perceptual-Grade-1B-XYZ-Input.dctl` | Converts linear XYZ D65 to signed cone responses |
| `Perceptual-Grade-2-Cone-Warp.dctl` | Six hue anchors with Exposure, radial and perpendicular Spread and Hue Offset, and one Half-Influence Saturation control for Exposure |
| `Perceptual-Grade-3-Cone-Tone.dctl` | Tone curve, Black Compression (0 to 10 nits), Peak Nits, direction, and optional curve overlay |
| `Perceptual-Grade-4-Cone-Adaptation.dctl` | Four tonal a/b targets, Half-Influence Saturation, Peak Nits, and direction |
| `Perceptual-Grade-5-Cone-Appearance.dctl` | Saturation Contrast and Pivot, Shadow/Highlight Chroma, Tone Crossover and Width, and direction |
| `Perceptual-Grade-6-XYZ-Output.dctl` | Final H–K repair, saturation compression with signed density, and gamut limiting, with linear XYZ D65 output |
| `Perceptual-Grade-6-XYZ-Output-SourceEnergy.dctl` | Comparison output with a bounded lift scaled by post-density source energy |
| `Perceptual-Grade-6-XYZ-Output-Open.dctl` | Comparison output with the full lightness bound |

## Install and use

1. Build both locales. Buck prints the directory containing the 14 standard
   files and four H–K lift comparison files. The variants are named
   `Perceptual-Grade-6-XYZ-Output-SourceEnergy` and
   `Perceptual-Grade-6-XYZ-Output-Open`, with matching Simplified Chinese files.

   ```sh
   buck2 build --remote-only //products/perceptual-grade-dctl:dctl --show-output
   ```

2. In Resolve's **Project Settings → Color Management → Lookup Tables**, open
   the LUT folder and install the seven English files or the seven Simplified
   Chinese files with the `-zh-HANS` suffix. Choose **Update Lists**. On the
   Color page, add the DCTL effects on serial nodes in the order shown above.
   To compare the H–K lift variants, use either additional XYZ Output file in
   place of the unsuffixed final stage.
3. If your node graph works in RGB or log, place a Color Space Transform before
   Linear to convert the working gamut and gamma to **CIE XYZ** with **Linear**
   gamma and D65 white. After XYZ Output, use the reverse transform to return to
   the working gamut and gamma. Set tone mapping and gamut mapping to **None**
   on both transforms. Keep display rendering and RGB operations outside the
   cone-response nodes.
4. Match **Peak Nits** across Tone and Adaptation. The default is 1000 nits.
   Warp, Tone, Adaptation, and Appearance pass valid input through at reset.
   At reset, XYZ Output limits to ACEScg AP1 with **Saturation Compression**
   and its density adjustment off. For an open-range float32 XYZ round trip
   with export repair, turn off **Limit to Gamut**.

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

**Saturation Compression** enables both the saturation shoulder and
**Subtractive Density**. The switch defaults to off. Above the **Saturation
Knee** (default 0.70), the shoulder rolls modCAM16 saturation `s = C / |J_A|`
smoothly toward the **Saturation Ceiling** (default 0.90). Positive density
reduces `|J_A|`, and negative density increases it. Set density to zero for
compression alone. Density `D` ranges from −0.40 to +1.00 and defaults to
0.05. All three sliders must be finite and within range, with
`0 ≤ knee < ceiling ≤ 2` in every mode. Invalid controls trigger the magenta
diagnostic.

Density strength follows the fraction of input saturation removed by the
shoulder. Let `s_m` be the saturation mapped using the slider knee and ceiling.
The weight is zero through the knee and `1 − s_m / s` above it. At zero
lightness, the weight is one for chromatic input and zero for black.
XYZ Output multiplies signed `J_A` and both opponent coordinates by
`10^(−D × weight)` before compressing saturation. This scales lightness and
chroma together, preserving hue and the saturation ratio. Gamut limiting can
narrow the final shoulder at the adjusted lightness. The density weight always
uses the slider ceiling.

The two additional XYZ Output files omit the standard H–K repair. They measure
the chroma reduction from the configured saturation and gamut mapping, then use
it to request a bounded lightness lift. Let `Z = 66 × (C - C_mapped)`, where `C` is
post-density chroma and `C_mapped` is the chroma selected by the output mapping.
The **Saturated Color Lift Strength** control scales the lift after the bounded
response is evaluated. With strength `s`, the lift is
`G = s × L × Z / sqrt(4 × L² + Z²)`. Zero disables the extra lift, one uses
the unscaled bounded response, and values above one increase it. SourceEnergy uses
`L = 0.44 × min(H², max(E, 0))`; Open uses `L = 0.44 × H²`. `E` is the
post-density, pre-compression energy. The output mapping then evaluates its
shoulder and selected gamut boundary at the lifted lightness. The SourceEnergy
bound tends to zero as positive source energy approaches zero. Open can lift a
zero-energy chromatic input when its mapping removes chroma. In Open, a strong
lift may carry negative source energy through zero.

| Limit to Gamut | Saturation Compression | Mapped result |
| --- | --- | --- |
| Off | Off | Decode the repaired appearance directly. |
| Off | On | Preserve saturation through the knee, then roll off smoothly toward the slider ceiling. At zero achromatic lightness, chromatic input maps to black. |
| On | Off | Preserve colors inside the cube. Project an outside color to the boundary at the same achromatic lightness and hue. |
| On | On | Use the lower of the slider ceiling and the boundary saturation at that lightness and hue as the shoulder ceiling. |

When limiting is on, nonpositive achromatic lightness maps to black and
lightness at or above the cube white maps to neutral white. At intermediate
lightness, if the boundary is at or below the knee, saturation passes through
up to the boundary and higher saturations map directly to it. Otherwise the
shoulder starts at the knee and its width is the distance to the effective
ceiling. For example, with a knee of 0.70, a slider ceiling of 0.90 and a
boundary at 0.80, an input saturation of 1.00 maps to 0.775. The comparison
files use that same shoulder and boundary rule to find chroma reduction before
applying their lightness lift.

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
