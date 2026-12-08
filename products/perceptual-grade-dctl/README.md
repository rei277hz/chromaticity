# Perceptual Grade for DaVinci Resolve

Seven DCTLs grade scene-linear **XYZ D65**, with reference white at Y = 1
(203 nits). They convert to signed modCAM16 cone responses, apply Warp, Tone,
Adaptation, and Appearance in separate nodes, then decode to linear XYZ D65.

| DCTL | Adjustments |
| --- | --- |
| `Perceptual-Grade-1-Linear.dctl` | Exposure, CAT16 source white, and balance, spread and heading on the cyan–red and yellow–blue axes |
| `Perceptual-Grade-1B-XYZ-Input.dctl` | Converts linear XYZ D65 to signed cone responses |
| `Perceptual-Grade-2-Cone-Warp.dctl` | Six hue anchors with Exposure, radial and perpendicular Spread and Hue Offset, and one Half-influence saturation control for Exposure |
| `Perceptual-Grade-3-Cone-Tone.dctl` | Tone curve, Black Compression (0 to 10 nits), Peak Nits, direction, and optional curve overlay |
| `Perceptual-Grade-4-Cone-Adaptation.dctl` | Four tonal a/b targets, Half Saturation, Peak Nits, and direction |
| `Perceptual-Grade-5-Cone-Appearance.dctl` | Muted Gain, Saturation Contrast and Pivot, Shadow/Highlight Chroma, C Tone Crossover and Width, and direction |
| `Perceptual-Grade-6-XYZ-Output.dctl` | Final H–K repair, subtractive density, saturation compression, and decode to linear XYZ D65 |

## Install and use

1. Build both locales. Buck prints the directory containing all 14 standard
   files.

   ```sh
   buck2 build --remote-only //products/perceptual-grade-dctl:dctl --show-output
   ```

2. In Resolve's **Project Settings → Color Management → Lookup Tables**, open
   the LUT folder and install the seven English files or the seven Simplified
   Chinese files with the `-zh-HANS` suffix. Choose **Update Lists**. On the
   Color page, add the DCTL effects on serial nodes in the order shown above.
   The original five-file chain remains available through `:dctl_legacy`.
   Prototype targets remain opt-in and are excluded from the standard `:dctl`
   bundle.
3. If your node graph works in RGB or log, place a Color Space Transform before
   Linear to convert the working gamut and gamma to **CIE XYZ** with **Linear**
   gamma and D65 white. After XYZ Output, use the reverse transform to return to
   the working gamut and gamma. Set tone mapping and gamut mapping to **None**
   on both transforms. Keep display rendering and RGB operations outside the
   cone-response nodes.
4. Match **Peak Nits** across Tone and Adaptation. The default is 1000 nits.
   Warp, Tone, Adaptation, and Appearance pass valid input through at reset.
   XYZ Output applies Subtractive Density at reset. Set it to zero for a
   float32 XYZ round trip with export repair where the final appearance requires it.

## Color and export

Use the **Direction** menu on Warp, Tone, Adaptation, and Appearance to audition
their inverses. To undo the complete grade before XYZ Output, place inverse
copies in reverse order: Appearance, Adaptation, Tone, then Warp. Use matching
settings and Peak Nits.

Warp has six fixed input hues at 60° intervals in the modCAM16 opponent plane:
30°, 90°, 150°, 210°, 270°, and 330°. **Radial Spread** (−100% to +150%) and **Radial Hue Offset**
(−180° to +180°) change the length and direction of the anchor's own color
axis. **Perpendicular Spread** (−90% to +90%) and **Perpendicular Hue Offset**
(−90° to +90°) adjust the axis 90° counterclockwise from it. Adjust the radial
controls to move a color on the anchor. Adjust the perpendicular controls to shape nearby hues while keeping
the anchor color in place. Between anchors, Warp blends the two axis
transforms linearly by incoming hue. At 0°, the 330° and 30° anchors contribute
equally.

**Exposure** (−0.5 to +0.5 stop) scales signed lightness and both opponent
coordinates together. Warp interpolates the stops between adjacent input hues
and applies zero stops to exact neutrals. **Half-influence saturation** sets the
input saturation `C / |J_A|` at which half the interpolated stops apply. It
ranges from 0.05 to 1.00 and defaults to 0.25. With that default, an input
with `C = 10` and `J_A = 40` receives +0.25 stop from a +0.5-stop edit.
Increasing input saturation smoothly brings the exposure closer to the full
edit. Warp measures saturation before Spread and Hue Offset, and its slider
operates independently of Adaptation.

Existing six-anchor grades use the new Exposure response. Saved Exposure values
outside the new half-stop range must be brought within range. Grades saved with the twelve-anchor Warp
need their Warp settings recreated.

In Appearance, **C Tone Crossover** sets the lightness where Shadow Chroma and
Highlight Chroma both reach zero. **C Tone Crossover Width** scales the fade
distance on both sides from 0.25× to 2×. At the default 1× and a crossover of
0.45, the tonal weights reach full strength at normalized lightness 0 and
0.90. At 0.5× they reach full strength closer to the crossover, at 0.225
and 0.675.

XYZ Output preserves signed and HDR values, including values above 1024. The
Resolve chain omits the input RGB repair and AP1-D65 boundary mapping used
for Blender and ACES 2.0 compatibility. Invalid cone data propagates through
the cone nodes to the magenta diagnostic at XYZ Output. Both Warp directions
trigger this diagnostic across the image if any sector collapses, folds, or
cannot be certified invertible.

**Subtractive Density** applies APD/ADX-inspired base-10 attenuation to the
modCAM16 achromatic lightness magnitude after H–K repair. It preserves the
lightness sign, chroma, and hue. For saturation `s = C / |J_A|` and **Density
Pivot** `p`, it multiplies `|J_A|` by `10^(-D * s² / (s² + p²))`, where `D`
is the density amount. Exact neutrals pass through. At the pivot, half the
density applies. Density ranges from 0 to 0.60 and defaults to 0.05. The
pivot ranges from 0.05 to 2.0 and defaults to 0.70. Both controls must be finite
and within their ranges. The calculation uses modCAM16 coordinates alone.

**Saturation Compression** is an optional XYZ Output control, off by default.
It uses the modCAM16 saturation ratio `C / |J_A|` after Subtractive Density,
preserving signed achromatic lightness and scaling the opponent axes together.
Colors up to the **Saturation Knee** pass through the shoulder unchanged. Above
the knee, the output saturation approaches the **Saturation Ceiling** smoothly. The
defaults are 0.7 for the knee and 0.9 for the ceiling. Both controls must be
finite and satisfy `0 ≤ knee < ceiling ≤ 2` regardless of the switch position.
Invalid controls trigger the magenta diagnostic. At zero achromatic lightness,
enabled compression sends chromatic input to black.

## Tone and Color J/C variant catalog

Each design below is available in English and Simplified Chinese. The variant
links lead to the corresponding build instructions.

### Integrated 2-3A variants

Each variant replaces Cone Tone and Color J/C in the cone chain. The legacy
variants apply their chroma shaping before saturation-preserving Tone.
Unified Chroma applies Tone first, then C Muted/Vivid and Shadow/Highlight
Chroma. Its C Tone Crossover selects the normalized output neutral J where
both tonal chroma adjustments reach zero, with `1` representing `J=100`.
Legacy variants retain the input-lightness crossover.
Legacy variants use `s = C / (C + (35/75) * abs(J_A))` for their pivots.

| Variant and Buck target | Tone Fit and H–K Influence | Global chroma controls | Saturation pivot or crossover | Global gain near gray | Shadow and Highlight Chroma fade | Inverse |
| --- | --- | --- | --- | --- | --- | --- |
| [Unified Chroma baseline](#unified-chroma-baseline) (`:dctl_legacy`) | Fit `-2` to `+2`, H–K Influence fixed at `1.0` | C Muted Gain and C Vivid Gain shape one curve after Tone | HDR-picker-compressed `C / abs(J_A)`, default `0.5`, range `0–0.99` | Approaches `2^(C Muted Gain)` at a positive crossover. Zero crossover gives Vivid Gain. | Interpolates the gain multiplier and approaches unity near gray | Chroma closed form. Tone uses a scalar solve. |
| [Legacy Log Gain](#integrated-tone-and-color-jc-prototype) (`:jc_tone_fit_prototype`) | Fit `-2` to `+6`, H–K Influence `0` to `1` | C Contrast followed by C Muted and C Vivid | Adjustable C Pivot for contrast. Muted and Vivid meet at `s = 0.50` after contrast. | Approaches `2^(-C Contrast)` as Muted and Vivid fade | Interpolates in stops and approaches unity near gray | Global curve closed form. Tonal gain and Tone use scalar solves. |
| [Linear Gain](#linear-gain-audition) (`:jc_tone_fit_linear_gain_prototype`) | Fit `-2` to `+6`, H–K Influence `0` to `1` | C Contrast followed by C Muted and C Vivid | Adjustable C Pivot for contrast. Muted and Vivid meet at `s = 0.50` after contrast. | Approaches `2^(-C Contrast)` as Muted and Vivid fade | Interpolates the gain multiplier and approaches unity near gray | Chroma closed form. Tone uses a scalar solve. |

Near-gray gain describes faintly colored pixels at nonzero lightness. Exact
gray stays neutral.
[Equations and Resolve audition](JC-OVERLAP-PROTOTYPES.md#integrated-tone-and-jc)

### Standalone 3A variants

For a standalone cone variant, replace the standard 2-3A node with Cone Tone
from `:standalone_tone_jc` followed by the selected Color J/C variant. XYZ
variants operate directly on scene-linear XYZ D65. LGG means Lift, Gamma, and Gain.

| Variant | Domain | Tonal weighting | J adjustment | C adjustment and pivot | Near-gray behavior | Inverse in the DCTL |
| --- | --- | --- | --- | --- | --- | --- |
| Standalone Color J/C (`:standalone_tone_jc`) | Cone | Four anchors with interpolation between neighbors | Local lightness contrast at fixed chroma, shared J center and width | Per-tone contrast, shared C center and width, overall gain | J fades. C retains relative gain. | J scalar solve, C closed form |
| [Adjacent Overlap](#color-jc-tonal-overlap-prototypes) (`:jc_overlap_prototypes`) | Cone | Each anchor also receives its immediate neighbors | Local lightness contrast at fixed chroma, shared J center and width | Per-tone contrast, shared C center and width, overall gain | J fades. C retains relative gain. | J scalar solve, C closed form |
| [Broad Overlap](#color-jc-tonal-overlap-prototypes) (`:jc_overlap_prototypes`) | Cone | Each anchor receives all four rows with distance falloff | Local lightness contrast at fixed chroma, shared J center and width | Per-tone contrast, shared C center and width, overall gain | J fades. C retains relative gain. | J scalar solve, C closed form |
| [Broad Overlap with Anchor Centers](#color-jc-tonal-overlap-prototypes) (`:jc_anchor_centers_prototype`) | Cone | Broad overlap for contrast amounts | Local lightness contrast at fixed chroma, J center per anchor, shared J width | Per-tone contrast, C center per anchor, shared C width, overall gain | J fades. C retains relative gain. | J scalar solve, C closed form |
| [Linear Gain](#color-jc-tonal-overlap-prototypes) (`:jc_gain_prototypes`) | Cone | Four anchors with broad overlap | Saturation-preserving local contrast | Gain per tone, linear multiplier blend, half weight at `s = 0.10` | J and C gains fade to unity | J scalar solve, C quadratic |
| [Log Gain](#color-jc-tonal-overlap-prototypes) (`:jc_gain_prototypes`) | Cone | Four anchors with broad overlap | Saturation-preserving local contrast | Gain per tone, blend in stops, half weight at `s = 0.10` | J and C gains fade to unity | J and C scalar solves |
| [Global Shape](#global-color-jc-shaping-prototype) (`:jc_global_shape_prototype`) | Cone | Global curves with a shadow/highlight crossover | Saturation-preserving contrast, pivot, toe, shoulder, and saturation bias | C Contrast and C Pivot, fixed-midpoint Muted and Vivid, tonal gain in stops | J can move gray. C Contrast retains relative gain. Muted/Vivid and tonal gains approach unity. | J and global C closed form, tonal C scalar solve |
| [Surface](#color-jc-saturation-surface-prototype) (`:jc_surface_prototype`) | XYZ | Adjacent H–K anchors with cubic interpolation | Additive lightness offset, shared J center and width | Per-tone contrast, shared C center and width, overall gain | J fades. C retains relative gain. | Forward only |
| [LGG Baseline](#color-jc-lgg-prototype) (`:jc_prototype`) | XYZ | Four H–K anchors with separate J and C Fit | LGG per tone | LGG on a log-like axis, fixed `35/75` ratio pivot | J Lift can move gray. C retains relative gain. | Forward only |
| [LGG NonLog](#color-jc-lgg-prototype) (`:jc_prototype`) | XYZ | Four H–K anchors with separate J and C Fit | LGG per tone | LGG on an inverse-square-root axis, fixed `35/75` ratio pivot | J Lift can move gray. C retains relative gain. | Forward only |
| [LGG Pivot](#color-jc-lgg-prototype) (`:jc_prototype`) | XYZ | Four H–K anchors with separate J and C Fit | LGG per tone | LGG on a log-like axis, adjustable ratio pivot from `0.05` to `2.00` | J Lift can move gray. C retains relative gain. | Forward only |

The LGG pivot is the chroma-to-lightness ratio `C / abs(J_A)`. A ratio of
`35/75` corresponds to `0.50` on the normalized saturation scale `s`.
Cone variants defer H–K repair to XYZ Output. The standalone XYZ variants
apply H–K repair inside the DCTL.
[Standalone Color J/C](REVERSIBLE-STAGE-3.md#how-color-jc-preserves-order) ·
[Cone auditions](JC-OVERLAP-PROTOTYPES.md) ·
[Surface audition](JC-SURFACE-PROTOTYPE.md) ·
[LGG auditions](JC-LGG-PROTOTYPE.md)

## Color J/C tonal overlap prototypes

Adjacent Overlap and Broad Overlap spread the influence of each J and C
Contrast slider across the existing tonal anchors. Use either prototype in
the Color J/C position of the cone chain. The target builds four files across
English and Simplified Chinese.

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:jc_overlap_prototypes --show-output
```

Broad Overlap with Anchor Centers gives each tonal row its own J Center and
C Center. Use the separate target to build the English and Simplified Chinese
editions.

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:jc_anchor_centers_prototype --show-output
```

The Linear Gain and Log Gain prototypes preserve saturation during J
adjustments. Each tonal row pairs J Contrast with a C Gain control that fades
near gray.

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:jc_gain_prototypes --show-output
```

[Overlap weights, anchor centers, gain variants, and Resolve audition](JC-OVERLAP-PROTOTYPES.md)

## Integrated Tone and Color J/C prototype

The Legacy Log Gain prototype combines Cone Tone and Global Shape's original
chroma controls in one DCTL for comparison with Unified Chroma. Place it after
XYZ Input and before Warp and XYZ Output when auditioning it.

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:jc_tone_fit_prototype --show-output
```

Build details and Resolve audition steps are in the
[integrated Tone and J/C guide](JC-OVERLAP-PROTOTYPES.md#integrated-tone-and-jc).

### Linear Gain audition

This integrated variant gives Shadow and Highlight Chroma a Linear Gain fade
with a quadratic inverse. C Contrast, C Pivot, C Muted and C Vivid use the same
curve as Legacy Log Gain. The target builds English and Simplified Chinese files.

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:jc_tone_fit_linear_gain_prototype --show-output
```

Tone's inverse still uses a scalar solve. [Linear Gain behavior and Resolve audition](JC-OVERLAP-PROTOTYPES.md#linear-gain-audition)

### Unified Chroma baseline

This is the Tone J/C node in the legacy five-stage chain. The default seven
stage chain exposes Tone and Appearance separately. Its opt-in prototype
build remains available for comparison with other designs.
C Muted Gain and C Vivid Gain shape saturation after Tone. C Saturation
Crossover uses the HDR Color Picker's compressed saturation coordinate,
`u = s / sqrt(k^2 + s^2)`, where `s = C / abs(J_A)` and
`k = 34.09902169100728 / 75`. The numerator is the fitted `K` from
`//libraries/hdr-color-picker-core:radius_fit`. The crossover ranges from `0`
to `0.99` and defaults to `0.5`. A positive crossover places the gain halfway
between the endpoints in stops. Zero applies Vivid Gain to every chromatic
sample. C Muted Gain,
C Vivid Gain, Shadow Chroma, and Highlight Chroma range from `-4` to `+4`
stops. The baseline uses the original smooth Tone curve and the Linear Gain
fade for Shadow and Highlight Chroma. H–K Influence is fixed at `1.0` and
Remap Fit is limited to `-2` through `+2`. The target builds English and
Simplified Chinese DCTLs.

C Tone Crossover uses normalized output-neutral J. It ranges from `0.1`
to `1.4` in steps of `0.001`, defaults to `0.45`, and reads `1.0` for
neutral `J=100`.
Shadow and Highlight Chroma use `abs(J_A)/100` after Tone, which equals
normalized output J for neutrals.

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:dctl --show-output
buck2 build --remote-only //products/perceptual-grade-dctl:jc_tone_fit_unified_chroma_prototype --show-output
```

[Unified curve, inverse, and Resolve audition](JC-OVERLAP-PROTOTYPES.md#unified-chroma-audition)

### Tone curve overlay

Enable **Show Tone Curve** in Unified Chroma to see how the four source
levels, Black Compression, Remap Fit, and Peak Nits shape the
neutral tone curve. The lower-left graph plots input J against output J.
Both axes run from zero to the normalized J of 4000 nits, with 203 nits
at J = 1. Selecting **Inverse** swaps the plotted input and output.

Hollow rings mark the Shadows, Midtones, White, and Highlights targets.
Filled dots mark the fitted values. A chevron at the plot edge indicates an
anchor beyond the axis limit.
The checkbox is off by default. Turn it off for clean playback and delivery
because the enabled overlay is drawn into the image.

## Global Color J/C shaping prototype

Global Shape gives lightness and saturation separate contrast pivots and
controls for each end of their curves. J Contrast grades neutral colors and
preserves cone-chart saturation. Shadow Chroma and Highlight Chroma adjust
saturation by lightness. C Pivot controls only the C Contrast crossover.
Muted and Vivid shape opposite ends around a fixed midpoint. Raising C Pivot
raises saturation at negative contrast and lowers it at positive contrast
for chromatic samples at nonzero lightness.

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:jc_global_shape_prototype --show-output
```

Use the English or Simplified Chinese DCTL in the Color J/C position of the
cone chain. [Controls and Resolve audition](JC-OVERLAP-PROTOTYPES.md#global-jc-shaping)

## Warp quadratic Scale audition

This Warp variant linearly interpolates positive scale slopes between radial
anchors, giving the scale operation a closed-form quadratic inverse. The target
builds English and Simplified Chinese files for the Warp position in the cone
chain.

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:warp_quadratic_scale_prototype --show-output
```

Hue, chroma radius and Adaptance retain their iterative inverses.
[Scale behavior and Resolve audition](REVERSIBLE-STAGE-3.md#warp-quadratic-scale-audition)

## Color-JC saturation surface prototype

The standalone XYZ surface prototype gives J and C one contrast amount per
tone anchor and independent saturation centers and widths. A single slider
sets overall chroma gain. Build the English and Simplified Chinese versions with

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:jc_surface_prototype --show-output
```

The control equations, design decisions, and Resolve audition steps are in the
[saturation surface design](JC-SURFACE-PROTOTYPE.md).

## Color-JC LGG prototype

The standalone XYZ prototype puts six scalar Lift, Gamma and Gain controls in
each tonal row, three for lightness and three for chroma. Build all three
variants in English and Simplified Chinese, for six prototype files total, with

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:jc_prototype --show-output
```

The file list, control equations, Resolve audition procedure and development
path through the reference library and Next Blender are in the
[LGG prototype design](JC-LGG-PROTOTYPE.md).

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
