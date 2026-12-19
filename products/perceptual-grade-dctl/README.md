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
| `Perceptual-Grade-5-Cone-Appearance.dctl` | Saturation Contrast, tonal chroma and rational chroma compression |
| `Perceptual-Grade-6-XYZ-Output.dctl` | Converts cone responses to linear XYZ D65, with optional per-channel RGB gamut compression |

## Install and use

1. Build both locales. Buck prints the directory containing 14 DCTL files,
   seven English files and seven Simplified Chinese files.

   ```sh
   buck2 build --remote-only //products/perceptual-grade-dctl:dctl --show-output
   ```

2. In Resolve's **Project Settings → Color Management → Lookup Tables**, open
   the LUT folder and install the seven English files or the seven Simplified
   Chinese files with the `-zh-HANS` suffix. Choose **Update Lists**. On the
   Color page, add the DCTL effects on serial nodes in the order shown above.
   This build replaces Stage 6 under the same filename. Keep a copy of the
   previous DCTLs if you need to reproduce existing grades. XYZ Output is
   forward-only, and its Threshold and Limit sliders now measure each
   channel's deficit relative to the brightest channel. Reset Stage 6 and
   retune those controls when moving a grade from the J–C limiter.
3. If your node graph works in RGB or log, place a Color Space Transform before
   Linear to convert the working gamut and gamma to **CIE XYZ** with **Linear**
   gamma and D65 white. After XYZ Output, use the reverse transform to return to
   the working gamut and gamma. Set tone mapping and gamut mapping to **None**
   on both transforms. Keep display rendering and RGB operations outside the
   cone-response nodes.
4. Choose the same **Peak Nits** on Tone and Adaptation. The control appears
   on both nodes because the DCTLs run separately. Selecting different peaks
   gives **undefined DCTL behavior**. The default is 1000 nits.
   Warp, Tone, Adaptation, and Appearance pass valid input through at reset.
   XYZ Output defaults to limiting in ACEScg AP1.

## Color and export

To reverse the four cone grading stages, set **Direction** to **Inverse** on
copies of Appearance, Adaptation, Tone and Warp, in that order. Match the
original settings, including Peak Nits. If you start from linear XYZ D65
exported with **Limit to Gamut** off, first use **1B XYZ Input** to convert
it back to cone responses. XYZ Input cannot undo compression or recover
clipped channels. For a round trip back to XYZ, finish with another XYZ
Output with limiting off.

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
coordinates together. **Half-Influence Saturation** sets the saturation
`h` where exposure reaches half its selected stop amount. It ranges from
0.05 to 1.00 and defaults to 0.25. Warp measures modCAM16 saturation
`S = C / |J_A|` before Spread and Hue Offset. It interpolates Exposure stops by input hue, including
across the 330° to 30° seam. The same gain applies to `J_A`, `a` and `b`.

```text
weight = S² / (S² + h²)
gain   = 2^(Exposure × weight)
```

Exact neutrals receive zero exposure. The weight approaches one at high
saturation and reaches one for chromatic colors at zero lightness.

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

### Chroma compression

Appearance finishes with a hue-preserving shoulder. Raise **Chroma Compression
Strength** to reduce chroma above **Saturation Knee**. The knee uses the same
compressed saturation scale as Saturation Pivot and Blender’s Appearance
Distribution. At the default 0.65, compression starts near `C / |J_A| = 0.389`.

| Control | Default | Range | Effect |
| --- | ---: | --- | --- |
| Chroma Compression Strength | 0 | 0–4 | Zero bypasses compression. Positive values limit the excess above the knee to less than 100 divided by strength. |
| Saturation Knee | 0.65 | 0–0.95 | Sets where the shoulder starts. |
| Compression Slope | 0 | −1 to 1 | Positive values decrease absolute lightness as chroma falls. Negative values increase it. |
| Shadow Slope Transition | 10 | 1–1093 | Below this absolute lightness the slope eases toward zero at black. |
| Highlight Slope Transition | 985 | 2–1094 | Above this absolute lightness the slope eases toward zero near 1095. |

Keep the shadow transition below the highlight transition. The absolute slope
times the decoded knee must be at most 0.90. Inverse Appearance first expands
the shoulder, then undoes tonal chroma and contrast. Invalid slider pairs and
unreachable inverse colors produce the diagnostic color.

## XYZ Output

XYZ Output decodes physical cone responses to linear XYZ D65. Turn **Limit to
Gamut** off to return this signed XYZ directly. With limiting on (the default),
**Output Gamut** selects the linear RGB space used for compression. ACEScg AP1
(default) uses Bradford adaptation from D65 to ACES white. Rec.2020 and
Rec.709 use D65 directly. The result returns to linear XYZ D65.

At reset, Stage 6 clips only negative RGB values to zero. There is no upper
cap, so HDR values such as `(2000, 900, 600)` pass through unchanged. If all
three channels are nonpositive, the result is black. Otherwise, compression
preserves the brightest channel and can change hue and lightness.

Each pair of sliders acts independently. For a pixel with peak
`A = max(R, G, B)` above zero, the deficit `d` measures how far a channel
falls below that peak.

| Threshold and Limit | Channel | Deficit |
| --- | --- | --- |
| Cyan | Red | `1 − R/A` |
| Magenta | Green | `1 − G/A` |
| Yellow | Blue | `1 − B/A` |

To soften clipping in cyans, raise **Cyan Limit** from 1.00 to 1.25.
With **Cyan Threshold** at 0.80, red stays unchanged down to 20% of the
peak. Below that point the curve lifts red, reaching zero when the input
red is −25% of the peak. More negative values clip to zero. Green and blue
still follow their own settings.

**Threshold** `T` ranges from 0 to 1 and defaults to 0.80. **Limit** `L`
ranges from 1 to 2 and defaults to 1.00. Setting either to 1 gives hard
clipping for that channel. The shared **Roll-off** `p` ranges from 0.50 to
4.00 and defaults to 1.20. Higher values keep the result closer to the
input near the threshold.

With compression active, the channel passes through for `d ≤ T` and clips
to zero for `d ≥ L`. In between, Stage 6 uses a curve based on the
[ACES 1.3 parametric shoulder](https://docs.acescentral.com/rgc/specification/).

```text
w = 1 − T
k = 1 − (w / (L − T))^p
f(d) = T + (d − T) / (1 + k ((d − T) / w)^p)^(1/p)
output channel = A (1 − f(d))
```

Invalid cone responses, including errors propagated from upstream stages,
produce the magenta error pattern even when limiting is off.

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

The portability suite compiles all seven stages in both locales as C++ and
OpenCL. Interface and numerical tests exercise forward Output, gamut
selection, and signed round trips through XYZ Input with limiting disabled.

```sh
buck2 test --remote-only //products/perceptual-grade-dctl/tests:{interface,numerical,portability}
```

The DCTL product uses the root [MIT](../../LICENSE-MIT) or
[Apache-2.0](../../LICENSE-APACHE) license, at your option.
