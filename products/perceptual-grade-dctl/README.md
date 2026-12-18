# Perceptual Grade for DaVinci Resolve

Seven stages grade scene-linear **XYZ D65**, with reference white at Y = 1
(203 nits). They convert to signed modCAM16 cone responses, apply Warp, Tone,
Adaptation, and Appearance in separate nodes, then decode to linear XYZ D65.

| DCTL | Adjustments |
| --- | --- |
| `Perceptual-Grade-1-Linear.dctl` | Exposure, CAT16 source white, and balance, spread and heading on the cyan–red and yellow–blue axes |
| `Perceptual-Grade-1B-XYZ-Input.dctl` | Converts linear XYZ D65 to signed cone responses |
| `Perceptual-Grade-2-Cone-Warp.dctl` | Six hue anchors with Exposure, Exposure Bend, radial and perpendicular Spread and Hue Offset, and one Half-Influence Saturation control for Exposure |
| `Perceptual-Grade-3-Cone-Tone.dctl` | Tone curve, Black Compression (0 to 10 nits), Peak Nits, direction, and optional curve overlay |
| `Perceptual-Grade-4-Cone-Adaptation.dctl` | Four tonal a/b targets, Half-Influence Saturation, Peak Nits, and direction |
| `Perceptual-Grade-5-Cone-Appearance.dctl` | Saturation Contrast and tonal chroma |
| `Perceptual-Grade-6-XYZ-Output.dctl` | Converts cone responses to linear XYZ D65, with optional J–C gamut compression and limiting |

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
   For existing grades, keep a copy of the previous DCTLs. Older Output
   compression, slope, focus and density settings have no exact translation.
   Recreate output behavior with the new Threshold, Limit and Roll-off
   controls. Use Warp Exposure and Exposure Bend for grading changes, then
   review the result with XYZ Output.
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

Use the **Direction** menu on each stage to audition its inverse. To undo the
complete grade, place inverse copies in reverse order: XYZ Output, Appearance,
Adaptation, Tone, then Warp. In inverse mode, XYZ Output takes linear XYZ and
restores cone responses for the preceding node.
Use matching settings and Peak Nits. With gamut limiting enabled, inverse
Output requires a color inside the cube. With limiting off, Output also
supports inversion at zero lightness.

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
coordinates together. At each input hue, **Exposure Bend** sets the raw
modCAM16 saturation `S = C / |J_A|` where the change in exposure influence
is strongest. Move inward from 0.50 toward 0.35 for more influence at
middle saturations. Move outward toward 1.00 for less. Bend alone has no
effect at zero Exposure.

**Half-Influence Saturation** sets the half point `h` of the base curve
before Bend. It ranges from 0.05 to 1.00 and defaults to 0.25. Warp measures
saturation before Spread and Hue Offset. It interpolates Exposure in stops
and Bend radius `r` separately between adjacent input hues, including across
the 330° to 30° seam. The same gain applies to `J_A`, `a` and `b`.

```text
F(x) = S² / (S² + x²)
w    = F(h) + 2(0.50 − r) × 4F(r)(1 − F(r))
gain = 2^(Exposure × w)
```

At `r = 0.50`, the base curve is unchanged. Exact neutrals receive zero
exposure. The weight approaches one at high saturation and reaches one
for chromatic colors at zero lightness. In between, it can exceed one or
become negative. With the default `h` and `S = 0.50`, Bend values of
0.35, 0.50 and 1.00 apply about 106.5%, 80% and 16% of the interpolated
stops. At `S = 1`, Bend 1.00 applies about −5.9%.

Cone Tone requires strictly increasing input levels. The ranges in nits are
0.01–50 for Shadows, 0.1–202.4 for Midtones, and 203.6–10000 for Highlights.
The White landmark is fixed at 203 nits. Remap Fit ranges from −2 to +2.

Adaptation uses its own **Half-Influence Saturation** setting. At signed
achromatic lightness `J_A`, let `R = h |J_A|` and let `T` be the interpolated
a/b tint target. An opponent vector `p` receives the displacement `W T` with
`W = (R² + 1.25 |T|²) / (R² + |T|² + |p + T/2|²)`. Neutral moves exactly
to the target and `−T` moves exactly to neutral. As the tint approaches zero,
its weight approaches `R² / (R² + C²)`, the complement of Warp Exposure’s
base weight at the same slider value with Bend reset. Both reach half influence at `C / |J_A| = h`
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

## XYZ Output

XYZ Output converts physical cone responses to linear XYZ D65. **Output
Gamut** selects the RGB cube and its J–C boundary atlas. **Limit to Gamut**
defaults on. The selected boundary is a separate **[0,1024]³** RGB cube.
ACEScg AP1 (default) uses Bradford adaptation from D65 to ACES white. Rec.2020
and Rec.709 use D65 directly. Nonpositive lightness maps to black. Lightness
at or above cube white maps to cube white. Between these endpoints, output
preserves J and hue while it maps chroma against the local atlas capacity.
Turning **Limit to Gamut** off bypasses both compression and clipping and
preserves signed colors.

The six hue controls are **Magenta Threshold** and **Magenta Limit**,
**Yellow Threshold** and **Yellow Limit**, and **Cyan Threshold** and **Cyan
Limit**. Their influence follows the selected gamut's RGB boundary. At each J
and hue, the boundary's red, green and blue deficits determine normalized
weights for cyan, magenta and yellow, respectively. Each deficit is divided
by the largest deficit, raised to the fourth power, then normalized. A tie
between two largest deficits gives those controls equal weight. The weights
are nonnegative and sum to one, so their blend stays within the slider values
and cannot overshoot them.

Each **Threshold** defaults to 0.80 and marks where compression starts as a
fraction of local boundary chroma. Each **Limit** defaults to 1.00. At 1.00,
the existing hard boundary limiter is retained. Raising a Limit enables the
shoulder. The blended Limit is the finite input reach, measured in multiples
of boundary chroma, that maps to the boundary. For example, 1.25 maps 125%
of local boundary chroma to the boundary. Inputs beyond the reach clip there.
The shared **Roll-off** defaults to 1.20 and shapes the transition from
Threshold to Limit using the [ACES 1.3 parametric shoulder](https://docs.acescentral.com/rgc/specification/).
If `x` is input chroma divided by local boundary capacity, `t` is the blended
Threshold, `l` is the blended Limit and `p` is Roll-off, then within the
shoulder the output ratio is

```text
w = 1 − t
k = 1 − (w / (l − t))^p
f(x) = t + (x − t) / (1 + k ((x − t) / w)^p)^(1/p)
```

Below `t`, chroma is unchanged. At and beyond `l`, the output reaches the
boundary and clips there. The expression maps `t` to itself and `l` exactly
to one boundary capacity.

This ACES-inspired adaptation uses the J–C atlas to measure capacity and
derive the secondary-hue controls. It preserves J and hue, and the existing
RGB face correction keeps the mapped color inside the selected cube. The
ACES reference performs channel-wise compression, which can change hue and
lightness. Here compression and clipping form one horizontal J–C mapping.

With gamut limiting on, **Inverse** accepts only colors strictly inside the
RGB cube, above black and below cube white. Chromatic colors must also lie
below the atlas boundary after RGB face correction. A small float32 safety
margin rejects colors too close to that boundary to distinguish from clipped
colors. Interior colors compressed before their Limit remain invertible.
Colors clipped at the boundary have no unique inverse and produce magenta,
as do invalid cone data and uncertifiable Warp sectors.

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
