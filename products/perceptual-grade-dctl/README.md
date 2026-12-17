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
| `Perceptual-Grade-6-XYZ-Output-Slope-Chroma-Rational.dctl` | Signed slope with shadow and highlight transitions |
| `Perceptual-Grade-6-XYZ-Output-Focus-Chroma-Rational.dctl` | Hue-dependent slope from the selected gamut's unit-cube cusp and six adjustable offsets |
| `Perceptual-Grade-6-XYZ-Output-Direct-Focus-Chroma-Rational.dctl` | Hue-dependent slope from six absolute focus lightnesses |
| `Perceptual-Grade-6-XYZ-Output-Direct-Focus-Density-Rational.dctl` | Direct Focus with one density control and implicit slope easing |

## Install and use

1. Build both locales. Buck prints the directory containing 20 DCTL files,
   ten English files and ten Simplified Chinese files.

   ```sh
   buck2 build --remote-only //products/perceptual-grade-dctl:dctl --show-output
   ```

2. In Resolve's **Project Settings → Color Management → Lookup Tables**, open
   the LUT folder and install the ten English files or the ten Simplified
   Chinese files with the `-zh-HANS` suffix. Choose **Update Lists**. On the
   Color page, add the DCTL effects on serial nodes in the order shown above.
   Use one Appearance node and choose one of the four Output variants.
   For an existing grade, keep a copy of the previous DCTLs and recheck each
   Output setting. The control layout and high-chroma behavior have changed.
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
   At reset, XYZ Output limits to ACEScg AP1 with zero compression strength.

## Color and export

Use the **Direction** menu on each stage to audition its inverse. To undo the
complete grade, place inverse copies in reverse order: XYZ Output, Appearance,
Adaptation, Tone, then Warp. In inverse mode, XYZ Output takes linear XYZ and
restores cone responses for the preceding node.
Use matching settings and Peak Nits. With gamut limiting enabled, inverse
Output requires a color inside the cube. With limiting off, all four
variants support inversion at zero lightness.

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

## XYZ Output

All variants return linear XYZ D65. Direct Focus Density uses the same
absolute focus handles and rational chroma shoulder as Direct Focus. Density
zero keeps lightness horizontal while chroma compresses. Increasing density
moves lightness toward the interpolated Direct J values.
**Peak Nits** belongs to Tone and Adaptation. Output has no peak setting.

Chroma `C = hypot(a, b)` is nonnegative. All four preserve hue, use
`L = |J_A|`, and restore the sign of `J_A` before limiting. Compression
starts at `C > k L` for **Saturation Knee** `k` (0–2, default 0.4).
**Chroma Compression Strength** `q` ranges from 0 to 4 and defaults to 0,
which bypasses the shoulder. Let `C₀` be the chroma where the path meets
the knee. For positive strength, the available width is `100 / q` chroma
units at every lightness.

```text
Forward    e  = C  − C₀       C′ = C₀ + e  / (1 + q e  / 100)
Inverse    e′ = C′ − C₀       C  = C₀ + e′ / (1 − q e′ / 100)
```

[ACES 2.0 gamut compression](https://docs.acescentral.com/system-components/output-transforms/technical-details/gamut-compression/#compression)
uses a similar rational curve on colorfulness. Given a target boundary
`B` and a larger reach `R` on the path, ACES sets its knee at
`T = B × max(B / R, 0.75)`. The scale `(R − T)(B − T) / (R − B)` maps
the reach to the boundary. Direct Focus and Direct Focus Density keep
`C₀` tied to Saturation Knee and use the same `100 / q` width in every
gamut. For example, at `q = 2`, 50 units of excess chroma compress to 25.

The three existing slope-based paths require the slope magnitude times
Saturation Knee to stay at or below 0.90. An invalid combination produces
magenta even at zero strength and in inverse mode. Direct Focus Density
keeps this bound automatically.

### Slope Chroma Rational

| Control | Range | Default | Effect |
| --- | --- | --- | --- |
| Compression Slope | −1 to +1 | 0 | Sets `ΔL / ΔC` between the transitions. At +0.20, losing 10 chroma lowers `L` by 2. At −0.20 it raises `L` by 2. |
| Shadow Slope Transition | 1 to 1093 | 10 | Below this `L`, the slope flattens toward black. |
| Highlight Slope Transition | 2 to 1094 | 985 | Above this `L`, the slope flattens toward cube white at about 1095. |

Set the shadow transition `A` below the highlight transition `B`. For
slope `m` and cube white `H`, compression keeps `Y(L) − m C` constant.

```text
0 < L < A     Y(L) = A + A (L − A) / L
A ≤ L ≤ B     Y(L) = L
B < L < H     Y(L) = B + (H − B) (L − B) / (H − L)
```

Solve `Y(L₀) − m k L₀ = Y(L) − m C` for the knee and use `C₀ = k L₀`.
The slope depends only on lightness along the path. At black and at or
above cube white, the path is horizontal.

### Focus Chroma Rational

**Output Gamut** selects the cusp even with limiting off. The build samples
the six chromatic edges of the selected linear **[0,1]³** cube. A hue table
stores the corresponding `J_A`, with knots at the exact primary and
secondary hues. Zero adjustment uses that value directly.

* **Focus J %** at 30°, 90°, 150°, 210°, 270° and 330° ranges from −100 to
  +100 in steps of 1. Adjacent settings blend by `t² (3 − 2t)` across each
  60° sector, including the wrap through 0°. The scale gives fine control
  near the cusp. For a cusp of 40, −50% gives about 13.7 and +50% gives
  about 111.8. The endpoints reach black and cube white.
* **Maximum Slope** `S` ranges from 0 to 1 in steps of 0.01, default
  0.40. Zero keeps all paths horizontal.
* **Focus Distance** `D` ranges from 0.25 to 4 in steps of 0.01, default 1.
  Smaller values make the slope approach its maximum closer to the focus.
* **Shadow Slope Transition** and **Highlight Slope Transition** have the
  same ranges and defaults as in Slope. All three use the same `Y(L)`.

Let `u` be the interpolated percentage divided by 100, `F_c` the cusp and
`F` the adjusted focus. The neutral intercept `I` is on the transformed
lightness axis. The path and its knee satisfy

```text
F = H (1 + u) F_c / ((1 + u) F_c + (1 − u) (H − F_c))
m = S (I − Y(F)) / (54 D + |I − Y(F)|)
Y(L) = I + m C
Y(L₀) − m k L₀ = I
C₀ = k L₀
L′ = Y⁻¹(Y(L) + m (C′ − C))
```

Removing chroma raises `L` below focus and lowers it above focus. Steering
continues through unit white (`L = 100`). The path is horizontal at focus,
at black and at or above cube white. Interior paths stay ordered because
`m` is nondecreasing in `I`. Each intersects the knee once because
`Y′(L) − m k ≥ 1 − 0.90 = 0.10`. The DCTL solves both equations
analytically, including in reverse.

**Existing Focus grades** need review. The percentage scale, slope and
highlight behavior have changed. Previous settings can give different
results with compression enabled.

### Direct Focus Chroma Rational

Six **Direct J** sliders set absolute `J_A` from 0 to 100 in steps of 1,
default 50. At 30°, 90°, 150°, 210°, 270° and 330° the selected value is
the focus `F`. Between handles the same periodic smoothstep interpolates
the lightness values directly. The remaining equations, transitions,
Maximum Slope and Focus Distance are shared with Focus. Changing Output
Gamut affects only the optional limiter in this variant.

Steering continues above unit white.

### Direct Focus Density Rational

This variant shares Direct Focus's six absolute Direct J handles, chroma
compression strength, Saturation Knee, gamut limiter and direction. It
replaces Maximum Slope, both transition sliders and Focus Distance with
Focus Density ρ, from 0 to 1, default 0.4.

Density and the selected knee k determine the slope limit.

```text
S = ρ × 0.90 / max(k, 0.90)
```

For k ≤ 0.90, density directly sets the slope limit. For larger knees, the
maximum slope falls so S × k ≤ 0.90 for every allowed setting. Density zero
makes all paths horizontal. Density one selects the largest permitted
slope limit. The path approaches that limit smoothly as the neutral
intercept moves away from focus. Focus Distance stays at 1. The default
density and knee match the default Direct Focus steering.

ACES 2.0 blends the gamut cusp lightness toward middle gray. Its slope
depends on the neutral intercept's distance from black below focus and
from peak white above focus, with extra attenuation in the highlights.
Direct Focus Density uses the six absolute focus handles and fixes the
transitions at 10 and 985. The physical slope `dL/dC` equals `m (L/10)²`
below 10 and `m ((H − L)/(H − 985))²` above 985 up to cube white `H`.
It approaches zero at both endpoints while `m` stays constant on the path.

### Gamut limiting and inverse

**Limit to Gamut** runs last, even at zero compression strength. It defaults
on and uses a separate **[0,1024]³** boundary in the selected gamut. ACEScg
AP1 (default) uses Bradford adaptation from D65 to ACES white. Rec.2020 and
Rec.709 use D65 directly. Nonpositive lightness maps to black. Lightness
at or above cube white maps to cube white. Between these endpoints, the
limiter caps chroma along each hue ray at fixed lightness. Turning off
limiting preserves signed colors.

Inverse reverses the compression shoulder along the same path. With limiting
on, only colors strictly inside the gamut and below the chroma cap have an
unambiguous inverse. Clipping and rounding to the compression asymptote
lose information. For both Direct Focus variants, Lean proves round trips
on signed paths without limiting and on the strict RGB interior with
limiting. Nonzero chroma must stay below the fitted atlas cutoff after RGB
face correction. The proof takes the atlas as an input and leaves the
accuracy of its fitted samples to numerical checks. An invalid inverse
produces magenta, as do invalid cone data, unordered slope transitions
and uncertifiable Warp sectors.

## Offline Output comparison

Build either the single HTML page or a portable ZIP from the repository root.

```sh
buck2 build --remote-only '//products/perceptual-grade-dctl:output_comparison[html]' --show-output
buck2 build --remote-only '//products/perceptual-grade-dctl:output_comparison[zip]' --show-output
buck2 test --remote-only //products/perceptual-grade-dctl/tests:output_comparison
```

Extract the ZIP and open `index.html` in a browser. The page runs offline.
It compares Direct Focus and Direct Focus Density on the physical C–J plane
before gamut limiting.

At **DCTL Reset**, compression is off. Dashed lines show possible paths
through the same input. Select **Matched Compression** to set both knees to
0.4 and strengths to 2. The paths coincide at these settings. Adjust Focus
Density and drag the input across unit white to see the paths diverge.

**Kodak 2383 Direct Fit** starts from the historical rounded Direct Focus
fit. Density matches its knee (0.03), strength (1.31), six Direct J values
and slope limit (0.69). It keeps its own fixed transitions and distance.
This preset does not include an independent fit for Density.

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
