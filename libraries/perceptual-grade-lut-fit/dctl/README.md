# Historical Resolve transforms for LUT-fit

These frozen sources reproduce study inputs, including DCTL digests in
the blind review records. The release names and recommendations below
refer to their historical study dates. For the current product, see
[Perceptual Grade for Resolve](../../../products/perceptual-grade-dctl/README.md).

Grade **scene-linear XYZ D65 in a single DCTL node**. This archived release
uses the T17 open Grade and **B22 Original** for Output.
Reference white is 203 nits at Y = 1. The node accepts signed and HDR
values and always returns linear XYZ D65. Apply display rendering such
as ACES 2.0 separately.

## Install and use B22 Original

1. Choose one standalone file from the release ZIP. Use
   `en/Perceptual-Grade.dctl` for English or
   `zh-Hans/Perceptual-Grade-zh-HANS.dctl` for Simplified Chinese.
   Keep earlier files in place for projects using A02, B22 Pivot with
   Shape or B24-C2. Use a separate path for B22 Original to preserve
   the rendering of those projects.
2. In Resolve, open **Project Settings → Color Management → Lookup Tables**,
   open the LUT folder, copy the selected file there and choose **Update Lists**.
3. Add a DCTL effect on a Color page node and select Perceptual Grade.
   For RGB or log material, use a Color Space Transform to **CIE XYZ** with
   **Linear** gamma and D65 white before the node. Convert back to the working
   space after it. Disable tone and gamut mapping on both conversions.
4. Start in **Open Forward**. At reset, the grade passes finite input
   through unchanged. **Open Inverse** reverses the open Grade with
   matching, invertible settings. Both open modes ignore Output.
5. To compress for a specific gamut, select **Forward ACEScg AP1**,
   **Forward Rec.2020** or **Forward Rec.709** and raise **Compression
   Strength**. Output runs once after Warp Exposure. Only the open Grade
   has an inverse.

### Open Grade

The 60 open sliders cover Linear (9), Tone (5), Black Level (1), Toning
(10), Appearance (4) and Warp (31). The three Output sliders bring the
total to 63. The DCTL uses one Mode selector and two checkboxes.

- **Linear** gives Cyan–Red and Yellow–Blue their own Balance, Spread and
  Heading. A Spread of −100% collapses its axis. Open Inverse requires
  two noncollinear axes with nonzero spread factors.
- **Tone** maps Low Midtones, Midtones and Highlights to approximately
  4.963, 57.280 and 292.012 nits. Each input slider sets the source EV
  relative to its own destination. Keep Low Midtones at least 0.1 J_A
  below Midtones. White stays fixed. Low Midtones Contrast and Midtone
  Contrast independently scale the slope at those knots.
- **Shadow Saturation** and **Highlight Saturation** act independently.
  Toning, regional saturation and Black Level use their own fitted landmarks.
- **Tone Curve Overlay** draws a thin white curve over the full frame.
  Both axes use uniform J_A steps from 0 to 1,000 equivalent nits.
  It shows Tone alone in the selected direction. It defaults to off.
  Disable it before rendering a clean image.

### B22 Output

To try it on a saturated image, choose **Forward Rec.709**, set Strength
to 0.72 and Knee to 0.55. For a firmer shoulder, raise Knee and lower
Strength. For a softer result, lower Knee and raise Strength. Then try
Density at +0.35 and −0.35. Leave **Clip Negative** off to see the signed
results before any downstream clipping.

| Output slider | Default | Range and effect |
|---|---:|---|
| Compression Strength | 0 | 0 to 1. Blend from the input chroma to the compressed chroma. Zero bypasses compression. |
| Compression Knee | 0.65 | 0 to 0.99999. Start compression at this fraction of the gamut boundary along the density ray. |
| Compression Density | 0 | −0.613 to +1. Positive values darken compressed colors with positive lightness. Negative values brighten them. Zero preserves signed lightness. |

B22 uses the same compression curve for both signs of `J_A`. It estimates
the selected gamut's chroma capacity at the current hue and `|J_A|`,
without a peak ceiling. Density determines where the path crosses that
boundary and how the magnitude of lightness changes along it. The sign
of `J_A` is preserved. At zero Density only one capacity lookup is needed.
For other values the DCTL interpolates along a 64-interval grid.

The fixed shoulder uses the previous Shape 0 curve. It leaves chroma
below Knee unchanged. Above Knee, measure excess chroma in units of the
remaining span to the boundary. Full Strength maps this value `x` to
`x / (1 + √x)²`. An input at the boundary keeps one quarter of that span,
or 73.75% of total boundary chroma at the default Knee. Partial Strength
can leave colors outside the gamut. The boundary is approximate even at
full Strength. See the [blind study](../README.md#b23-results).
**Clip Negative** applies a hard RGB floor after compression, including
when Strength is zero. It defaults to off. Inspect strongly saturated
highlights before enabling clipping.

### Signed lightness and saturated blues

At negative `J_A`, preserving the sign leaves the result outside the
nonnegative RGB gamut, even at full Strength. Clipping or display
rendering can turn saturated blue highlights very dark or black.
The [signed-blue comparison](../README.md#b24--signed-blue)
illustrates this tradeoff. Open Forward and Open Inverse ignore Output,
so changing compression cannot correct a brightness shift caused by
Warp Hue in an open Grade.

## B26 Precision previews

Install one language edition of each layout side by side. Both accept
linear XYZ D65 and use [B22 Original Output](#b22-output). The release
remains B22. Each preview starts with a neutral Grade.

| Layout | Tone Highlights | Toning Highlights | Toning Low Midtones | White Contrast | Float sliders |
|---|---:|---:|---:|---|---:|
| L00 | 287.09 nits | 1,148.34 nits | −4.5 EV | Automatic | 63 |
| L28 | 1,000 nits | 1,000 nits | −4.25 EV | Adjustable | 64 |

EV is relative to 203 nits for the Toning landmarks. **Input Highlights EV**
is relative to each layout’s Tone Highlights destination. For example,
+1 EV maps 574.17 nits to 287.09 in L00 and 2,000 nits to 1,000 in L28.
Both curves extend beyond the last anchor.

To isolate **White Contrast**, start with L28 at reset, enable **Tone
Curve Overlay** and try −1 and +1. The slope at 203 nits halves or doubles.
Increasing the slope darkens tones just below white and brightens tones
just above it. White stays fixed and the slope beyond Highlights stays
unchanged. Zero restores the automatic tangent for L28’s own anchors.

Build both English and Simplified Chinese editions together, or use
`:b26_l00_dctl` and `:b26_l28_dctl` with `[en]` or `[zh_HANS]` for one file.

```sh
buck2 build --remote-only --out buck-out/b26-dctl //libraries/perceptual-grade-lut-fit/dctl:b26_previews
buck2 test --remote-only //libraries/perceptual-grade-lut-fit/dctl/tests:{b26_l00,b26_l28}
```

## Historical DCTLs

The experimental B24-C2 Positive RGB Split remains available separately
as `:b24_dctl` and `:b24_archive[zip]`. Its filenames include `-T17-B24`.
It compresses positive RGB and fades the negative remainder as Strength
increases. At zero Density it preserves HK brightness of the positive
signal, which can make dark blues brighter.


The following builds reproduce earlier designs for comparison. The B16,
B17 and B18 previews share the T17 open controls. Their Output stages
differ from B22. The Blender extension still uses A02.

## B18-T17 preview

Install `Perceptual-Grade-T17-B18.dctl` or
`Perceptual-Grade-T17-B18-zh-HANS.dctl` in Resolve's LUT folder and
choose **Update Lists**. Each file stands alone. The 60 open Grade
sliders, XYZ D65 workflow and Tone Curve Overlay are the same as in
[B17](#b17-t17-preview). The four Output sliders bring the total to 64.

To compare the curves, use a saturated image, choose **Forward ACEScg AP1**
under **Mode**, and set **Compression Strength** to 0.72, **Compression Knee**
to 0.55 and **Compression Shape** to +0.75. Start with **Compression Density**
at zero, then try +0.45 to darken compressed colors. Switch **Compression
Model** to compare without moving any sliders. The same controls work in
Forward Rec.2020 and Forward Rec.709. Both open modes ignore Output.

| Compression Model | Effect |
|---|---|
| B16 Original | Uses the original half-power curve. Ignores Shape. |
| Power | Raising Shape preserves more chroma everywhere above the knee. |
| Pivot | Raising Shape preserves more chroma inside the gamut and less outside. The response at 100% input stays fixed. |
| Tail | Raising Shape preserves more chroma outside the gamut. Inputs through 100% stay on the original curve. |
| Full Strength | Uses B16 Original at Strength 1 with the current Knee and Density. |
| Bypass | Skips compression and its lightness adjustment. The Grade and optional Clip Negative still apply. |

Strength ranges from 0 to 1 and defaults to 0. Knee ranges from 0 to
0.99999 and defaults to 0.65. Shape and Density range from −1 to +1
and default to zero. At Shape zero the first four models agree. All use
Original Lightness, so Density responds to the chroma removed after
blending. At partial Strength, colors can remain outside the selected
gamut. **Clip Negative** defaults to off and acts independently at the end.
Leave it off to compare the signed outputs before downstream ACES rendering.

```sh
buck2 build --remote-only --show-output '//libraries/perceptual-grade-lut-fit/dctl:b18_dctl[en]' '//libraries/perceptual-grade-lut-fit/dctl:b18_dctl[zh_HANS]'
buck2 test --remote-only //libraries/perceptual-grade-lut-fit/dctl/tests:b18
```

## B16-T17 preview

`Perceptual-Grade-T17-Density.dctl` and its Simplified Chinese counterpart
use the original B16 compression calculation with the same open Grade as
[B17](#b17-t17-preview). The three Output sliders are **Compression Strength**,
**Compression Knee** and **Compression Density**. Choose **Original Lightness**
or **Shared Path** for the Density response. **Clip Negative** works independently.

```sh
buck2 build --remote-only --show-output '//libraries/perceptual-grade-lut-fit/dctl:b16_dctl[en]' '//libraries/perceptual-grade-lut-fit/dctl:b16_dctl[zh_HANS]'
```

## B17-T17 preview

Install **one** standalone file, either `Perceptual-Grade-T17-Shoulder.dctl` or
`Perceptual-Grade-T17-Shoulder-zh-HANS.dctl`. The preview can coexist with A02
and previous T17 previews. Use the same linear XYZ D65 workflow described
below, with 203 nits at Y = 1.

The **Mode** selector chooses how T17 processes the grade. T17 uses **64 float
sliders**. The open Grade uses 60 and Output uses 4. Linear uses
9, Tone 5, Black Level 1, Toning 10, Appearance 4 and Warp 31. Both Open modes ignore Output.
With matching settings, Open Inverse reverses Open Forward.

- **Tone** maps Low Midtones, Midtones and Highlights to approximately
  4.963, 57.280 and 292.012 nits. Each input slider sets the source EV
  relative to its own destination. Keep Low Midtones at least 0.1 J_A
  below Midtones. White stays fixed. Low Midtones Contrast and Midtone
  Contrast independently scale the slope at those knots.
- **Tone Curve Overlay** draws a thin white line over the full frame.
  Both axes are spaced uniformly in J_A from 0 to 1,000 equivalent nits.
  It shows the Tone stage alone and follows the direction of the selected
  mode. It defaults to off. Turn it off before rendering a clean image.
- **Linear** gives Cyan–Red and Yellow–Blue their own Balance, Spread
  and Heading sliders. Each Heading rotates its axis by up to ±180°.
  Spread ranges from −100% to +150%. A spread of −100% collapses that
  axis. Open Inverse requires noncollinear axes. To reproduce an earlier
  T17 fit, set Cyan–Red Heading to `Rotation + Separation Offset / 2`
  and Yellow–Blue Heading to `Rotation − Separation Offset / 2`.
- **Shadow Saturation** and **Highlight Saturation** act independently.
  Toning, regional saturation and Black Level use their own fitted landmarks.
- **Output** runs once after Warp Exposure in the forward AP1, Rec.2020
  and Rec.709 modes. It compresses chroma as a fraction of the selected
  gamut, changes lightness, then uses the same fraction of the gamut at
  the new lightness. A brighter color can gain absolute chroma.
- **Density Path** selects the lightness response. **Original Lightness**
  (default) uses T17’s previous response to the amount of chroma removed.
  **Shared Path** uses one slope in log lightness for all colors at the
  selected Density. The paths coincide at zero Density.

### Comparing the shoulders

Choose **Forward ACEScg AP1** and check **Enable Compression**. All four
models start at the same curve, equivalent to B16 at full Strength.
At reset, input chroma at the gamut boundary maps to 73.75% of capacity.
Leave Density at zero to see the shoulder alone, then try +0.65 and
switch between the two Density paths. Switching models keeps the slider
values in place.

| Compression Model | What changes |
|---|---|
| A Knee + Softness | Set the start of compression. Edge Retention adjusts the roundness of the whole shoulder. |
| B Edge + Protection | Set the output at 100% gamut input with Edge Retention. Raise Protection to delay the onset of compression while keeping that output fixed. B covers the same curves as A. |
| C Knee + Edge + Shape | Start from A. Raising Shape preserves more chroma inside the boundary and compresses more outside. The output at 100% input stays fixed. |
| D Knee + Edge + Tail | Start from A. Raising Tail preserves more chroma beyond the boundary. All inputs at or inside the boundary are unaffected by Tail. |

| Output slider | Default | Range and effect |
|---|---:|---|
| Knee / Protection | 0.65 | 0 to 0.99999. A, C and D use the fraction of capacity where compression begins. B maps this slider to the available range of knees. |
| Edge Retention | 0.25 | 0.125 to 0.99. A, C and D retain this fraction of the span above the knee at 100% input. In B this sets the edge target on a scale independent of Protection. |
| Shape / Tail | 0 | −1 to +1. Changes C and D only. |
| Compression Density | 0 | −1 to +1. Positive values darken compressed colors. Negative values brighten them. |

The DCTL embeds the same 38.3 KiB set of boundary curves as LUT-fit.
There is no peak ceiling or per-pixel root search. The curves approximate
where the first RGB channel reaches zero. Every enabled shoulder approaches
that boundary at the resulting lightness. Use **Clip Negative** for a hard
RGB floor. It acts last, even if compression is disabled. Both checkboxes
default to off.

```sh
buck2 build --remote-only --show-output '//libraries/perceptual-grade-lut-fit/dctl:t17_dctl[en]' '//libraries/perceptual-grade-lut-fit/dctl:t17_dctl[zh_HANS]'
buck2 test --remote-only //libraries/perceptual-grade-lut-fit/dctl/tests:t17
```

## Archived A02 release

For existing A02 projects, use the archived target with the same XYZ
workflow as B22. Keep the original A02 files at their existing paths.

```sh
buck2 build --remote-only --show-output //libraries/perceptual-grade-lut-fit/dctl:{a02_dctl,a02_quality_report}
buck2 test --remote-only //libraries/perceptual-grade-lut-fit/dctl/tests:{a02_interface,a02_numerical,a02_portability,a02_quality_report}
```

| Mode | Operation |
|---|---|
| Open Forward | Apply the grade and retain signed XYZ. |
| Open Inverse | Undo an open forward grade with matching controls, including Linear. |
| Forward ACEScg AP1 | Limit RGB in AP1 with Bradford adaptation to ACES white. |
| Forward Rec.2020 | Limit RGB in linear Rec.2020 D65. |
| Forward Rec.709 | Limit RGB in linear Rec.709 D65. |

RGB limiting discards information. Only the open grade has an inverse.
The highlight landmark sets a point on the curve. Brighter colors can
extend beyond it.

## A02 controls

The A02 panel has one **Mode** selector, 62 floating-point sliders and
four numeric Output fields. It groups global controls first.

Internally, the order is Linear → Warp Hue and Density → Tone with Color
Follows Contrast → Black Level → Toning → Saturation → Chroma Compression → Warp Exposure
→ Output. The grade enters the signed modCAM16 chart once and leaves it
after Warp Exposure. The A02 DCTL uses the original direct CAT16
calculation, including its near-neutral fallback. The generated normalized
matrix conversion is retained as a benchmark-only variant.

### Linear

**Global Exposure** is in stops. **Source White x/y** sets the white that
CAT16 adapts to D65. Infeasible chromaticities project to the nearest
admissible white. Balance, Spread and Heading act on the Cyan–Red and
Yellow–Blue axes of the Linear matrix. A spread of −100% collapses an
axis and prevents inversion.

### Tone and Black Level

Each input slider is an EV offset from its own fixed destination.
The source in nits is `destination × 2^EV`. For example, **Input Midtones EV**
at +1 maps 101.5 nits to 50.75 nits, darkening that region.

| Landmark | Destination in nits | Source range in nits |
|---|---:|---:|
| Shadows | 0.1982421875 | 0.01–50 |
| Midtones | 50.75 | 0.1–202.4 |
| White | 203 | Fixed |
| Highlights | 1,000 | 203.6–10,000 |

The exact rational quadratic spline maps H–K brightness
`sqrt(J_A² + 66 C)` and has a linear highlight extension. **Tone Tangent**
adjusts the interior slopes where adjacent intervals differ. **Shadow Contrast**
adjusts the first interior slope. **Color Follows Contrast** couples saturation
to the squared local log slope while preserving the mapped brightness.

**Black Level** raises black by up to 39.92019 Jₐ. The lift fades out at
the midtone destination, 58.38229 Jₐ. The curve retains a minimum slope
of 0.1 and supports signed inputs.

### Toning and saturation

Adjust the a/b pair at Shadows (−7 EV), Low Midtones (−3.5 EV),
Midtones (−2 EV), White (203 nits) and Highlights (1,000 nits). EVs here
use reference white. Toning fades in smoothly from black, interpolates
in cone opponent coordinates at absolute Jₐ and extends the last interval
linearly beyond Highlights.

**Saturation Contrast** pivots at compressed saturation 0.50. **Saturation**
then scales chroma in stops. **Chroma Compression Strength** uses A02’s
square-root scale from 0 to √8. Zero disables compression. Above
**Saturation Knee**, a chroma excess `x` maps to
`x / (1 + Strength × sqrt(x / 100))²`. **Compression Slope** sets the change
in absolute lightness. The effect fades below 80 Jₐ.

### Warp

| Color | Input hue | Following midpoint |
|---|---:|---|
| 🟥 Red | 30° | Red–Yellow |
| 🟨 Yellow | 90° | Yellow–Green |
| 🟩 Green | 150° | Green–Cyan |
| 🧊 Cyan | 210° | Cyan–Blue |
| 🟦 Blue | 270° | Blue–Magenta |
| 🟪 Magenta | 330° | Magenta–Red |

- **Hue** rotates an anchor by up to ±180°. Keep all six destinations in
  circular order. **Midpoint Hue** shifts the transition between two
  destinations by up to ±90% of their half-gap. A monotone rational
  quadratic spline interpolates hue between the anchors and midpoints.
- **Density** adjusts chroma gain by −95% to +150% while retaining H–K
  brightness. **Midpoint Density** trims the geometric mean of neighboring
  gains by ±1 stop. Gain interpolates linearly between these twelve knots.
- **Exposure** interpolates ±1 stop on the final hue. **Neutral Protection**
  sets the raw saturation `C / |J_A|` at which half the interpolated stops
  apply. The default is 0.25. Neutrals receive zero Warp Exposure.

### Output

The four numeric entries affect only the three limited forward modes.
Cyan, Magenta and Yellow Threshold control the red, green and blue channels
respectively. Each threshold ranges from 0 to 1 and defaults to 0.8.
**Shared Limit** ranges from 1 to 2 and defaults to 1.

For example, enter 1.25 for Shared Limit. With Cyan Threshold at 0.8 the
two quadratic segments start lifting red below 20% of the brightest
channel. Red reaches zero at −25% of that peak. A limit or threshold of 1
gives hard clipping. The limiter preserves the positive peak without an
upper cap. All-nonpositive RGB maps to black.

## Troubleshooting magenta output

In both A02 and T17, invalid settings turn the entire frame **solid magenta**.
A nonfinite input, numerical failure or unreachable inverse turns the affected
pixels magenta. The DCTL returns linear Rec.709 RGB `(1, 0, 1)` converted to
XYZ D65.

If the whole frame turns magenta, undo the last edit and check the controls
that apply to the selected mode. Both Open modes ignore the Output fields.

| Controls | What to check |
|---|---|
| Warp | Keep the destination hues in circular order with at least 0.0001° between neighbors. |
| Tone | In A02, keep the Shadows input below Midtones. In T17, keep the Low Midtones input at least 0.1 J_A below Midtones. |
| A02 Compression Slope | The absolute slope times the decoded Saturation Knee must be at most 0.90. |
| A02 Output | Keep all three thresholds between 0 and 1 and Shared Limit between 1 and 2. |
| T17 Output | Check the [B22](#b22-output) ranges or the ranges for the installed preview. |
| Open Inverse | Use the same settings as Open Forward. Check that the Linear matrix is invertible. In A02, input chroma must also be within the range of the forward compression curve. |

## Build and verify

Run these commands from the repository root.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit/dctl:{dctl,release_archive,quality_report} --show-output
buck2 test --remote-only //libraries/perceptual-grade-lut-fit/dctl/tests:{interface,numerical,portability,quality_report}
```

The `:dctl[en]` and `:dctl[zh_HANS]` subtargets each contain one standalone
file. Buck2 supplies the dependencies for generating the cone table.
The installed files require no JAX or private grades. Numerical tests
and the quality report compare the compiled float32 transform with
live FP64 JAX evaluations of the fitter’s `B22-T17-half-power-shared-ray` on
synthetic colors.
For the FP32 DCTL, the maximum absolute XYZ error per pixel must stay
within 0.1% of the largest absolute expected channel, with an absolute
floor of 10⁻⁷. The report shows the largest absolute error separately
from the largest ratio of error to that pixel's limit. A ratio of 100%
is exactly at the limit.

The numerical tests probe signed and HDR colors across all three output
gamuts, including both Density limits. They compare the full transform
and the isolated Output stage with the matching FP64 model. Where signed
XYZ nearly cancels a CAT16 cone response, the DCTL recomputes that dot
product with compensated arithmetic.

The report also runs the FP64 model forward and backward in AP1 on the
same synthetic colors. Its limit is 2 × 10⁻⁸ on `abs(recovered − input) /
(1 + abs(input))` per channel. These checks use a synthetic grade and
are independent of the photographic weights for [new fits](../README.md).

The portability tests compile both language editions as C++ and OpenCL.
Check the actual interface, emoji rendering and GPU compilation in Resolve.

The DCTL product uses the root [MIT](../../../LICENSE-MIT) or
[Apache-2.0](../../../LICENSE-APACHE) license, at your option.

## Archived A02 software GPU benchmark

To measure the DCTL calculation, build `:gpu_benchmark_report` on
Linux x86-64. It uses the pinned Mesa 25.0.7 llvmpipe renderer through
surfaceless EGL. No Blender installation or display server is needed.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit/dctl:gpu_benchmark_report \
  --show-output -c dctl_gpu_benchmark.run_id=direct-1
```

Use a new run ID to request fresh samples instead of a cached report. The
generated Markdown and JSON reports compare A02's direct CAT16
calculation with the matrix chart variant. They include separate chart entry
and exit measurements, a fused round trip, and the complete generated DCTL
transform at 6024 × 4024 with Input Midtones EV at +1 and other controls at
their defaults.
The input is a synthetic scene-linear Rec.709 gradient converted to XYZ D65.
The numerical DCTL body is adapted to GLSL for this run, so the report measures
its grading work on llvmpipe rather than execution inside Resolve. Representative
outputs are checked against the A02 reference before the build succeeds.
llvmpipe uses the worker's CPU, so these timings characterize that software
renderer and do not predict Resolve performance on a hardware GPU.
