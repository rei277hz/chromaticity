# Perceptual Grade for DaVinci Resolve

Use **PG 0.1.3** in a single Resolve DCTL node. This is the grading model
in product version **0.2.0**. The node accepts signed scene-linear XYZ D65
and HDR values, with 203-nit reference white at Y = 1, and returns linear
XYZ D65. Apply any display transform separately.

## Installation

1. Install one standalone file from the release ZIP, either
   `en/Perceptual-Grade.dctl` or `zh-Hans/Perceptual-Grade-zh-HANS.dctl`.
   For projects that depend on an older transform, leave that file in
   place and install this release at a new path.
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

## Open Grade

The 60 open sliders cover Linear (9), Tone (5), Black Level (1), Toning
(10), Appearance (4) and Warp (31). The three Output sliders bring the
total to 63. Mode, Clip Negative and Tone Curve Overlay use separate
controls.

The processing order is Linear → Warp Hue and Density → Tone → regional
saturation → Black Level → Toning → global saturation → Warp Exposure.
Open Inverse reverses the order and undoes each operation.

After Linear, the grade works in a signed extension of the ACES 2 JMh
model. Lightness J is 100 at reference white. Colorfulness M and hue h
are stored as the pair M cos h, M sin h. The cone response continues
smoothly past its half-response point so HDR edits have an algebraic
inverse. The ACES display transform is separate.

### Linear

**Global Exposure** is in stops. **Source White x/y** sets the white that
CAT16 adapts to D65. Infeasible chromaticities project to the nearest
admissible white.

The Cyan–Red and Yellow–Blue axes use the Rec.709 **75% red and blue
bars** as references. Decoding each bar to linear RGB changes its
intensity. Normalizing to unit luminance gives the corresponding primary.
Each axis leaves D65 and the other bar fixed.

- **Balance** at +1 stop halves the reference bar's luminance.
- **Spread** changes the bar's distance from neutral by a percentage.
- **Heading** rotates the bar in degrees, positive counterclockwise.

Spread and Heading preserve XYZ luminance and act in the linear Rec.709
Cb/Cr plane. A vectorscope that measures encoded video can show different
angles and distances after an edit. A spread of −100% collapses an axis.
The grade loses its inverse if either axis collapses or the two axes
become collinear.

### Tone and Black Level

The sliders follow the curve from dark to light. Black Level and Toe Lift EV
come first, then Input Midtones EV, Midtone Contrast, White Contrast and
Input Highlights EV.

Tone maps the magnitude of J along each signed color ray with a
monotone rational quadratic spline. Its linear tail starts at
Highlights. At J = 0 the initial slope scales M.

**Toe Lift EV** raises the darkest tones while keeping black, Midtones
and everything above Midtones fixed. At +1 EV it halves the input
luminance mapped to the Toe destination. The low tangent follows
automatically. **Input Midtones EV** and **Input Highlights EV** move
their inputs in the other direction. For example, Input Highlights EV
at +1 maps 2,000 nits to 1,000.

| Landmark | Destination | Source range | Slope control |
|---|---:|---:|---|
| Toe | 12.5 stops below White | 0.00125–50 nits | Automatic |
| Midtones | 36.54 nits (18% grey) | 0.1–202.4 nits | Midtone Contrast |
| White | 203 nits | Fixed | White Contrast |
| Highlights | 1,000 nits | 203.6–10,000 nits | Automatic |

Each Contrast slider multiplies its automatic slope by two per stop,
without moving the knot. For example, White Contrast at +1 darkens tones
just below White and brightens tones just above White. At zero, White
uses the geometric mean of the slopes of its two neighboring intervals.

**Tone Curve Overlay** draws Tone and Black Level in the selected
direction. Both axes cover 0 to 1,000 equivalent nits in equal J steps. Disable
the overlay before rendering a clean image.

**Black Level** sets the floor after Tone. As the lift rises from zero
to its maximum of approximately 30.77 J, the magnitude of J where the
effect fades to zero increases linearly from 35 to 45. The minimum
slope of the Black Level stage is 0.1.

### Toning and Appearance

**Shadow Saturation · stops** and **Highlight Saturation · stops** each
adjust colorfulness M by up to ±2 stops while preserving J and hue.
Where the effect is strongest, +1 doubles M and −1 halves it. The
adjustment fades smoothly to zero toward the midtones. A signed color
with J = 0 and nonzero M receives the full shadow adjustment. Neutrals
remain neutral. These controls act before Black Level, Toning and
global saturation.

Toning adds an a/b pair at Shadows (−9.5 EV), Low Midtones (−5.25 EV),
Midtones (−2 EV), White (203 nits) and Highlights (1,000 nits). The EV
positions are relative to reference white. Toning fades to neutral at
black and extends the last interval above Highlights.

PG 0.1.3 moves the peak of the Shadows tint to 0.280 nits. When reusing
earlier settings, check the tint below Low Midtones. Both Shadows and
Low Midtones contribute differently there.

**Saturation Contrast** uses the fixed raw pivot `M / |J| = 0.54`. Raising
contrast above 1 increases saturation above the pivot and decreases it below.
**Saturation** then scales chroma in stops.

### Warp

Color badges identify the Hue, Density and Exposure controls of each
anchor. Midpoint sliders name both neighboring hues.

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
- **Density** adjusts saturation by −95% to +150% while preserving
  `J² + 50 M`. Raising Density on a positive-lightness color increases M
  and lowers J. Pure hue edits keep J fixed. At J = 0, M stays fixed.
  This compensation applies only to Warp.
  **Midpoint Density** trims the geometric mean of neighboring gains by
  ±1 stop. The two linear halves in each sector share a single midpoint
  to avoid rounding errors when switching halves.
- **Exposure** interpolates ±2 stops on the final hue. **Exposure · Protect Gray**
  sets the raw saturation `M / |J|` at which half the interpolated stops
  apply. The default is 0.25. Neutrals receive zero Warp Exposure. This
  slider leaves Hue and Density unchanged.

## Output

To try it on a saturated image, choose **Forward Rec.709**, set Strength
to 0.72 and Knee to 0.55. For a firmer shoulder, raise Knee and lower
Strength. For a softer result, lower Knee and raise Strength. Then try
Density at +0.35 and −0.35. Leave **Clip Negative** off to see the signed
results before any downstream clipping.

| Output slider | Default | Range and effect |
|---|---:|---|
| Compression Strength | 0 | 0 to 1. Blend between the input and compressed relative chroma. Zero bypasses compression. |
| Compression Knee | 0.65 | 0 to 0.99999. Start compression at this fraction of the incoming gamut capacity. |
| Compression Density | 0 | −0.6 to +1. Positive values darken compressed colors with positive lightness. Negative values brighten them. Zero preserves signed lightness. |

**Relative Chroma** is the fraction of the selected gamut's estimated
chroma capacity at the current hue and `|J|`. Output uses the same
curve for both signs of `J` without a peak ceiling.

The fixed shoulder leaves chroma below Knee unchanged. Above Knee,
measure excess chroma in units of the
remaining span to the boundary. Full Strength maps this value `x` to
`x / (1 + √x)²`. An input at the boundary keeps one quarter of that span,
or 73.75% of total boundary chroma at the default Knee. Partial Strength
can leave colors outside the gamut. The boundary is approximate even at
full Strength.

With Density and Knee held fixed, raising Strength cannot increase
relative or absolute chroma before clipping in the current capacity
table model. The −0.6 limit keeps brightening from offsetting the
chroma reduction. Float32 rounding can affect very small changes.

Moving Density itself changes the magnitude of `J` while preserving its
sign, the knee and the compressed relative chroma. Lowering Density can
therefore increase absolute chroma. The DCTL looks up capacity once at the input
lightness. When Density moves a compressed color, a second lookup at the
new lightness converts its relative chroma back to absolute chroma.
At zero capacity, Strength scales chroma toward zero and leaves lightness
unchanged.

**Clip Negative** applies a hard RGB floor after compression, including
when Strength is zero. It defaults to off. Inspect strongly saturated
highlights before enabling clipping.

### Signed lightness and saturated blues

At negative `J`, preserving the sign leaves the result outside the
nonnegative RGB gamut, even at full Strength. Clipping or display
rendering can turn saturated blue highlights very dark or black.
Open Forward and Open Inverse ignore Output,
so changing compression cannot correct a brightness shift caused by
Warp Hue in an open Grade.

## Troubleshooting

Invalid settings turn the entire frame **solid magenta**. A nonfinite
input or numerical failure turns the affected pixels magenta. The DCTL
returns linear Rec.709 RGB `(1, 0, 1)` converted to XYZ D65.

If the whole frame turns magenta, undo the last edit. Keep destination
hues in circular order with at least 0.0001° between neighbors. Keep
the Toe input at least 0.1 J below Midtones. Increase Toe Lift if its
input is too high. In Open Inverse,
the two Linear axes must be noncollinear and have nonzero spread factors.

## Build and verify

Run these commands from the repository root.

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:{dctl,release_archive,quality_report} --show-output
buck2 test --remote-only //products/perceptual-grade-dctl/tests:{interface,numerical,portability,quality_report}
```

The `:dctl[en]` and `:dctl[zh_HANS]` subtargets each contain one standalone
file. Buck2 validates and embeds the shared frozen capacity table.
The installed files require no JAX or private grades. Numerical tests
and the quality report compare the compiled float32 transform with
live FP64 JAX evaluations of the fitter’s PG 0.1.3 model on synthetic colors.

For the FP32 DCTL, the maximum absolute XYZ error per pixel must stay
within 0.1% of the largest absolute expected channel, with an absolute
floor of 10⁻⁷. The report shows the largest absolute error separately
from the largest ratio of error to that pixel's limit. A ratio of 100%
is exactly at the limit.

The numerical tests probe signed and HDR colors across all three output
gamuts, including both Density limits. They compare the full transform
and the isolated Output stage with the matching FP64 model. Where signed
XYZ nearly cancels a JMh cone response, the DCTL recomputes that dot
product with compensated arithmetic. A stored FP32 color near a zero
cone response can still lose enough precision to produce a large
inverse error. The synthetic checks cannot guarantee recovery for
every signed color.

The report also runs the FP64 model forward and backward in AP1 on the
same synthetic colors. Its limit is 2 × 10⁻⁸ on `abs(recovered − input) /
(1 + abs(input))` per channel. These checks use a synthetic grade and
are independent of the photographic weights for [new fits](../../libraries/perceptual-grade-lut-fit/README.md).

The portability tests compile both language editions as C++ and OpenCL.
Check the actual interface, emoji rendering and GPU compilation in Resolve.

The DCTL product uses the root [MIT](../../LICENSE-MIT) or
[Apache-2.0](../../LICENSE-APACHE) license, at your option.
