# Perceptual Grade for DaVinci Resolve

Grade **scene-linear XYZ D65 in a single DCTL node**. The A02 model uses
203 nits for reference white (Y = 1) and one fixed 1,000-nit landmark for
Tone and Toning. It accepts negative and HDR values. The node always returns
linear XYZ D65. Apply any display rendering, including ACES 2.0, separately.

## Install and use

1. Install one file from the release ZIP. Use `en/Perceptual-Grade.dctl`
   for English or `zh-Hans/Perceptual-Grade-zh-HANS.dctl` for Simplified Chinese.
   For existing projects that use the earlier seven-node grade, keep their
   original files installed. Those settings have no automatic conversion.
2. In Resolve, open **Project Settings → Color Management → Lookup Tables**,
   open the LUT folder, copy the selected file there and choose **Update Lists**.
3. Add a DCTL effect on a single Color page node and select Perceptual Grade.
   For RGB or log material, use a Color Space Transform to **CIE XYZ** with
   **Linear** gamma and D65 white before the node. Convert back to the working
   space after it. Disable tone and gamut mapping on both conversions.
4. Start in **Open Forward**. At reset, the grade passes every finite input
   through unchanged. Use the Mode selector to change how the node finishes.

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

## Controls

There are 62 floating-point sliders, four numeric Output fields, one mode
selector, and plot and placement selectors. The panel groups global controls
first.
Internally, the order is Linear → Warp Hue and Density → Tone with Color
Follows Contrast → Black Level → Toning → Saturation → Chroma Compression → Warp Exposure
→ Output. The grade enters the signed modCAM16 chart once and leaves it
after Warp Exposure. The product DCTL uses the original direct CAT16
calculation, including its near-neutral fallback. The generated normalized
matrix conversion is retained as a benchmark-only variant.

### Plot selector

**Plot** defaults to Off. Choose **Tone Curve** or **Warp Diagram** to replace
part of the DCTL output with an opaque plot. **Plot Placement** defaults to Top
Right and also offers Top Left, Bottom Left, Bottom Right, and Full Screen.
Corner plots use a square graph about 30% of the frame width. Full Screen fills
the output with a larger centered chart.

### Tone Curve

The orange line shows the forward Tone spline before Black Level and Toning
in every processing mode. The horizontal axis shows input H–K lightness and
the vertical axis shows output, both normalized to reference white (1.0).
The dashed diagonal marks an unchanged value. Circles mark Shadows, Midtones
and Highlights. A square marks fixed White. An empty circle at the right edge
means the input highlight lies beyond the graph. The separate Black Level
marker moves horizontally as you adjust lift. The bar above the graph marks
the SDR and HDR ranges.

### Warp Diagram

The circular diagram shows the six Hue and Density anchors and their six
midpoints. Angle represents the destination hue. Radius represents Density
on the compressed modCAM16 saturation scale. The +a axis points up and +b
points left. Gray corner marks and the ring show the fixed reference
positions. Gray spokes lead to the adjusted anchors. White circles mark the
anchors and orange diamonds mark the midpoints. Orange segments connect the
handles. The legend identifies each marker shape.
The actual hue mapping between knots uses the monotone rational-quadratic
spline, and density is linear on each side of each midpoint. Warp Exposure
and Neutral Protection affect exposure separately and do not move the handles.

The chart replaces output pixels. It therefore appears in renders and affects
downstream nodes while enabled. Set Plot to Off before delivering the graded
image. Chart text is English in both interface editions.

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
  destinations by up to ±90% of their half-gap.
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

## Diagnostics

A magenta pattern identifies an invalid grade or an unreachable inverse.
The center label identifies the controls to check.

An invalid Warp setting opens the full-screen Warp Diagram. An invalid Tone,
Black Level or Toning setting opens the full-screen Tone Curve. These warning
pages override Plot and Plot Placement until the settings are valid. Finite
values use their entered values, with knots beyond the chart shown at its edge
and crossed Tone source knots left in their entered order. Non-finite values
use safe positions so the diagram remains visible. A red
highlight identifies rejected handles or curve segments, and the existing
magenta frame and center label remain visible. Controls without a plotted
handle are named in the chart.

| Label | What to check |
|---|---|
| HUE | Keep destination hues in order with at least 0.0001° between neighbors. Check Warp ranges. |
| TONE | Keep the source nits strictly increasing and check Tone, Black Level and Toning ranges. |
| SLOPE | Reduce the absolute slope or the knee. Their product using the decoded knee must be at most 0.90. |
| LIMIT | Check the three thresholds and shared limit in a limited mode. |
| INVERSE | Check for a singular Linear matrix or chroma beyond the inverse shoulder. |
| ERROR | Check for nonfinite input, invalid controls or numerical overflow. |

## Build and verify

Run these commands from the repository root.

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:{dctl,release_archive,quality_report} --show-output
buck2 test --remote-only //products/perceptual-grade-dctl/tests:{interface,numerical,portability,quality_report}
```

The `:dctl[en]` and `:dctl[zh_HANS]` subtargets each contain one standalone
file. Generation and playback require no JAX or private grades. Numerical
tests and the quality report compare the compiled float32 transform with
live FP64 JAX evaluations of the fitter’s `A02_1000` on synthetic colors.
For the FP32 DCTL, the maximum absolute XYZ error per pixel must stay
within 0.1% of the largest absolute expected channel, with an absolute
floor of 10⁻⁷. The report shows the largest absolute error separately
from the largest ratio of error to that pixel's limit. A ratio of 100%
is exactly at the limit.

The report also runs the FP64 model forward and backward in AP1 on the
same synthetic colors. Its limit is 2 × 10⁻⁸ on `abs(recovered − input) /
(1 + abs(input))` per channel. See the [fit study](../../libraries/perceptual-grade-lut-fit/README.md#numerical-soundness)
for the separate checks on all 18 fitted grades.

The portability tests compile both language editions as C++ and OpenCL.
Check the actual interface, emoji rendering and GPU compilation in Resolve.

The DCTL product uses the root [MIT](../../LICENSE-MIT) or
[Apache-2.0](../../LICENSE-APACHE) license, at your option.

## Software GPU benchmark

To measure the DCTL calculation, build `:gpu_benchmark_report` on
Linux x86-64. It uses the pinned Mesa 25.0.7 llvmpipe renderer through
surfaceless EGL. No Blender installation or display server is needed.

```sh
buck2 build --remote-only //products/perceptual-grade-dctl:gpu_benchmark_report \
  --show-output -c dctl_gpu_benchmark.run_id=direct-1
```

Use a new run ID to request fresh samples instead of a cached report. The
generated Markdown and JSON reports compare the product's direct CAT16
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
