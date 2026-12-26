# Perceptual Grade Gizmo design

For Grade nodes, the Gizmo opens on the Linear vectorscope and has Linear,
Warp, Tone, and Output tabs. Tone contains the Tone Curve and Appearance
Distribution. A Grade Stack opens directly on Output, its only tab.
The sidebar and the Gizmo edit the same A02_1000 controls. The tabs group
related edits. Warp Hue and Density run before Tone, and Warp Exposure
uses the final hue after Toning, Saturation and Compression.

The Tone Curve stays square when resized and plots the prepared rational
quadratic spline in normalized H–K lightness. Circles mark Shadows,
Midtones and Highlights. Drag a circle
horizontally to change the source level in EV relative to its destination.
Midtones is selected initially. The title shows the selected offset.
The square marks the fixed 203-nit White knot.

| Anchor | Destination in nits | Source range in nits |
| --- | ---: | ---: |
| Shadows | 203 / 1,024 | 0.01–50 |
| Midtones | 50.75 | 0.1–202.4 |
| White | 203 | Fixed |
| Highlights | 1,000 | 203.6–10,000 |

Shadows must stay below Midtones. The graph ends at the neutral lightness
of 1,000 nits. Higher source values keep their EV offset and appear at the
right edge. The SDR/HDR bars split at input lightness 1. The histogram
shows alpha-weighted lightness from the final Grade result.

The legend below the plots identifies the ivory controls. Drag them
directly on the diagrams. Hovering over a control turns it orange.
Hovering over any control replaces the legend with its name and value.
The control you grab stays active throughout the drag. Use the sidebar
for numeric entry.

| Target | Gesture |
| --- | --- |
| Empty curve background | Drag right to increase Linear Exposure or left to decrease it. |
| Curve between Shadows and Midtones | Drag up to increase **Shadow Slope** (Shadow Contrast in the sidebar) or down to decrease it. |
| Other curve segments | Drag up to increase **Tangent** or down to decrease it. Tangent has no effect where adjoining slopes are equal. |
| Black disc between two arrows three quarters up the Tone Curve | Drag right to raise **Black Level** or left to lower it. The disc travels from the left edge to a quarter of the way across the plot. |
| Bright sections of the center contour in Appearance Distribution | Drag sideways to adjust **Color Follows Contrast**. Pull right for more saturation at the grabbed lightness or left for less. |

The circles and fixed White square take precedence over the spline, and
the spline takes precedence over the Black Level disc. The orange curve
shows the four landmarks before Black Level and Toning.

Press **R** during a drag to reset the held control and continue from its
reset value. Tone anchors reset toward 0 EV within their ordering bounds.
Release confirms the gesture. Escape or right-click restores its pre-drag
value.

Undo and redo preserve the open stage, position, size, and selected Tone
anchor. The scopes refresh for the restored Grade after recovery. Drag an
edge or corner to resize the panel within the Node Editor. Linear opens with
a 300-logical-pixel square vectorscope and Warp with a 340-pixel square
plot. Tone opens at 580 by 388 logical pixels and Output at 560 by 500.
Each editor remembers the size of each stage while the Gizmo is open.
The panel consumes pointer events within its bounds. Keyboard shortcuts and
drags that began outside the panel still reach Blender.

## Linear vectorscope

Select a Shader or Compositor Grade and toggle **Vectorscope** in the Linear
sidebar. Each plot shows the selected node's final Grade output. Nodes that
share a Grade use its settings and sample their own Color inputs. Cb increases
to the right and Cr increases upward in Rec.709 signal space, with fixed
bounds of -0.65 to +0.65 on both axes. The trace averages the measured
display-encoded RGB, weighted by sample alpha and a one-bin Gaussian. Each
occupied bin's tint is normalized by its largest RGB channel, so the trace
stays visible as exposure drops. A black occupied bin uses neutral gray.
Cb/Cr positions still follow exposure, and empty bins are transparent. A bin
with share `d` of the total plotted mass has logarithmic density
`L = log1p(65535 * d) / log1p(65535)`. An endpoint-normalized exponential
shoulder sets the intensity to `expm1(-L) / expm1(-1)`, lifting sparse bins and
compressing the upper end of the density range. Each bin adds its measured RGB
to the dark background at that intensity. The fixed circle and six outlined
75% RGB/CMY targets are orange at half opacity. The thin 123-degree skin-tone
guide is neutral.

Red and Cyan share the CR direction, and Blue and Yellow share the YB
direction. Drag either color handle to adjust the pair's spread and heading.
Each handle has a vertical balance slider. Dragging it upward increases that
side's balance and lowers the opposite slider by the same amount.

Left-drag anywhere in a current plot to steer its white-balance target in the
pointer direction. Linear scope analysis uses a Gray-Edge estimate to locate a
likely neutral cluster. It chooses the strongest supported density peak
consistent with that estimate. When the image offers too little edge or cluster
support, a Gray-World fallback represents the image as a whole. A black capture
offers no white drag. The gesture holds up to 256 representative pixels from
the current analysis and edits only `source_x` and `source_y`. A click or movement
below three UI-scaled pixels leaves the settings untouched. Release confirms one
undo step. With Auto Key enabled, a per-node Grade keys changed coordinates
at the press frame. Escape, right-click, a frame or source change, or switching
the selected node or Grade cancels the drag and restores its original owner.

Gray-Edge estimates the illuminant from differences between neighboring
scene-linear RGB pixels. The eighth-power pooling takes inspiration from
darktable's experimental detector, which is disabled in its 5.4 release.
The estimate guides the choice of a target for the manual gesture.
[Edge-Based Color Constancy](https://doi.org/10.1109/TIP.2007.901808) ·
[darktable source](https://github.com/darktable-org/darktable/blob/release-5.4.0/src/iop/channelmixerrgb.c#L1001-L1165)
· [darktable build flag](https://github.com/darktable-org/darktable/blob/release-5.4.0/src/iop/channelmixerrgb.c#L36-L39).
Camera auto-white-balance algorithms vary by manufacturer. Darktable documents
metadata, neutral-patch, and Gray-World options. Its Gray-World method assumes
the scene average is neutral.
[Color Calibration](https://docs.darktable.org/usermanual/5.6/en/module-reference/processing-modules/color-calibration/)

The Compositor scope samples compatible loaded Image buffers directly and
evaluates processed sources in an isolated copy. The Shader scope samples
visible surfaces through AOVs using the last-used 3D viewport in the same
window. It uses the largest viewport when none has been used. Captures are
bounded to 512 pixels per edge. Larger buffers are averaged by area and
alpha so narrow features contribute to the reduced pixels. Linear edits
recompute the trace from cached RGBA while the capture remains current.
The scope updates when the frame, source pixels, geometry, or viewport
changes. During playback, an open Gizmo reuses one compatible capture from
the start of playback and recalculates its plots with the Grade settings at
the playhead. The plots show **Updating** because their source pixels are
frozen. A Gizmo opened during playback waits for the stopped-frame capture.
Stopping playback refreshes the source pixels for the selected frame.
Capture failures and unavailable contexts appear in the scope.

## Warp saturation scope

The Warp chart places neutral at the center, with positive modCAM16 a upward
and positive b to the left. Its radius is the Appearance Distribution's
compressed saturation, `compress(C / |J_A|)`. Infinite saturation lies on
the unit rim. The six outlined targets lie at 30°, 90°, 150°, 210°, 270°,
and 330°. Each has radius `compress(0.75 × uncompress(0.9))`, about 0.84,
placing all six primary handles and six midpoint handles on the same
circle at the defaults.

The colored trace bins the selected Grade's final output pixels. Color
comes from measured RGB, and intensity shows alpha-weighted pixel density.
**All** opens with the full trace. Select **S** (Shadows), **LM** (Low
Midtones), **M** (Midtones), **W** (White) or **H** (Highlights) to see
one band and edit its Toning center. The bands use the nearest Toning
anchor in final `|J_A|`, breaking ties toward the higher anchor. Switching
bands reuses the capture.

A circle edits one of Red, Yellow, Green, Cyan, Blue and Magenta. Drag it
outward to increase Density or around the center to change Hue. Each hue
must stay between its immediate neighbors. The edit stops before a sector
can fold, including across the Magenta–Red seam. Density scales chroma
while preserving H–K brightness.

A diamond edits the transition between two consecutive circles. Drag it
inward to desaturate the intermediate color while keeping both endpoints.
At zero Midpoint Density, its gain is the geometric mean of the endpoint
gains. Midpoint Density multiplies that gain by `2^stops` over ±1 stop.
Midpoint Hue places the transition between 5% and 95% of the angular gap.
The default is halfway. Density gain varies linearly on each side of the
midpoint. Hue follows a monotone rational quadratic spline.

Selecting a circle or diamond exposes the Hue, Density, Exposure, Midpoint
Hue and Midpoint Density sliders. The midpoint settings refer to the
interval from this hue to the next one. A handle keeps its grab offset
during a drag. Retracing to the starting point restores the original
settings, including properties that were unset before the press.

Warp Exposure interpolates stops between the six fixed hues using the hue
after Compression. **Neutral Protection** sets the raw saturation at which
half the interpolated adjustment applies. Raising it reduces the influence
of Exposure near neutral. The slider is available in every band and **All**.
Its range is 0.05–1.00. Press **R** to reset to 0.25 or Escape to cancel.

The cyan center edits the selected Toning a/b pair. Toning uses five fixed
levels at `203 × 2^−7`, `203 × 2^−3.5`, 50.75, 203 and 1,000 nits. After Black
Level, the Grade interpolates offsets in raw opponent coordinates by
absolute achromatic lightness. The offset fades smoothly from black to
Shadows and continues linearly beyond Highlights.

## Tone Appearance Distribution

The plot fills the left column and shares the Tone Curve's height. It
measures the selected Grade's final appearance, including gamut limiting
when enabled. It uses the same Compositor input or Shader viewport
context as the other Gizmo scopes. With **Use Bake** active it samples the
displayed baked RGB output directly.

The vertical axis is Lightness with normalized J ticks. The 1,000-nit
neutral is at the top, while \(J_\mathrm{HK}/100=1\) remains at 80% of the
height and uses the regular grid style. The horizontal axis follows the HDR
Color Picker’s saturation compression. The plot position is
\(s/\sqrt{k^2+s^2}\), where \(s=C/|J_A|\) and \(k=34.09902169100728/75\).
The numerator is the fitted `K` from `//libraries/hdr-color-picker-core:radius_fit`.
Ticks display the compressed coordinate. Black is at zero and infinite
saturation is at the right edge, labeled `1`.

Drag the cyan guide or the circle on the x-axis to adjust Saturation Knee.
The guide marks compressed saturation. It defaults to 0.65 and ranges from
0 to 0.95. The knee and Compression Density constrain each other to keep the
mapping invertible.

Drag either end of the linked handles above the plot away from the
diamond to increase **Saturation Contrast**, or toward it to decrease
contrast. Both ends turn orange and move together. Their distances from
the diamond can differ.

The short pointers and center diamond show where Saturation Contrast
followed by Saturation maps 0.25, 0.5 and 0.75 before Chroma Compression.
The handles sit slightly outside the two sample positions so you can
still grab each one when the samples are close. The diamond moves only
with Saturation and serves as a reference.

The ivory contour shows how **Color Follows Contrast** moves the center
sample at different lightness levels. Hover over a bright section to turn
the contour orange and reveal two fainter contours for the outer samples.
Dashed vertical lines mark the three positions at zero Follow. All three
references move with the markers above the plot.

Drag the center contour horizontally. The arrows stay at the lightness you
grabbed. A positive Follow value moves colors right where the Tone Curve
increases local contrast and left where it reduces contrast. A negative
value reverses those directions. Pulling right can therefore increase or
decrease the value shown below the plot.

The contours use Tone output lightness and include Saturation Contrast
and Saturation. The measured trace also includes Black Level, Toning,
Chroma Compression, Warp Exposure and any gamut limiting. These can move
the trace away from the guides.

Dim sections leave the background controls available when the full Follow
range moves the line by less than 12 logical pixels. With the default
Tone Curve the whole contour is dim. Move a Tone anchor or change Shadow
Slope to vary local contrast. You can always set Follow in the sidebar.

The cyan knee guide and its circle take priority over the center contour.
Only the center contour accepts drags. Hovering over a background region
brightens it.

- **Saturation** is active left of both the knee and the diamond.
  Drag right to increase it or left to decrease it. The Linear spreads
  stay unchanged.
- **Compression** is active to the right of the knee, even when the knee
  lies left of the diamond. Drag left to increase Chroma Compression
  Strength or right to reduce it. Drag up to lower Compression Density and
  brighten compressed colors, or down to raise density and darken them.
  A diagonal drag changes both values in one undo step. **R** resets both.
- When the knee lies right of the diamond, the background between them is
  inactive. At a knee of zero the entire background adjusts Compression.

Opacity shows alpha-weighted density. Each bin's tint follows its weighted
circular mean hue, with tint strength set by how closely its hues agree.
Near-neutral samples contribute their full density weight and less hue weight.
Opposing hues produce a visible gray trace. Edits to the Grade reuse the
captured input and recalculate the scopes from the same Grade result.
Reduced captures include coverage-averaged pixels, particularly at edges.
Capture failures show an error.

## Output chromaticity diagram

The CIE 1931 xy diagram shows the spectral locus, the line of purples, the
working-space RGB triangle in orange, and a ring at the white point. Both
axes use the same scale even when the panel is resized. The plot spans
0–0.8 in x and 0–0.9 in y. Linear Rec.709 and Linear Rec.2020 use D65.
ACEScg uses its native AP1 primaries and ACES white. The target and diagram
follow the active working space automatically.

The colored trace uses the same alpha-weighted density and measured tint as
Linear and Warp. The plot computes xy from the native working-space XYZ.
Fully transparent samples, nonfinite samples, and undefined chromaticities
such as black contribute no trace. A count reports defined samples outside
the plotted rectangle. The plot shows chromaticity and omits intensity.

**Limit to Gamut** starts on. At the defaults, negative channels clip to
zero. Raising Shared Limit above 1 softens the transition for every
channel whose Threshold is below 1. The [RGB limiter](kernel/OUTPUT.md)
preserves a positive peak and allows hue and lightness to change.
Disabling it preserves signed RGB and dims the three Thresholds and
Shared Limit.

### Editing the guides

The cyan, magenta and yellow guides run from the white ring to the xy
positions of RGB (0, 1, 1), (1, 0, 1) and (1, 1, 0) respectively. Each
secondary lies on an edge of the orange triangle. Each guide follows
the xy projection of the RGB mixture \( (1,1,1)-d\,e_i \), where \(i\)
selects red for cyan, green for magenta and blue for yellow. Let \(s\)
be that primary's column sum in the native RGB-to-XYZ matrix divided by
the sum of all nine coefficients. In units of the white-to-secondary
distance, the position and its inverse are

\[
r(d)=\frac{d(1-s)}{1-sd},\qquad d(r)=\frac{r}{1-s+rs}.
\]

- Drag the shorter **Threshold** tick along the solid segment. White is 0
  and the triangle edge is 1. At the default of 0.8 the channel starts to
  lift below 20% of the peak when the shoulder is active.
- Drag any longer tick along its dashed segment to change **Shared Limit**.
  All three outer ticks follow the same value. The triangle edge is 1 and
  the outer stop is 2. When a projected endpoint would leave the inset plot,
  the Gizmo shortens only that outer segment and accounts for its length
  when converting motion back to a deficit.
- The horizontal **Shared Limit** slider adjusts the same value linearly
  from 1 to 2. The white notch marks the default of 1.

Crowded ticks move sideways with connectors to their true positions.
Thresholds at 0 fan out around white. Grab the visible stroke and drag
parallel to the guide. Sideways motion leaves the value unchanged.
Hovering over a Threshold tick brightens its guide and underlines its
number. Hovering over an outer tick highlights all three outer ticks and
underlines the Shared Limit value. The right column keeps the C, M and Y
readouts and slider beside the plot down to 280 by 232 logical pixels.
All four values show three decimals. Use the sidebar to type a value.

Press **R** to reset just the held control and continue dragging. Escape
or right-click restores the original setting, even after a reset. Release
records one undo step. Output stays static with Auto Key enabled. A change of
owner, frame, working space or stage cancels the drag, as does switching
limiting off. **Updating** identifies a pending refresh of the trace.

The Gizmo and sidebar edit the same node-local settings. A Stack
owns its Output settings independently of the active entry, even when it
is empty. It applies them once after LUT interpolation and conversion to
the working space. Entries remain open-range.

### Inspecting affected pixels

**Affected Only** starts off. Enable it to isolate pixels the Output
operation would change, using the open-range result to decide which pixels
to show. With limiting off, affected pixels show their original colors. With
limiting on, they show their limited colors, including pixels moved by the
soft shoulder. The diagram omits all other samples and the selected node's
live preview shows black at those pixels, preserving alpha. Other nodes
sharing the same Grade keep their own output. Inspection temporarily uses the
live result even when **Use Bake** is active. Leaving Output, closing the
Gizmo, or changing selection ends inspection. Saving, baking, and rendering
also end it.

## Linear scope latency report

Build the Linux x86-64 latency report with

```sh
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:vectorscope_latency_report
```

The output includes `report.json` and `report.md`. It measures cold and warm
captures for direct Images, processed Compositor inputs, and Shader viewport
inputs. It also measures a Linear exposure edit for each route and records
whether that edit reused the sampled pixels. Linear-edit diagnostics include
source epochs, matching invalidation IDs, and capture or render attempts.

The report compares three reducers on the final warm RGBA capture from each
route. The live Gizmo uses NumPy. The GPU experiment maps each sample to a
chroma bin with a compute shader and sums its alpha weight in a float
framebuffer. The Shader Editor experiment renders bin and weight outputs from
a temporary material tree and uses the same float framebuffer to sum them.
The benchmark executable accepts `--reducer cpu`, `--reducer gpu`,
`--reducer shader-tree`, and `--reducer all` (the default).

Capture latency and scalar reducer latency are measured separately. The
report adds them for each comparison and checks the raw weighted bins
against NumPy. It separately checks the live trace's mass and RGB energy
against independent histograms and measures their Gaussian splat.
GPU readback includes synchronization. Shader Editor mapping includes the
temporary scene setup, render, and readback. The remote fixture uses Mesa
llvmpipe, so GPU timings describe software rendering on the worker.
