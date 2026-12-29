# Perceptual Grade Gizmo design

For Grade nodes, the Gizmo opens on the Linear vectorscope and has Linear,
Warp, Tone, and Output tabs. Tone contains the Tone Curve and Appearance
Distribution. A Grade Stack opens directly on Output, its only tab.
The sidebar and the Gizmo edit the same PG 0.1 controls. Warp Hue and
Density run before Tone. Warp Exposure uses the hue after Toning and
Saturation. Output runs once at the end of the consuming node.

The circular arrow next to Close resets the current page in one undo
step. Linear owns Exposure, including edits made on the Tone background.
Warp owns Toning and the Warp controls. Tone owns all Tone landmarks,
the three contrasts, Black Level and Appearance. Output owns Strength,
Knee, Density and Clip Negative.

## Tone Curve

The square plot shows the prepared rational quadratic spline in normalized
H–K lightness. Each knot stays at its fixed output level. Short tangents
show how steeply the curve rises through Low Midtones, Midtones and White.
Drag a knot up to increase its local contrast or down to decrease it.
A change of +1 stop doubles the slope. On either midtone circle a
diagonal gesture adjusts the source EV and contrast in one undo step.

| Knot | Destination in nits | Horizontal drag | Vertical drag |
| --- | ---: | --- | --- |
| Low Midtones | 203 × 2⁻⁸·⁵ | Input from 0.00125 to 50 nits | Shadow Contrast |
| Midtones | 50.75 | Input from 0.1 to 202.4 nits | Midtone Contrast |
| White (square) | 203 | Fixed | White Contrast |
| Highlights | 1,000 | Input from 203.6 to 10,000 nits | Fixed |

Low Midtones and Midtones must remain at least 0.1 apart in raw J.
The graph ends at the neutral lightness of 1,000 nits. Higher source
values keep their EV offset and appear at the right edge. The SDR/HDR
bars split at input lightness 1. The histogram shows alpha-weighted
lightness from the final Grade result.

Drag the background horizontally to adjust Linear Exposure. The curve
segments are guides. The black disc between two arrows controls Black
Level. Drag right to raise it or left to lower it. The disc travels from
the left edge to a quarter of the way across the plot.

Hovering over a handle replaces the legend with its name and value.
The handle stays active throughout the drag. Use the sidebar for numeric
entry. Press **R** during a drag to reset the held control and continue
from its reset value. This resets both fields on a two-axis knot.
Source levels reset toward 0 EV within their ordering bounds. Release
confirms the gesture. Escape or right-click restores the pre-drag values.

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
after Toning and Saturation. **Neutral Protection** sets the raw saturation at which
half the interpolated adjustment applies. Raising it reduces the influence
of Exposure near neutral. The slider is available in every band and **All**.
Its range is 0.008–1.5. Press **R** to reset to 0.25 or Escape to cancel.

The cyan center edits the selected Toning a/b pair. Toning uses five fixed
levels at `203 × 2^−9.5`, `203 × 2^−4.25`, 101.5, 203 and 1,000 nits. After Black
Level, the Grade interpolates offsets in raw opponent coordinates by
absolute achromatic lightness. The offset fades smoothly from black to
Shadows and continues linearly beyond Highlights.

## Tone Appearance Distribution

The plot fills the left column and shares the Tone Curve's height. It
measures the selected Grade's final appearance, including Output compression
and clipping when enabled. It uses the same Compositor input or Shader viewport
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

Drag the plot background right to increase **Saturation** or left to
decrease it. Drag either end of the linked handles above the plot away
from the diamond to increase **Saturation Contrast**, or toward it to
decrease contrast. The pointers and diamond show where global contrast
followed by Saturation maps 0.25, 0.45 and 0.75. The diamond marks the
0.45 pivot. Saturation moves all three marks, so the two caps can sit at
different distances from the diamond.

Two circles on the ivory contour control **Shadow Saturation** and
**Highlight Saturation** independently. Drag the lower circle to edit
shadows and the upper one to edit highlights. Right increases saturation
and left decreases it. Both adjustments fade to zero at 52.5% of the
chart height. Hovering reveals the corresponding responses for the two
outer samples and dashed guides for all three samples at zero regional
adjustment.

The contours use the same regional response as the Grade. They show
saturation at each post-Tone H–K brightness with the global controls
applied. The measured trace includes Black Level, Toning, Warp Exposure
and node-local Output as well. These can move it away from the guides.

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

Three horizontal controls beside the plot adjust [Output](kernel/OUTPUT.md).
The default settings preserve signed RGB.

- **Compression Strength** blends from open chroma at zero to the full
  shoulder at one.
- **Compression Knee** sets where the shoulder starts as a fraction of
  local gamut capacity. The default is 0.65.
- **Compression Density** adjusts brightness along the compression path.
  Positive values darken the affected colors and negative ones brighten them.
- **Clip Negative** optionally clamps negative RGB channels after compression.

The white notch on each rail marks its default. Press **R** during a
drag to return to that value. Escape or right-click restores the original
setting even after a reset. Release records one undo step. Output stays
static with Auto Key enabled. A change of owner, frame, working space or
stage cancels the drag. **Updating** identifies a pending trace refresh.

The Gizmo and sidebar edit the same node-local settings. A Stack
owns its Output settings independently of the active entry, even when it
is empty. It applies them once after LUT interpolation and conversion to
the working space. Entries remain open-range.

### Inspecting affected pixels

**Affected Only** starts off. Enable it to isolate pixels that the current
Output settings change. With Strength at zero and Clip Negative off,
the diagram is empty. With compression or clipping active, it shows the
resulting colors of the changed pixels. The selected node's live preview
shows black at unaffected pixels, preserving alpha. Other nodes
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
