# Perceptual Grade Gizmo design

For Grade nodes, the Gizmo opens on the Linear vectorscope and has Linear,
Warp, Tone, and Output tabs. Tone contains the Tone Curve and Appearance
Distribution. A Grade Stack opens directly on Output, its only tab.
The Appearance sidebar and the distribution share the same Grade
settings. The Warp panel has six hue anchors and rebalances neighboring
shape controls when a move would fold a sector.

The Tone Curve plots the prepared Tone mapping with three editable anchors.
The square marks the fixed 203-nit White knot. Midtones is selected initially. Its maximum is the neutral lightness of the selected peak. Input
Lightness and Output Lightness have a one-unit grid, and the SDR/HDR bars split
at Input Lightness = 1. Exposure runs along the bottom edge, Fit along the
right edge, and Peak sits on the title row. The histogram bins alpha-weighted
output lightness of the final Grade result.
Selecting a peak, including the current selection, moves Highlights to that
value. White stays fixed, with Highlights clamped to at least 0.001 normalized
lightness above it.

Press **R** during a drag to reset the held control and continue from its
reset value. Highlights resets to the selected peak within the same White
constraint as peak selection. The other Tone anchors reset to their current
output targets within their neighbor bounds. Release confirms the gesture.
Escape or right-click restores its pre-drag value.

Undo and redo preserve the open stage, position, size, and selected Tone
anchor. The scopes refresh for the restored Grade after recovery. Drag an
edge or corner to resize the panel within the Node Editor. Linear opens with
a 300-logical-pixel square vectorscope, Tone opens at 500 by 340 logical
pixels, and Output opens at 560 by 500 logical pixels. Each editor remembers
the size of each stage while the Gizmo is open.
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
so the neutral Warp forms a regular hexagon.

The colored trace bins the selected Grade's final output pixels. Color
comes from measured RGB, and intensity shows alpha-weighted pixel density.
All opens with the full trace. Choose S (Shadows), M (Midtones), W (White)
or H (Highlights) to show a tone's pixels and its editable Adaptance center.
Each pixel goes to the nearest of the four Tone output anchors by final
`|J_A|`. A pixel exactly halfway between two anchors goes to the higher
one. Changing the tone selection reuses the captured pixels.

Drag a circular handle to change its anchor's radial spread and hue offset.
A pair of diamonds straddles the midpoint of each radial guide in all five
tone views. Drag either diamond away from the midpoint to increase
perpendicular spread, or around it to change perpendicular hue offset.
The opposite diamond mirrors the drag. The line connecting them highlights
with the selected pair.

At neutral, the line crosses the guide at a right angle and each diamond
sits 20% of the default guide length from the midpoint. At +50 spread
that distance grows to 30%. When the radial guide turns, the midpoint
follows it. The line's direction follows the anchor's perpendicular hue
offset, so the angle between the line and the guide can change.

Selecting a circle or diamond exposes five numeric controls for that hue
anchor. These include Exposure in stops and two pairs of spread and hue
offset controls. The diamonds and their sliders change only the selected
anchor's perpendicular settings. A diamond follows the pointer from its
press-time position. At a control or certification limit, it slides along the
reachable boundary while that brings it closer to the pointer.
At minimum spread (−95%), dragging
across the midpoint guides the diamond around the minimum-length arc. At the
midpoint itself, the press-time hue resolves the direction. A perpendicular
slider adjusts a single value until it reaches its first limit.

A radial circle drag keeps its perpendicular settings fixed. When radial hue
movement would fold the sector ahead, the immediate neighboring radial hue
can move in the drag direction. Its movement is capped at the selected hue
movement times `clamp(1 + radial spread / 100, 0, 1)`, measured from the
press-time settings. The cap is zero at −100% radial spread and reaches
one-to-one at 0% and above. Only the selected anchor and its immediate neighbor
can change shape settings. If the cap cannot preserve invertibility, the
selected radial edit clamps to a certified position. The gizmo and sidebar
share these rules. Retracing unwinds the adjustments, including across the
330°–30° seam. Release keeps the result and Escape restores the press-time
settings.

**Neutral Protection** is available below the Warp sliders in All, S, M, W
and H, including when no anchor is selected. It edits the same global value
as the Warp sidebar. Raising it reduces Warp Exposure near neutral.
The range is 0.05 to 1.00. Press R to reset to 0.25 or Escape to cancel.

The Adaptance center sets the selected tone's raw a/b target. At any given
absolute lightness, the interpolated offset applies equally to every color.

## Tone Appearance Distribution

The plot fills the left column and shares the Tone Curve's height. It
measures the selected Grade's final appearance, including gamut limiting
when enabled. It uses the same Compositor input or Shader viewport
context as the other Gizmo scopes. With **Use Bake** active it samples the
displayed baked RGB output directly.

The vertical axis is Lightness with normalized J ticks. The selected peak
neutral is at the top, while \(J_\mathrm{HK}/100=1\) remains at 80% of the
height and uses the regular grid style. The horizontal axis follows the HDR
Color Picker’s saturation compression. The plot position is
\(s/\sqrt{k^2+s^2}\), where \(s=C/|J_A|\) and \(k=34.09902169100728/75\).
The numerator is the fitted `K` from `//libraries/hdr-color-picker-core:radius_fit`.
Ticks display the compressed coordinate. Black is at zero and infinite
saturation is at the right edge, labeled `1`.

Drag the dashed cyan guide or the diamond on the x-axis to adjust Saturation
Pivot. Both mark the stored picker coordinate, which defaults to 0.5 and ranges
from 0.01 to 0.99.

Drag the dashed orange guide or the circle at its left end to adjust Tone
Crossover. It specifies normalized output-neutral lightness where Shadow
Chroma and Highlight Chroma reach zero, with a default of `0.45` and range of
`0.1–1.4`. A value of `1` corresponds to neutral output J of 100. Gain
transitions use the lightness entering Appearance. The width slider spans
0.25× to 2× and defaults to 1×.

Drag left of the cyan guide to scale the Cyan–Red and Yellow–Blue Linear axes.
Their lengths are `1 + spread/100`. Each left-region width to the right doubles
both lengths, and one width to the left halves them. The longer axis reaching
+150% stops the pair. A collapsed axis stays collapsed, and its partner can
still move. **R** restores the two press-time spreads and re-centers the drag.
The readout shows both slider percentages. Drag right of the cyan guide to
adjust Saturation Contrast. The top and bottom 12% of the plot select
Highlight Chroma above Tone Crossover and Shadow Chroma below it, with
shorter entry zones when the guide is close to an edge. Crossover guides
take priority. The selected region has a slightly brighter background
beneath the grid and trace. Drag right to increase the selected control.
Saturation Contrast uses a multiplier from 0.1× to 4×. Shadow
and Highlight Chroma range from −4 to +4 stops. The sidebar provides
Highlight Chroma even when the tone guide is too close to the top for its strip.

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
zero. Raising a Limit above 1 softens the transition when its Threshold
is below 1. The [RGB limiter](kernel/OUTPUT.md) preserves a positive peak
and allows hue and lightness to change. Disabling it preserves signed RGB
and dims all seven controls.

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
- Drag the longer **Limit** tick along the dashed segment. The triangle
  edge is 1 and the outer stop is 2. If the projected endpoint would
  leave the inset plot, scale only the outer segment. Undo that scaling
  before converting drag position back to a deficit.
- Drag **Roll-off** horizontally to adjust the shared shoulder. The slider
  doubles the value every third of its length, from 0.5 to 4. The white
  notch marks the default of 1.2.

Crowded ticks move sideways with connectors to their true positions.
Thresholds at 0 fan out around white. Grab the visible stroke and drag
parallel to the guide. Sideways motion leaves the value unchanged.
When you hover over or drag a tick, the tick and its guide brighten.
The matching number is underlined in the same hue. The right column
keeps the C, M and Y readouts and Roll-off slider beside the plot down to
280 by 232 logical pixels. All seven numbers show three decimals. Use
the sidebar to type a value.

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
buck2 build --remote-only //products/perceptual-grade-next-blender/tools/reports:vectorscope_latency_report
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
