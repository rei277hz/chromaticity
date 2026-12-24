# Interactive RGB Output Gizmo

This is the approved design for the Blender extension. See
[CHECKLIST.md](CHECKLIST.md) for implementation and verification status.
The shared A02_1000 specification in `libraries/perceptual-grade-lut-fit`
defines the controls. Read the repository's root `AGENTS.md` before working.

## What the grader should be able to do

Open Output for a Grade or Grade Stack, see the colored pixel density on the
CIE 1931 xy diagram, and adjust gamut compression directly on three cyan,
magenta and yellow guides. Each guide has an independent Threshold tick.
The three outer ticks and a horizontal slider all adjust Shared Limit.
The sidebar and Gizmo edit the same authoritative Output settings.

| Control | Range | Default | Position |
| --- | --- | --- | --- |
| Each Threshold | 0–1 | 0.8 | White to gamut border |
| Shared Limit | 1–2 | 1.0 | Gamut border to outer stop or horizontal slider |

The defaults clip negative RGB channels to zero. Raising Shared Limit above
1 introduces compression for each channel whose Threshold is below 1.
For a positive peak the deficit is `1 − channel / peak` in the working
space. Cyan controls red, Magenta controls green
and Yellow controls blue. See [RGB Output](docs/kernel/OUTPUT.md).
Keep all four controls editable at the defaults. Disabling **Limit to Gamut**
dims and disables the controls and bypasses both compression and clipping.

## Settled appearance and geometry

- Default to a resizable **560 × 500 logical pixel** panel. Keep the existing
  spectral locus, line of purples, grid, density, orange gamut triangle, white
  marker, working-space label, status, and both bottom toggles. Use equal xy
  scale and the current axes of x = 0–0.8 and y = 0–0.9.
- Keep a permanent right column with three color-coded C, M, Y rows, read-only
  Threshold values and the labeled Shared Limit slider beneath them.
  Show all four numbers to three decimal places. Mark 1.0 on the slider.
  Keep the column beside the diagram at the minimum panel size of
  280 × 232 logical pixels.
- Follow the working space automatically. Use D65 for Rec.709 and Rec.2020
  and ACES white for ACEScg. Convert equal-channel secondaries C = (0,1,1),
  M = (1,0,1), Y = (1,1,0) through the native RGB-to-XYZ matrix, then
  normalize to xy.
  Each point lies on its corresponding triangle edge.
- Position a tick for deficit d by projecting the native RGB mixture
  `(1, 1, 1) − d eᵢ` into xy. Normalize distance to the white-to-secondary
  segment. The resulting radius is `d(1−s)/(1−sd)`, where s is the primary
  column sum divided by the RGB-to-XYZ matrix sum. Shorten only the dashed
  outer segment if needed to keep Limit 2 reachable. Invert this projection
  on drag. Both values of 1 must land exactly at the secondary. Slider
  position t maps to Shared Limit = 1 + t.
- Threshold has a shorter stroke than Limit. Center each stroke across its
  guide, perpendicular to it. Where they crowd together, offset the strokes
  along the perpendicular in opposite directions and connect them to the true
  anchors. Fan the three zero thresholds around the white marker. Keep each
  stroke independently selectable. Use UI-scaled hit areas and dark
  outlines. Underline the active number. Highlight all three outer ticks together
  when Shared Limit is active.

## Gesture and preview contract

Project motion from the press position onto the guide, using the press-time
geometry. Ignore sideways motion and clamp to the existing bounds. Offset
handles must never jump on press. Use the pressed guide to project motion
for Shared Limit or drag the horizontal slider directly. **R** resets
the held control to its default and continues the drag from there. Escape
or right-click restores the original press-time state, including unset RNA
properties. Release confirms a single undo step. Output stays static with Auto Key
enabled. All Output edits target the consuming node, including shared
Grade readers and nodes with no linked Grade.
Stack Output remains independent of the active entry and works with no
entry. Cancel stale gestures on owner, frame, working-space or stage changes
and when limiting is turned off. Use the existing gesture policy and effect
consumers. Keep current and updating preview states distinct.

Preserve **Affected Only**. Show compressed and clipped pixels in the
diagram and selected node preview, with other preview pixels black and
alpha preserved. With limiting off, inspection can still show the original
colors of pixels the stored settings would affect. Preserve existing
inspection cleanup and isolation between shared consumers.
