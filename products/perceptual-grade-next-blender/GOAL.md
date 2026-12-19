# Finish the interactive Output Gizmo

This is the approved design for the Blender extension. See
[CHECKLIST.md](CHECKLIST.md) for implementation and verification status.
Read the repository's root `AGENTS.md` before working. The root handoff files
concern a separate scheduling project.

## What the grader should be able to do

Open Output for a Grade or Grade Stack, see the colored pixel density on the
CIE 1931 xy diagram, and adjust gamut compression directly on three cyan,
magenta and yellow guides. Each guide carries two independently draggable
cross-ticks. A single horizontal Roll-off slider controls the shared shoulder.
The sidebar and Gizmo edit the same authoritative Output settings.

| Control | Range | Default | Position |
| --- | --- | --- | --- |
| Each Threshold | 0–1 | 0.8 | White to gamut border |
| Each Limit | 1–2 | 1.0 | Gamut border to outer stop |
| Shared Roll-off | 0.5–4 | 1.2 | Logarithmic, increasing to the right |

The user confirmed **0.8** for all three thresholds, superseding an earlier
0.4 request. With limiting enabled, the defaults give hard clipping. Raising
a Limit introduces compression when the effective Threshold is below 1.
Keep all seven controls editable at the defaults. Disabling **Limit to Gamut**
dims and disables the controls and bypasses both compression and clipping.

## Settled appearance and geometry

- Default to a resizable **560 × 500 logical pixel** panel. Keep the existing
  spectral locus, line of purples, grid, density, orange gamut triangle, white
  marker, working-space label, status, and both bottom toggles. Use equal xy
  scale and the current axes of x = 0–0.8 and y = 0–0.9.
- Keep a permanent right column with three color-coded C, M, Y rows, read-only
  Threshold and Limit columns, and the labeled Roll-off slider beneath them.
  Show all seven numbers to three decimal places. Mark 1.2 on the slider.
  There is no curve preview. Keep the column beside the diagram at the
  minimum panel size of 280 × 232 logical pixels.
- Follow the working space automatically. The user chose native white over
  fixed D65 for ACEScg. Use D65 for Rec.709 and Rec.2020 and ACES white for
  ACEScg. Convert equal-channel secondaries C = (0,1,1), M = (1,0,1),
  Y = (1,1,0) through the native RGB-to-XYZ matrix, then normalize to xy.
  Each point lies on its corresponding triangle edge.
- These are straight, schematic guides for the authored ratios. Their
  directions follow the actual RGB secondaries. The pixel transform continues
  to use its own lightness- and hue-dependent J–C boundary and CMY weighting.
  No reference lightness slice or atlas lookup is needed for the overlay.
- In screen coordinates let W be white, S the secondary, r = |S − W| and
  u = (S − W)/r. Threshold T anchors at W + T(S − W). Limit L anchors at
  S + (L − 1)u × min(r, D), where D is the distance from S to the inset plot
  edge along u. Shorten the dashed outer segment only as needed to keep
  Limit 2 reachable. The interior segment is solid. Both values of 1 must
  land exactly on S. Slider position t maps to Roll-off = 0.5 × 8^t.
- Threshold has a shorter stroke than Limit. Center each stroke across its
  guide, perpendicular to it. Where they crowd together, offset the strokes
  along the perpendicular in opposite directions and connect them to the true
  anchors. Fan the three zero thresholds around the white marker. Keep each
  stroke independently selectable. Use UI-scaled hit areas, dark outlines
  and matching hover or drag highlights on the guide, tick and readout.

## Gesture and preview contract

Project motion from the press position onto the guide, using the press-time
geometry. Ignore sideways motion and clamp to the existing bounds. Offset
handles must never jump on press. Drag Roll-off horizontally. **R** resets
the held control to its default and continues the drag from there. Escape
or right-click restores the original press-time state, including unset RNA
properties. Release confirms a single undo step. Respect per-node Auto Key
at the press frame and existing frame-change recovery.

Edits target the per-node Grade, shared Grade datablock or Stack itself.
Stack Output remains independent of the active entry and works with no
entry. Cancel stale gestures on owner, frame, working-space or stage changes
and when limiting is turned off. Use the existing gesture policy and effect
consumers. Keep current and updating preview states distinct.

Preserve **Affected Only**. Show compressed and clipped pixels in the
diagram and selected node preview, with other preview pixels black and
alpha preserved. With limiting off, inspection can still show the original
colors of pixels the stored settings would affect. Preserve existing
inspection cleanup and isolation between shared consumers.

This pass covers Blender Gizmo interaction, tests and documentation. Keep
the existing processing math, boundary atlas, DCTL, reference model, fitter
and simplified Warp unchanged. There is no request to commit or push.
