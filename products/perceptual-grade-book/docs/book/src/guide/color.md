# Warp, Adaptance, Appearance, and Output

Use **Warp** to change a family of hues before [Tone](tone.md). After Tone,
**Adaptance** places neutrals, **Appearance** shapes chroma, and **Output**
controls how saturated colors leave the Grade.

## Warp a hue before Tone

Warp has six input hue anchors, shared across all tones, at 30°, 90°, 150°,
210°, 270°, and 330°. An input hue blends the transforms of the two anchors
on either side. A hue of 0°, for example, receives equal contributions from
330° and 30°.

- **Radial Spread** (−100% to +150%) and **Radial Hue Offset** (±180°)
  change the length and direction of the anchor's own color axis.
- **Perpendicular Spread** (−95% to +150%) and **Perpendicular Hue Offset** (±90°)
  act on the axis 90° counterclockwise from the anchor. Use these to shape
  neighboring colors while keeping a color on the anchor axis in place.
- **Exposure** (±0.5 stop) scales signed achromatic lightness and both
  opponent coordinates together. Exact neutrals receive zero stops.
  **Half-Influence Saturation** sets the input modCAM16 saturation at which
  half the interpolated Exposure applies. Warp measures raw saturation as
  chroma divided by absolute achromatic lightness, `C / |J_A|`, before either
  axis is edited. The exposure response fades from zero at neutral toward the
  full hue-interpolated value at high saturation. Its half-influence
  saturation defaults to 0.25.

In Blender's **Warp** Gizmo, drag a circle for radial edits or one of its
paired diamonds for perpendicular edits. Selecting a handle also exposes
that anchor's numeric controls. A perpendicular edit affects only the selected
anchor. A diamond slides along the reachable boundary when a drag meets a
limit. A radial hue edit can push the next anchor in the drag direction.
At −100% radial spread it cannot push the neighbor. At 0% spread or above,
the neighbor can turn by up to the selected anchor’s own hue change. Blender
limits the edit to keep Warp invertible. Release to keep the edit or press
Escape to restore the starting settings.

In Resolve, Cone Warp checks the six anchors together in both directions.
If a hue sector folds, collapses, or fails that check, XYZ Output shows a
magenta diagnostic across the frame. Reduce the last Spread or Hue Offset
edit, or reset Cone Warp to recover the image.

## Tint neutrals with Adaptance

Set an a/b destination for **Shadows**, **Midtones**, **White**, or
**Highlights**. Adaptance blends these destinations according to the
pixel's current absolute achromatic lightness, fading the displacement to
zero at black. To tint neutral shadows, for example, move the Shadows
target and leave the other three at zero. Adaptance has its own
**Half-Influence Saturation** slider. Both stages accept 0.05 to 1.00 and
default to 0.25. For a small tint, a pixel at this
saturation receives about half the neutral displacement. A stronger tint
broadens the transition so the neutral still reaches the selected target.

In the Warp Gizmo, choose S, M, W, or H to see that tone's pixels and drag
its Adaptance center. The trace shows the selected Grade's final output.

## Shape chroma with Appearance

**Saturation Contrast** pivots around the **Saturation Pivot**. Above 1×, it
reduces chroma below the pivot and increases it above. The pivot uses the
HDR Color Picker's compressed saturation coordinate and defaults to 0.5.
Saturation Contrast defaults to 1×.

Use **Shadow Chroma** or **Highlight Chroma** to add or remove up to four
stops of chroma in its tonal range. Both adjustments fade to zero at the
**Tone Crossover**, set in normalized achromatic lightness (`|J_A| / 100`).
The default crossover is 0.45. **Tone Crossover Width** sets the
distance of that fade, from 0.25× to 2× the default distance. In the Tone
Gizmo, **Appearance Distribution** shows the final output and provides
draggable guides for the saturation pivot and tonal crossover. The pivot handle and dashed guide mark the same saturation. Drag to the left
of the guide to scale both Linear axis lengths together, or to its right to adjust
Saturation Contrast. Shadow and Highlight Chroma fade in stops. At half influence, +2 stops
gives +1 stop (2× chroma).

## Compress colors at Output

Output applies one J–C mapping at fixed lightness and hue. The boundary atlas
sets the available chroma for the selected output gamut. **Limit to Gamut**
defaults on. With all three **Limit** sliders at 1.0, Output clips chroma at
the boundary. Raise a Limit to start compressing colors before they reach the
boundary. For example, setting all three Limits to 1.25 lets the shoulder
compress inputs up to 125% of the available chroma. More saturated inputs
clip at the boundary. Turning Limit to Gamut off bypasses both compression
and clipping.

**Magenta Threshold**, **Yellow Threshold**, and **Cyan Threshold** each
default to 0.8 and range from 0 to 1. A threshold marks where compression
starts as a fraction of local boundary chroma. Their matching **Limit** sliders
default to 1.0 and range from 1 to 2. The shared **Roll-off** defaults to 1.2
and ranges from 0.5 to 4. Higher Roll-off values retain more chroma near the
threshold. Output blends the three pairs according to the RGB color at the
boundary. For example, where green falls furthest below the strongest channel,
the Magenta pair has the greatest influence.

The reference model and LUT fitter use the same controls. In Blender, open
**Output** in the Gizmo for a Grade or Grade Stack. A Stack edits its own
final Output regardless of the selected entry. The CIE 1931 xy diagram shows
pixel density and the working-space triangle. The white ring follows D65 in
Rec.709 and Rec.2020, and ACES white in ACEScg.

Follow the cyan, magenta or yellow guide from white to the triangle edge.
Drag its short **Threshold** tick along the solid line from 0 to 1. Drag
its long **Limit** tick along the dashed line from 1 to 2. For a Limit of
1.25, move a quarter of the way along the dashed line, even where the plot
edge shortens it. When ticks crowd together, they separate sideways and
thin lines connect them to their positions. Grab the visible tick and drag
parallel to the guide.

Read the values in the right column or type precise values in the sidebar.
The **Roll-off** slider below the readouts uses a logarithmic scale. Drag
right to increase it. The notch marks 1.2. During a drag, press **R** to
reset the held control and keep adjusting. Release to confirm, or press
Escape or right-click to restore the value from before the drag.

Enable **Affected Only** to see compressed and clipped pixels in the diagram
and live preview. Turn **Limit to Gamut** off to see their original colors
with the controls dimmed. Other pixels appear black in the selected node's
preview and keep their alpha.

Resolve XYZ Output returns scene-linear XYZ D65. When converting back to RGB,
the chosen RGB space may still contain negative channels even if XYZ Output
limited to one of the supported RGB cubes.
