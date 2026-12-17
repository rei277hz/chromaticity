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
  **Half-Influence Saturation** sets the input saturation at which
  half the base-curve stops apply. **Exposure Bend** (0.35 to 1.00, default
  0.50) sets where the bend has its strongest effect. Warp measures raw
  modCAM16 saturation as chroma divided by absolute achromatic lightness,
  `C / |J_A|`, before either axis is edited. Lowering Bend boosts the
  mid-saturation exposure response. Raising it delays the response and can
  reverse it. The bend fades away at high saturation, where Exposure reaches
  its full interpolated value. At the default Half-Influence Saturation of
  0.25 and Bend of 0.50, a color at saturation 0.50 on a +0.5-stop anchor
  receives +0.4 stop.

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

## Limit colors at Resolve Output

The Resolve Output stage only provides horizontal gamut limiting. It reduces
chroma at fixed lightness and hue to fit the selected ACEScg AP1, Rec.2020 or
Rec.709 cube. Limiting defaults on with AP1 selected. Turn it off to preserve
signed and over-white colors. Hue-selective exposure shaping belongs in Warp.
The reference model and LUT fitter use the same limiter. The Blender Output
controls remain a separate implementation and are outside this update.

Resolve XYZ Output returns scene-linear XYZ D65. When converting back to RGB,
the chosen RGB space may still contain negative channels even if XYZ Output
limited to one of the supported RGB cubes.
