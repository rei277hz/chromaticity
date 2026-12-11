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
  half the interpolated stops apply. Warp measures saturation as chroma
  divided by absolute achromatic lightness, `C / |J_A|`, before either axis
  is edited. At the default of 0.25, a color on a +0.5-stop anchor with
  chroma 10 and absolute lightness 40 receives +0.25 stop.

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

## Control saturated colors at Output

Output applies the Helmholtz–Kohlrausch (H–K) lightness repair,
**Subtractive Density**, and optional **Saturation Compression**, in that order.
Density darkens chromatic colors by reducing the magnitude of signed achromatic
lightness while preserving hue and chroma. It leaves exact neutrals alone.
Density ranges from 0 to 1 and defaults to 0.05. Set it to zero to disable it. At the **Density Pivot**
(default 0.70), half the selected density applies.

Enable **Saturation Compression** to roll off the most saturated colors.
It scales chroma at fixed achromatic lightness. Saturation up to the
**Saturation Knee** (default 0.70) passes through, and higher saturation
smoothly approaches the **Saturation Ceiling** (default 0.90). Both density
and compression use the raw ratio `C / |J_A|`. Compression defaults off.
Keep the knee below the ceiling, with both values between 0 and 2. Resolve
checks these limits even when compression is off.
An ordinary Blender Grade fits the result inside the linear ACEScg (AP1)
cube, from 0 to 1024 per channel, before converting to the scene working
space. That conversion can produce negative channels, for example in Linear
Rec.709. Grade Stack entries pass the open-range RGB result to the next entry.
In Resolve, XYZ Output returns open-range scene-linear XYZ D65.
