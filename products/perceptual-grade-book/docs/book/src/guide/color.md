# Warp, Toning, Appearance, and Output

## Move a hue or its midpoint

Before [Tone](tone.md), **Warp** rotates hues and changes their density while
preserving H–K brightness. The six anchors are Red, Yellow, Green, Cyan,
Blue and Magenta. Keep them distinct and in circular order. To desaturate
orange while keeping red and yellow fixed, reduce **Red–Yellow Midpoint Density**.
**Midpoint Hue** moves the intermediate color toward either neighbor.

In Blender's Warp Gizmo, drag a disk for a primary or a diamond for a
midpoint. The selected sector offers controls for Hue, Density, Exposure,
Midpoint Hue and Midpoint Density. The **All** view shows the full selection.

## Tint by lightness

After Black Level, **Toning** adds a pair of a/b offsets at each of
Shadows, Low Midtones, Midtones, White and Highlights. In Blender use
**S**, **LM**, **M**, **W** and **H** to edit the corresponding Toning
center. Check both grays and saturated colors. The tint fades to zero
at black and continues the final slope above Highlights.

The Toning anchors use 203 nits as their reference. Shadows and Low Midtones
sit at −9.5 and −4.25 stops. Midtones, White and Highlights sit at 101.5,
203 and 1,000 nits. Moving a Tone input leaves these levels fixed.

## Set global and regional saturation

Use **Saturation** to change overall color intensity. At +1 it doubles
chroma. **Saturation Contrast** separates stronger colors from weaker ones
around a fixed raw saturation of \(C/|J_A| = 0.36\).

In Blender, Appearance Distribution shows raw saturation from 0 to ∞.
Drag the background horizontally to change Saturation. Pull either cap
away from the diamond to increase Saturation Contrast. The caps track
samples at half and twice the pivot. The diamond tracks the pivot itself.
Global Saturation moves all three.

The lower circle on the ivory contour adjusts **Shadow Saturation**. The
upper circle adjusts **Highlight Saturation**. Drag right for more color or
left for less. Both controls range from −2 to +2 stops. Where the effect
is strongest, +1 doubles raw saturation before global contrast while
preserving H–K brightness. Drag the lower circle left to quiet colorful
noise in dark areas without taking color out of a sunlit sky.

The contour shows the regional response at each brightness after Tone,
including both global saturation controls. The density trace shows the
actual result, which also includes Black Level, Toning, Warp Exposure and
Output. Hover over either circle to compare additional saturation samples.

## Refine exposure by final hue

The six Warp **Exposure** values apply just before Output. **Neutral
Protection** sets the raw saturation, `C / |J_A|`, at which half the
interpolated stops apply. Its default is 0.25. Raise it to protect more
low-saturation colors. Exact neutrals stay unchanged.

## Compress for the output gamut

Blender applies Output in the current scene working space. Each Grade or
Stack node owns one Output. In Resolve select **Forward ACEScg AP1**,
**Forward Rec.2020** or **Forward Rec.709**. The DCTL compresses for that
gamut and still returns linear XYZ D65. Both open modes ignore Output.

Start with a saturated image and increase **Compression Strength** from
zero toward one. This reduces each affected color's **relative chroma**,
the fraction of the available chroma at its hue and lightness.
**Compression Knee** sets the fraction where compression starts.
Try lowering it from 0.65 to 0.55 to affect more colors.

**Compression Density** ranges from −0.6 to +1. Zero preserves lightness.
For compressed colors with positive lightness, compare +0.35 to darken
them and −0.35 to brighten them. Density leaves the knee and compressed
fraction unchanged. Lowering Density can increase absolute chroma.
With Density and Knee held fixed, raising Strength can only reduce
chroma or leave it unchanged before clipping.

Full Strength uses an estimated boundary and can leave signed RGB values.
**Clip Negative** sets negative channels to zero after compression. It also
works at zero Strength. Inspect deep blue highlights before enabling this
option. Negative-lightness colors can become very dark after clipping.

In Blender, use the three sliders beside the Output xy plot. **Affected
Only** shows pixels changed by the current settings and blacks out the rest
during inspection. With the default settings the selection is empty.
