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

## Set saturation and compression

**Appearance** controls the chroma response. **Saturation Contrast** acts
around a fixed compressed pivot of 0.50. **Saturation** at +1 doubles
chroma before compression. Raise **Chroma Compression Strength** to reduce
chroma above **Saturation Knee**. The knee defaults to 0.65 and reaches
0.95. A positive **Compression Slope** darkens compressed colors. Its
effect fades below absolute lightness 80.

On Blender's Appearance Distribution, drag the knee guide to change the
threshold. Drag on the left to change the two Linear spreads together or
on the right to adjust Saturation Contrast.

## Refine exposure by final hue

The six Warp **Exposure** values apply after compression. **Neutral Protection**
sets the raw saturation, `C / |J_A|`, at which half the interpolated stops
apply. Its default is 0.25. Raise it to protect more low-saturation colors.
Exact neutrals stay unchanged.

## Limit the final RGB result

Blender applies **Limit to Gamut** in the scene working space. Each Grade
or Stack node owns one Output. In Resolve choose a forward gamut mode to
limit in AP1, Rec.2020 or Rec.709. The DCTL still returns linear XYZ D65.

**Cyan Threshold** affects red, **Magenta Threshold** affects green and
**Yellow Threshold** affects blue. Each ranges from 0 to 1. **Shared Limit**
ranges from 1 to 2. At 1, negative channels clip. Try 1.25 with thresholds
at 0.8. At a peak of 1 the lift starts below 0.2 and reaches zero at −0.25.
The strongest channel stays unchanged. A threshold of 1 hard-clips that
channel.

In Blender's Output Gizmo, drag a threshold guide to adjust a single
channel. The three limit handles move together. Drag any of them or use
the Shared Limit slider to change the common setting.
