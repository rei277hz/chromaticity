# Grade in Blender or Resolve

## Blender

Both hosts use the same A02_1000 grade. In Blender, start in **Linear**
with exposure and white balance. Use **Warp** to rotate a hue or adjust
its density. **Tone** sets the brightness curve and **Black Level** lifts
the deepest shadows. Use **Toning** to tint five lightness regions.

Adjust **Appearance** while watching skin, neutrals and saturated objects.
The **Exposure** sliders in Warp use the resulting hue, so revisit them
after setting saturation and compression. A Grade or Stack node applies
its own **Output** once, at the end. Disable the limiter to retain negative
RGB values. A Grade affects the whole image, so check the source color
profile and correct any local lighting problems separately.

## DaVinci Resolve

Use one **Perceptual Grade** DCTL. Start with **Open Forward**. At reset it
passes signed XYZ through unchanged. Adjust Linear, hue and density, then
Tone and Black Level. Use Toning to tint five lightness regions and adjust
saturation and compression. The per-hue Exposure adjustments run last in
the open grade.

To undo an open grade, copy its settings to a second node and select
**Open Inverse**. This reverses the whole grade, including Linear, when
the settings are invertible. For a final gamut limit choose **Forward ACEScg
AP1**, **Forward Rec.2020** or **Forward Rec.709**. These modes all return
linear XYZ D65. Clipping can discard information that an inverse cannot recover.

Keep exposure, view transform, and input decoding consistent while comparing
versions. Scene-linear values can exceed display white, so judge them through
the intended display transform.

Continue with [Linear](linear.md), [Tone](tone.md), and
[Warp, Toning, Appearance, and Output](color.md).
