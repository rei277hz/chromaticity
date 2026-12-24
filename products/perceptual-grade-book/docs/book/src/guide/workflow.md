# Grade in Blender or Resolve

## Blender

A Blender Grade processes colors in six ordered stages. **Linear** sets exposure and
white balance. **Warp** changes selected hue families. **Tone** adjusts the
lightness curve. **Adaptance** adds a tint based on lightness. **Appearance**
shapes chroma. **Output** limits negative RGB channels and can lift weak channels
before they reach zero.

Start with correctly decoded input and set exposure and white balance in
Linear. Use Warp for hue-specific changes before setting Tone landmarks.
Then adjust Adaptance, Appearance, and Output while watching neutrals, skin,
and saturated colors together. A Grade is a global transform, so local
lighting and an incorrect input color profile need separate correction.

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
[Warp, Adaptance, Appearance, and Output](color.md).
