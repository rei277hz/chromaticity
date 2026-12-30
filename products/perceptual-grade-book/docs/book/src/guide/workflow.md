# Grade in Blender or Resolve

## Blender

Both hosts use the same PG 0.1.1 model. In Blender, start in **Linear**
with exposure and white balance. Use **Warp** to rotate a hue or adjust
its density. Set the lightness curve in **Tone**. Use **Toe Lift EV**
for shadow detail and **Black Level** for the floor. Use **Toning** to
tint five lightness regions.

Adjust **Appearance** while watching skin, neutrals and saturated objects.
The **Exposure** sliders in Warp use the resulting hue, so revisit them
after setting saturation. A Grade or Stack node applies its own **Output**
once, at the end. Leave Compression Strength at zero and Clip Negative off
to keep the open result.

The circular arrow in the Gizmo header resets the current page in one undo
step. Linear owns Exposure, even when adjusted on the Tone page. Warp also
resets Toning. Tone includes Black Level and Appearance. Output resets the
three compression sliders and Clip Negative.

## DaVinci Resolve

Use one **Perceptual Grade** DCTL. Start with **Open Forward**. At reset it
passes signed XYZ through unchanged. Adjust Linear, hue and density, then
Tone and Black Level. Use Toning to tint five lightness regions. Adjust
global and regional saturation, then revisit exposure by hue.

To undo an open Grade, copy its settings to a second node and choose
**Open Inverse**. Both open modes ignore Output. The inverse requires an
invertible Linear matrix, so keep both spreads above −100% and avoid
aligning the two color axes. Keep the source available. Extreme signed
colors can lose precision when the graded result is stored in a
floating-point image, even with matching inverse settings.

For a final compression pass, choose **Forward ACEScg AP1**,
**Forward Rec.2020** or **Forward Rec.709** and increase **Compression
Strength**. These modes return linear XYZ D65. Compression and clipping
are forward-only. Keep an open copy if you need to reverse the Grade.

Keep exposure, view transform, and input decoding consistent while comparing
versions. Scene-linear values can exceed display white, so judge them through
the intended display transform.

Continue with [Linear](linear.md), [Tone](tone.md), and
[Warp, Toning, Appearance, and Output](color.md).
