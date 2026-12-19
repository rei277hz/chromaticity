# Grade in six stages

A Grade processes colors in six ordered stages. **Linear** sets exposure and
white balance. **Warp** changes selected hue families. **Tone** adjusts the
lightness curve. **Adaptance** adds a tint based on lightness. **Appearance**
shapes chroma. **Output** limits negative RGB channels and can lift weak channels
before they reach zero.

Start with correctly decoded input and set exposure and white balance in
Linear. Use Warp for hue-specific changes before setting Tone landmarks.
Then adjust Adaptance, Appearance, and Output while watching neutrals, skin,
and saturated colors together. A Grade is a global transform, so local
lighting and an incorrect input color profile need separate correction.

In Resolve, **Direction** on Cone Warp, Cone Tone, Cone Adaptation, and Cone
Appearance defaults to **Forward**. To undo those four adjustments while
still in cone coordinates, insert copies before XYZ Output in reverse order
(Appearance, Adaptation, Tone, Warp). Keep their original settings and select
**Inverse** on each copy. Linear and XYZ Output still apply their own settings.

Keep exposure, view transform, and input decoding consistent while comparing
versions. Scene-linear values can exceed display white, so judge them through
the intended display transform.

Continue with [Linear](linear.md), [Tone](tone.md), and
[Warp, Adaptance, Appearance, and Output](color.md).
