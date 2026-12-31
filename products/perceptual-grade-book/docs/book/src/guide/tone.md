# Tone

In Blender and Resolve, the sliders run from Black Level through Toe Lift EV,
Input Midtones EV, Midtone Contrast and White Contrast to Input Highlights EV.

## Place Midtones and Highlights

Start with **Input Midtones EV**. At zero, 18% grey maps to itself. At
+1 EV the curve brings twice that luminance down to grey. **Input Highlights
EV** works the same way. A setting of +1 maps 2,000 nits to 1,000 nits.
The curve continues linearly above Highlights.

| Anchor | Destination | Input control | Slope control |
| --- | ---: | --- | --- |
| Toe | 12.5 stops below White | Toe Lift EV | Automatic |
| Midtones | 36.54 nits (18% grey) | Input Midtones EV | Midtone Contrast |
| White | 203 nits | Fixed | White Contrast |
| Highlights | 1,000 nits | Input Highlights EV | Automatic |

## Shape the shadows and contrast

**Toe Lift EV** brightens the darkest tones without moving black,
Midtones or anything above Midtones. At +1 EV it halves the input
luminance that maps to the Toe destination. The curve adjusts its
slope there automatically. The size of the visible lift depends on
the starting curve and Black Level.

Keep the Toe input at least 0.1 J below Midtones. Blender limits the
control's travel to keep this gap. In Resolve, if lowering Toe Lift
turns the image magenta, raise it again or move the Midtones input
higher.

**Black Level** sets the floor after Tone. As you raise the floor
from 0 to about 30.77 J, the lift fades out over a wider range.
Its endpoint moves from 35 to 45 J. Recheck dark tints after a lift
because Toning uses the adjusted lightness.

**Midtone Contrast** and **White Contrast** set the slope at each
anchor. Try White Contrast at +1. The slope doubles, separating tones
on either side of White while 203 nits stays fixed. At −1 the slope
halves. Zero restores the automatic slope.

## Edit in Blender

Drag the curve's **left endpoint** vertically to set Black Level. To
adjust Toe Lift, grab the **diamond** or the curve between black and
Midtones. Drag up to lift shadows or down to deepen them. The diamond
sits 45% of the way from zero to the Midtones input along the horizontal
axis. Both gestures change Toe Lift by 1 EV per sixth of the plot height.
The diamond stays on the curve, so its movement depends on the grade.

Drag the Midtones circle horizontally for input EV and vertically for
contrast. A diagonal drag changes both in one undo step. Drag the White
square vertically and the Highlights circle horizontally. Short tangent
lines show the slopes. Drag the background horizontally to adjust Linear
Exposure.

Press **R** during a drag to reset the held control. On the Midtones
circle this resets both settings. Escape restores the values from the
start of the drag. Convert to **Node-Owned Grade** to animate these controls.

## Inspect the curve in Resolve

Enable **Tone Curve Overlay** to see the selected direction over the
image. The overlay and Blender plot both show Tone with Black Level.
Both axes run from 0 to 1,000 equivalent nits in equal steps of JMh
lightness J. Turn the overlay off before rendering.

See the [Tone model](https://rei277hz.github.io/perceptual-grade/technical/en/theory/tone.html) for the spline and black lift.
