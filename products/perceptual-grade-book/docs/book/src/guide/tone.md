# Tone

## Set the input levels

Each Input EV control tells the curve which source level to map to a
fixed destination. The sliders start at zero. Add one stop to double
the source level. For example, **Input Highlights EV** at +1 maps
2,000 nits to 1,000 nits. Brighter values continue beyond the anchor.

| Anchor | Destination | Input control | Slope control |
| --- | ---: | --- | --- |
| Low Midtones | 203 × 2⁻⁸·⁵ nits, about 0.56 | Input Low Midtones EV | Shadow Contrast |
| Midtones | 50.75 nits | Input Midtones EV | Midtone Contrast |
| White | 203 nits | Fixed | White Contrast |
| Highlights | 1,000 nits | Input Highlights EV | Automatic |

Keep Low Midtones at least 0.1 Jₐ below Midtones. Leave Midtones below
White and Highlights above it. Blender limits the source sliders to
preserve this order.

## Shape contrast and black

A contrast control changes the slope at one knot. Try **White Contrast**
at +1. The slope through White doubles, separating tones on either side
while 203 nits stays fixed. At −1 the slope halves. Zero restores the
automatic slope for the current source levels.

**Black Level** lifts black after Tone. Its effect fades to zero at
Jₐ = 55, independently of Midtones. Recheck dark tints after a lift,
because Toning uses the adjusted lightness.

## Edit in Blender

Drag either midtone circle horizontally for input EV and vertically for
contrast. A diagonal drag changes both in one undo step. The White square
accepts vertical drags and the Highlights circle accepts horizontal drags.
Short tangent lines show the current slopes. Drag the background to change
Linear Exposure or the black disc to adjust Black Level.

Press **R** during a drag to reset the held control. On a midtone knot
this resets both settings. Escape restores the values from the start of
the drag. Convert to **Node-Owned Grade** to animate these controls.

## Inspect the curve in Resolve

Enable **Tone Curve Overlay** to see the selected direction over the
image. Both axes run from 0 to 1,000 equivalent nits, spaced uniformly in
Jₐ. The line shows Tone alone. Turn the overlay off before rendering.

See the [Tone model](https://rei277hz.github.io/perceptual-grade/technical/en/theory/tone.html) for the spline and black lift.
