# Tone

## Set the input levels

In both hosts, **Input Shadows EV**, **Input Midtones EV** and
**Input Highlights EV** choose the source levels that map to about 0.198,
50.75 and 1,000 nits. Each slider starts at zero. Adding one stop doubles
the input for that landmark. Try +1 EV for Highlights to map 2,000 nits
to 1,000. **White** stays fixed at 203 nits. Keep Shadows below Midtones.

## Shape contrast and black

**Tone Tangent** adjusts the joins from −4 to +4 stops. Use **Shadow Contrast**
for the slope at Shadows. **Color Follows Contrast** couples chroma to local
contrast. Leave it at zero to preserve saturation through Tone.
**Black Level** raises black after the curve and fades out at 50.75 nits.
Toning reads this adjusted lightness, so recheck shadow tints after a lift.

## Edit in Blender

In the Tone Gizmo, move an editable knot horizontally to change its source
EV. Check the curve and histogram under the intended view transform. The
**White** knot stays put. The controls beside the diagram give precise
adjustments. Convert to **Node-Owned Grade** to animate the open controls.
Output remains static on the node.

See the [Tone model](https://rei277hz.github.io/perceptual-grade/technical/en/theory/tone.html) for the spline and black lift.
