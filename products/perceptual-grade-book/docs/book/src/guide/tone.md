# Tone

## Resolve

**Input Shadows EV**, **Input Midtones EV** and **Input Highlights EV** set
the sources that map to about 0.198, 50.75 and 1,000 nits. Each slider starts
at zero. A value of +1 doubles the input for that landmark. For example, set
**Input Highlights EV** to +1 to map 2,000 nits to 1,000. White stays at
203 nits. Keep Shadows below Midtones.

Use **Tone Tangent** to shape the joins and **Shadow Contrast** to adjust
the slope at Shadows. **Color Follows Contrast** couples saturation to local
contrast. **Black Level** raises black after Tone and fades out at 50.75 nits.

## Blender

In Blender, Tone applies a perceptual lightness curve after Warp. It scales signed
lightness and chroma together, retaining their ratio. Set the input landmarks
for the image and choose a Peak for the Highlights target. The diffuse-white
target stays fixed at the 203-nit reference.

### Set the landmarks

Set **Shadows** (0.01–50 nits), **Midtones** (0.1–202.4 nits), and
**Highlights** (203.6–10000 nits). Their defaults are approximately 3.15, 36.54,
and 1000 nits. The graph marks **White** at a fixed 203 nits. Black maps to zero
and Highlights maps to the selected peak. The interior landmarks shape the curve
toward their neutral targets.

Place the levels according to the image. An SDR image may keep most tones near
or below diffuse white. In HDR, distinguish a diffuse surface from emissive or
specular peaks instead of moving ordinary midtones toward the brightest pixel.
**Fit** ranges from −2 to +2. Higher values bring the curve closer to its
control points and concentrate each point's influence. **Peak** selects 500,
1000, 2000, or 4000 nits. In Blender, choosing a peak also moves the Highlights
input to that value within the allowed range above White.
**Black Compression** ranges from 0 to 10 nits
and defaults to zero. It compresses near-black values reversibly before the
curve while keeping black at the origin.

The shared Grade and Stack controls are static. A Grade converted to
**Node-Owned Grade** can animate numeric controls other than the discrete Peak
selection. Keyframes live on the containing node tree's Action and are shared by
all users of that tree.

### Evaluate the curve

Inspect the Grade output and the rendered/viewed image under the intended scene
display transform. A tone adjustment changes the signal consumed by Adaptance,
Appearance, and Output. The **Tone** tab in the Gizmo includes an editable
Tone Curve, a histogram of the final Grade output, and Appearance Distribution.
Use Blender's image and Viewer displays to compare the result while editing a
selected Stack Grade.

The [Tone model](https://rei277hz.github.io/perceptual-grade/technical/en/theory/tone.html) details the smooth interpolation and its
reference-lightness scale.
