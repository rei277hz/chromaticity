# Tone

Tone applies a perceptual lightness curve after Warp. It scales signed
lightness and chroma together, retaining their ratio. Set the input landmarks
for the image and choose a Peak for the Highlights target. The diffuse-white
target stays fixed at the 203-nit reference.

## Set the landmarks

Set the four input levels in strictly increasing order. The ranges in nits are
0.01–50 for **Shadows**, 0.1–250 for **Midtones**, 1–1000 for **White**, and
10–10000 for **Highlights**. Black maps to zero and Highlights maps
to the selected peak. Shadows, Midtones, and White pull the curve toward
their neutral targets. Moving the White input changes which part of the image
approaches diffuse white. The four inputs default to approximately 3.15,
36.54, 203, and 1000 nits, respectively.

Place the levels according to the image. An SDR image may keep most tones near
or below diffuse white. In HDR, distinguish a diffuse surface from emissive or
specular peaks instead of moving ordinary midtones toward the brightest pixel.
**Fit** ranges from −2 to +2. Higher values bring the curve closer to its
control points and concentrate each point's influence. **Peak** selects 500,
1000, 2000, or 4000 nits. In Blender, choosing a peak also moves the Highlights
input to that value within the allowed range above White. In Resolve, set the
Highlights input separately and match Peak Nits on Cone Tone and Cone Adaptation.
**Black Compression** ranges from 0 to 10 nits
and defaults to zero. It compresses near-black values reversibly before the
curve while keeping black at the origin.

The shared Grade and Stack controls are static. A Grade converted to
**Node-Owned Grade** can animate numeric controls other than the discrete Peak
selection. Keyframes live on the containing node tree's Action and are shared by
all users of that tree.

## Evaluate the curve

Inspect the Grade output and the rendered/viewed image under the intended scene
display transform. A tone adjustment changes the signal consumed by Adaptance,
Appearance, and Output. The **Tone** tab in the Gizmo includes an editable
Tone Curve, a histogram of the final Grade output, and Appearance Distribution.
Use Blender's image and Viewer displays to compare the result while editing a
selected Stack Grade.

In Resolve, enable **Show Tone Curve** on Cone Tone to draw the neutral
lightness curve over the image. Rings mark the targets and dots show where
the fitted curve lands. The plot follows the node's Direction setting.
Turn the overlay off before rendering the graded image.

The [Tone model](https://rei277hz.github.io/perceptual-grade/technical/en/theory/tone.html) details the smooth interpolation and its
reference-lightness scale.
