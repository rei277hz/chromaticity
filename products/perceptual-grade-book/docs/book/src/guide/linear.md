# Linear

Linear performs an exact matrix transform before Warp. It establishes a useful
exposure and color balance for the rest of the grade.

## Exposure and source white

Use **Exposure** in Blender or **Global Exposure** in Resolve. A change of +1
stop doubles the three scene-linear channels. Set it early so
the image uses a useful signal range, then avoid using it to erase highlight
detail. The source-white x and y controls set the chromaticity that Linear
adapts. In Blender, use **Match White** to return the source white to D65.
In Resolve, adjust the source-white x and y sliders directly. Reset them
to 0.3127 and 0.3290 for D65.

Blender displays a fixed Working White of D65. The
Linear controls also include Cyan-Red and Yellow-Blue **Balance**, **Spread**,
and **Heading**. Balance changes the relative exposure of opposing colors;
Spread changes the reference displacement from white; Heading rotates that
direction in the xy plane. These controls combine into the Grade's matrix.

For a white-balance correction, choose a neutral surface photographed under the
lighting you want to correct. Adjust source white until that surface is neutral,
then inspect other colors and skin tones. If the neutral moves correctly but
colored surfaces remain wrong, use Balance, Spread, or Heading for the broad
relationship. They affect the whole image, not one sampled patch.

The Linear Gizmo plots the selected node’s final Grade output. Drag in the
vectorscope to steer the estimated neutral cluster. This gesture edits only
the source-white x and y coordinates. Release to accept or press Escape to
restore the previous white.

Blender decodes each Image Texture according to its Color Space setting. Check
that input setting before grading; an incorrect transfer function or gamut
cannot be repaired reliably by the Grade. The scene working color space is
handled by the node's scene adapter. The extension supports Linear Rec.709, Linear
Rec.2020, and ACEScg.

An ordinary Grade evaluates Linear as an exact matrix before its native
nonlinear stages. In a Grade Stack, the complete ordered transform is sampled
together. See [working spaces](working-white.md) for how those sampling
coordinates relate to scene RGB.
