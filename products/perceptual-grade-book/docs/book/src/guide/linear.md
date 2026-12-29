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

## Cyan–Red and Yellow–Blue

The Linear Gizmo's six target boxes mark the encoded 75% Rec.709 color
bars. The Cyan–Red and Yellow–Blue handles start at their matching
targets. The Grade uses the same red and blue directions after decoding
the bars to linear light and normalizing each to unit luminance.
The working white stays at D65.

- **Spread** scales the distance from neutral. At +50% the reference
  radius is 1.5 times its original length.
- **Heading** rotates the direction in the linear Rec.709 Cb/Cr plane.
  Positive angles turn counterclockwise, with Cb to the right and Cr up.
- **Balance** changes relative exposure. With the other controls reset,
  +1 stop on Cyan–Red halves the red reference's luminance. On Yellow–Blue
  the same change halves the blue reference's luminance. In Blender,
  dragging the red or blue balance handle upward brightens that side
  and decreases the corresponding Balance value.

The handles show the settings. The plotted pixels include the rest of
the Grade and Rec.709 encoding, so their movement can differ from the
motion of the handles.

For a white-balance correction, choose a neutral surface photographed under the
lighting you want to correct. Adjust source white until that surface is neutral,
then inspect other colors and skin tones. If the neutral moves correctly but
colored surfaces remain wrong, use Balance, Spread, or Heading for the broad
relationship. They affect the whole image, not one sampled patch.

Drag the plot background in the Linear Gizmo to steer the estimated
neutral cluster. This gesture edits only the source-white x and y
coordinates. Release to accept or press Escape to restore the previous white.

Blender decodes each Image Texture according to its Color Space setting. Check
that input setting before grading; an incorrect transfer function or gamut
cannot be repaired reliably by the Grade. The scene working color space is
handled by the node's scene adapter. The extension supports Linear Rec.709, Linear
Rec.2020, and ACEScg.

An ordinary Grade evaluates Linear as an exact matrix before its native
nonlinear stages. In a Grade Stack, the complete ordered transform is sampled
together. See [working spaces](working-white.md) for how those sampling
coordinates relate to scene RGB.
