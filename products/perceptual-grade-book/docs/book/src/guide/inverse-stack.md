# Grade Stacks

A **Grade Stack** combines an ordered list of shared Grades into one sampled
transform. Enabled entries run from top to bottom. Use the direction selector
on each entry to choose **Forward** (the default) or **Inverse**. An Inverse
entry can appear anywhere, including alone or next to another Inverse. It
undoes the open Grade in reverse order and requires an invertible Linear
transform. Each stage uses a direct inverse, including the Tone spline.
Output compression and clipping stay outside every entry.
Blender checks each stored inverse vertex with the open Forward Grade
and warns if the residual exceeds tolerance. This check includes float32
storage error. Interpolation between vertices can add further error.

Each entry passes its result to the next in linear ACEScg RGB, in both
directions. The LUT samples inputs from 0 to 1024 per component and
extrapolates outside that range. Intermediate results can be signed or above
white. The Stack applies its own Output settings once, after the last entry,
using the scene working space. Leave Compression Strength at zero and
Clip Negative off to keep that range.

## Arrange and edit entries

Use **Add Grade** to create an enabled empty entry, then choose a shared Grade
in its selector or use the entry's plus button to create a new Grade.
Use the entry controls to enable or bypass it, select its sidebar editing target,
move it up or down, or remove it. Unlinking the Grade leaves an empty entry;
removing the entry leaves the shared Grade datablock intact. A Stack with no
enabled Grades passes its input directly to Output.

Selecting an entry's edit control opens the sidebar for that shared Grade.
Changes update every ordinary Grade node and Stack entry that references it.
Create an independent Grade when one entry needs different parameters. Stack
membership and order belong to the node; the Grade settings belong to the
shared datablock.

## One LUT for the full sequence

Use **Solver** to choose GPU (default) or CPU. The Stack samples all enabled
Grades, including each Linear matrix, into one 65³ LUT. While editing, a 33³
preview can appear first. It uses every other coordinate of the full grid.
The solver evaluates the two resolutions separately. A complete prior result
can remain visible with **Updating**. Saving records the settings and committed
buffers. After loading the file, the extension reconciles the saved LUT
against those settings. Render preflight requires the current 65³ result.

The Stack can use a LUT with finite inverse approximations outside tolerance.
It warns how many vertices of the displayed preview or full LUT are affected
and reports the worst error as a multiple of tolerance.

Changing a referenced Grade, entry direction, enable state, or order changes the
sampled function. When preparation fails, the node shows an error and magenta
output while preserving alpha.

The Stack works in fixed internal linear ACEScg / ACES-white coordinates. Scene
conversion surrounds the LUT, while all entries are evaluated within it. See
[Scene working spaces](working-white.md) and [evaluation and interpolation](https://rei277hz.github.io/perceptual-grade/technical/en/theory/lut.html).
