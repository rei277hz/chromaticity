# Install and connect

## Blender extension

To install the latest published package, open Blender's Extensions preferences,
choose **Install from Disk**, and select the
[Blender extension ZIP](../downloads/perceptual_grade-v0.1.0-alpha.zip).
The workflows below follow current source and may describe controls added after
that package snapshot.

In a Shader or Compositor editor, use **Add → Color → Grade** or **Grade Stack**.
Select a node and open the **Perceptual Grade** sidebar in the editor's N-panel.
The sidebar provides Linear, Warp, Tone, Adaptance, Appearance, and Output
panels. Choose an existing Grade in the node's selector, or use **New Grade**
to create one, before editing the shared controls. Select a Stack entry to edit
its shared Grade. For interactive scopes, select a Grade node with an assigned
datablock or a Node-Owned Grade and open **Gizmo** in the Linear panel.

## DaVinci Resolve DCTLs

Download the [DCTL ZIP](../downloads/perceptual_grade_dctl-v0.1.0-alpha.zip).
In Resolve's **Project Settings → Color Management → Lookup Tables**, open the
LUT folder, copy in the extracted DCTL files for your language, and choose
**Update Lists**. On the Color page, add seven serial nodes. Apply the DCTL
effect to each node and select its file in the effect controls.

The current source chain runs **Linear → XYZ Input → Cone Warp → Cone Tone →
Cone Adaptation → Cone Appearance → XYZ Output**. Feed Linear scene-linear XYZ
D65, with diffuse white at Y = 1 (203 nits). XYZ Output returns scene-linear
XYZ D65. For RGB or log footage, place a Color Space Transform before Linear
with output color space **CIE XYZ**, gamma **Linear**, and D65 white. After
XYZ Output, reverse the conversion to your working gamut and gamma. Set tone
mapping and gamut mapping to **None** on both transforms. Keep RGB operations
and display rendering outside the cone nodes. Set **Peak Nits** to the same value
on Cone Tone and Cone Adaptation because those nodes hold separate controls.
Both default to 1000 nits. The
[Technical Report](https://rei277hz.github.io/perceptual-grade/technical/en/development/architecture.html)
describes each node boundary.

## Connect a material in Shading

Connect an **Image Texture** Color output to the Grade Color input. Connect the
Grade output to the material input to adjust, such as Principled BSDF Base Color,
and keep the shader connected to Material Output. For an unlit image preview,
connect the Grade output to an Emission shader instead.

Set the Image Texture's Color Space to match the source encoding so Blender
decodes the image correctly. Use the scene's supported working color space for
the overall node graph. Perceptual Grade supports Linear Rec.709, Linear Rec.2020,
and ACEScg scene spaces.

## Connect an image in Compositing

Enable **Use Nodes** in the Compositor. Connect an Image or Render Layers Image
output to Grade Color, then connect the result to the next operation or output.
Add a Viewer branch to inspect adjustments while editing. Render once before
sampling Render Layers.

For node-owned animation, right-click a Grade node and choose **Convert to
Node-Owned Grade**. This copies its current settings into that node. Shared
Grades and Stack entries retain datablock ownership; see [Share and reuse
Grades](shared-grades.md).
