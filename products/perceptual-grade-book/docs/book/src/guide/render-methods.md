# Render and bake

Shared Grade and Grade Stack nodes provide a **Bake** operation in Shader and
Compositor trees. Per-node animated Grade nodes intentionally do not provide
Bake, because their settings are time-varying.

For a live GPU Compositor preview, choose **Full** precision when
checking highlights or matching another host. **Auto** may store
intermediate images at half precision. Strong highlight expansion
can exceed the maximum finite half-float value of 65,504 and make
the Viewer understate a highlight. Switch to Full before changing
the Grade to compensate.

## Bake a node result

Select a supported Grade or Stack node, set the output dimensions when the
route allows it, and click **Bake** on the node. The result is published to
a managed packed 32-bit float RGBA Image and the node switches to that reader.
The bake captures the native evaluated output of the node tree. For a Grade
Stack this includes the full 65³ LUT.

**Use Bake** chooses between the Image and live node output without removing the
Image binding. A valid Image remains available when settings or tracked source
data change. The node warns that the bake may be outdated and shows the reason.
Rebaking a shared managed Image updates every reader.

Settings tracking covers all six stages on the target, enabled Stack entries,
and live upstream Grade or Stack nodes.

The optional Shader **Vector** input controls baked sampling only. When it is
unlinked, sampling uses the recorded bake UV map, or the active render UV map
for an Image bake.

## Image and UV routes

A pointwise Shader graph with one ordinary still Image and unlinked source
coordinates uses an Image bake with one output pixel per source texel.
A constant Shader graph uses a 1×1 image. Compositor bakes use the
full-precision CPU compositor and retain its output dimensions. A constant
uses the scene canvas at the render resolution percentage. Changing its pixel
dimensions marks the bake outdated until they match again. For Render Layers
inputs, the scene's chosen render engine supplies the pixels.

Linked coordinates, surface-dependent shading, multiple source Images, or an
upstream managed UV bake require a UV bake on a mesh with an active,
non-overlapping render UV map in the 0–1 tile. Both Shader routes run on
Cycles CPU in a private copy of the scene, including when editing in EEVEE.
Switching the scene's engine or Cycles device keeps a current Shader bake
current and lets a pending bake finish.

Bake explicitly rejects UDIM/tiled Images, movies and image sequences,
multiview/multilayer sources, Shader to RGB, movie clips and masks, linked or
animated cache/Alembic geometry, missing or overlapping UVs, and unsupported
graph occurrences. Apply unsupported topology-changing or deformation
modifiers before a UV bake. The [bake policy](https://rei277hz.github.io/perceptual-grade/technical/en/development/policies.html#grade-policy.bake)
lists the current route boundaries.

## Render readiness

The extension reconciles derived kernels before rendering. Only a full result for the
current settings signature is render-ready. During interaction a previous
complete result may remain visible with **Updating**; a failed current result
shows magenta with alpha preserved and blocks render preflight. Grade Stack
preparation can show its 33³ preview during editing, but final rendering waits
for 65³.
