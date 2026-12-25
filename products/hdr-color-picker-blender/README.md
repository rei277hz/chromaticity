# HDR Color Picker

A Blender 5.2-and-later extension for choosing Grease Pencil Draw Color Attribute colors
with the [web picker's modCAM16-HK coordinates](../hdr-color-picker-web/README.md).
It can run independently or beside
Perceptual Grade. The extensions share build inputs and have separate installed
packages, native arenas, helpers, caches and registration lifecycles.

Component packages now sit directly beneath the ZIP root. When upgrading from
the old `_vendor` layout, disable the old extension before replacing it, then
restart Blender before enabling the new version.

## Use

1. Install the Buck2-generated `hdr_color_picker.zip` through Blender's **Install
   from Disk** and enable HDR Color Picker.
2. Select a Grease Pencil object, enter Paint mode, select an editable Draw
   brush, and select **Color Attribute**. Unpin the brush's drawing mode/material.
3. Open **3D Viewport → Sidebar → HDR Color**, then enable **Show Color Picker**.
   The persistent two-dimensional picker appears in the viewport's lower left.
4. Choose a **Picking Mode**, set **J_HK** with the logarithmic ruler or numeric
   field, and drag in the slice. Release to apply or cancel to keep the brush
   unchanged. Hue, raw saturation, and the selected cube's linear RGB are shown
   in the sidebar. **Apply Brush Color** confirms the current selection.
5. Use White, Black or Brush to restore a preset or inspect the active brush.
6. Choose **Open Native Preview** to view the current slice and selection in a
   separate Blender Image Editor. The 3D Viewport remains available for picking.

Brush assignment converts scene-linear ACEScg into Blender's working space and
preserves values above one. A pick must be in the selected cube and representable
by the brush's RGB property in the active working space. Changing the mode,
lightness, active brush, brush color, context, or view cancels an active drag.
The extension does not replace Blender's native Linear/Perceptual picker.

Like Blender's native brush controls, applying a brush color does not enter
Blender's undo history because Brush datablocks are excluded from memfile undo.
Cancel an active drag to preserve the previous brush color. Normal scene
undo/redo shortcuts remain available while the picker is visible.

## Picking modes

| Mode | Selectable linear RGB range per channel |
| --- | --- |
| ACEScg | 0–1024 in AP1 |
| Direct Rec.709 SDR | 0–1 in Rec.709 |
| Direct P3-D65 SDR | 0–1 in P3-D65 |
| Direct P3-D65 HDR | 0–1000/203 in P3-D65 |
| Direct Rec.2020 HDR | 0–1000/203 in Rec.2020 |

The picker starts in ACEScg mode when first shown in an ACEScg working space,
and in Direct Rec.709 SDR otherwise. It keeps the chosen mode until the
extension is disabled. Switching modes keeps the current lightness, hue, and
saturation. A color outside the new cube is marked unavailable. J_HK = 100 is
the 203-nit reference white of the appearance model. The ruler spans a
conservative lightness bound for the selected cube.

## Preview and HDR

The GPU compute slice validates against the NumPy implementation before use.
If unavailable, slice calculation runs in the extension's private CPU helper.
All five modes pick scene-linear colors without an ACES inverse transform.
Blender's active color-management pipeline, including a view such as Standard
or ACES 2.0, controls how those colors appear. Changing the view leaves the
picked scene-linear value unchanged.

The 3D Viewport overlay has an SDR range. To see HDR output, choose **Open
Native Preview**, then use an HDR-capable Blender window and an HDR view, such
as **ACES 2.0 - HDR 1000 nits** on **Rec.2100-PQ**. The Image Editor receives a
float slice and applies Blender's color management. Actual HDR output also
depends on the display, OS, and Blender backend. Unsupported OCIO configurations
and view settings block preview and confirmation. See [Display details](DISPLAY.md)
and the [numerical core](../../libraries/hdr-color-picker-core/README.md).

## Downstream repo

A **downstream repo** is a separate local Git checkout populated with the built
`hdr_color_picker.zip` contents. "Update the downstream repo" means rebuild the
ZIP and refresh that checkout's product files while preserving its Git metadata.
Committing or pushing the downstream repo is a separate step.

Use the `:extension` build command below to produce the ZIP for that checkout.
This product currently has no `:install_workspace` target or default downstream
destination.

## Build and verification

Run these targets from the monorepo root.

```sh
buck2 build --remote-only //products/hdr-color-picker-blender:extension --show-output
buck2 test --remote-only //libraries/hdr-color-picker-core/tests:math
buck2 test --remote-only //products/hdr-color-picker-blender/tests:packaging
buck2 test --remote-only //products/hdr-color-picker-blender/tests:native //products/hdr-color-picker-blender/tests:native_lts
buck2 test --remote-only //products/hdr-color-picker-blender/tests:viewport //products/hdr-color-picker-blender/tests:viewport_lts
```

Installed acceptance runs on stable Blender 5.3.1 and LTS Blender 5.2.6. Both
hosts install the ZIPs into a disposable repository and exercise the real
Blender GPU, native display conversion, brush writes, CPU worker dispatch and
independent extension lifecycles. Linux uses a private software GPU display.
macOS/Metal, physical HDR displays and manual painting acceptance remain open.
Invariant checks handwritten Python policies against the
[runtime proofs](../../libraries/blender-runtime/proofs/).
Packaging requires proofs for the shipped
policy sources, then checks the final ZIP's exact source
inventory and bytes. Native tests separately cover picker UI behavior and
Blender interactions; the proofs do not establish Blender's native memory
management. See
[ASSURANCE.md](ASSURANCE.md) for the validation boundaries.

Buck downloads pinned dependencies and generates numerical resources without
requiring sibling source repositories. Blender supplies NumPy at installation;
the [component and packaging guide](../../build_defs/README.md) documents shared
dependency and private-package rules.

The documentation and radius fitter source are available as Buck2 artifacts.

```sh
buck2 build --remote-only //products/hdr-color-picker-blender:readme \
  //products/hdr-color-picker-blender:display_contract \
  //products/hdr-color-picker-blender:assurance \
  //libraries/hdr-color-picker-core:radius_fit_source \
  //:architecture --show-output
```

The original saturation-radius fit is reproducible with Buck2.

```sh
buck2 build --remote-only //libraries/hdr-color-picker-core:radius_fit
```
