# Perceptual Grade native nodes

Linear, Warp, Tone, Adaptance and Appearance produce an open Grade. The
native graph decodes it into the scene working space. Each node then applies
[RGB Output](OUTPUT.md). Stack entries exchange open color in either
direction, with a single final Output after interpolation.

## Prepared data and publication

The portable [preparer](../../src/kernel/prepare.py) derives immutable
parameters from a Grade snapshot. The [parameter bank](COLOR_TABLES.md)
holds the Tone table, conversion matrices and Grade controls. Two banks
allow publication to validate the inactive image before switching readers.
The selected bank and kernel are checked on file load and before rendering.

The Buck generator builds Shader and Compositor templates in advance.
[Runtime binding](../../src/kernel/node_templates.py) validates the manifest,
topology and owned resources. Manifest schema 18, marker v20, kernel schema 26
and parameter schema 25 identify the current graphs. Private Output inputs
carry node settings across both live and Bake wrapper groups.

## Adaptance

At absolute post-Tone lightness `|J_A|`, interpolate four a/b targets at
the Tone output anchors. Fade linearly from zero at black to the first
target and hold the last target above Highlights. Forward adds this vector
to the opponent pair. Because signed lightness stays unchanged, the CPU
and GPU Stack inverses recover the input by subtracting the same vector.

## Verification

From the repository root, use the product's Buck targets.

```sh
buck2 build --remote-only //products/perceptual-grade-next-blender:{verify_policies,extension}
buck2 test --remote-only --keep-going \
  //products/perceptual-grade-next-blender/tests:{preparation,output,stack_cpu,stack_gpu,stack_shader,lut} \
  //products/perceptual-grade-next-blender/tests:{node_templates,template_receipts,compositor_validity,persistent} \
  //products/perceptual-grade-next-blender/tests:template_parity_{shader,compositor}_{grade,stack}
```

See the [Gizmo checklist](../../CHECKLIST.md) for installed tests and the
[Grade tree benchmark](../performance/grade-tree.md) for node counts,
image sizes and edit timings. Template parity checks the generated assets
against the emitter. It does not establish a full HDR error bound.
