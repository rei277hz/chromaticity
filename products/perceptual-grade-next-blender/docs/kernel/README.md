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
topology and owned resources. Manifest schema 16, marker v17, kernel schema 23
and parameter schema 22 identify the current graphs. Private Output inputs
carry node settings across both live and Bake wrapper groups.

## Verification

From the repository root, use the product's Buck targets.

```sh
buck2 build --remote-only //products/perceptual-grade-next-blender:{verify_policies,extension}
buck2 test --remote-only --keep-going \
  //products/perceptual-grade-next-blender/tests:{preparation,output,stack_cpu,stack_gpu,stack_shader,lut} \
  //products/perceptual-grade-next-blender/tests:{node_templates,template_receipts,compositor_validity,persistent} \
  //products/perceptual-grade-next-blender/tests:template_parity_{shader,compositor}_{grade,stack}
```

See the [Gizmo checklist](../../CHECKLIST.md) for installed tests. The
[archived measurements](EVIDENCE.md) and [gate review](GATE_REVIEW.md)
describe retired kernels and cannot establish current accuracy.
