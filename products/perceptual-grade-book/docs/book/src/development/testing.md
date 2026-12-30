# Testing Perceptual Grade

Use Buck2 remote execution from the repository root. Choose focused test
targets that exercise the changed product contract.

## DCTL, fitter and reference model

The Resolve numerical tests compare the compiled float32 transform with
the float64 PG 0.1.1 model. Check Open Forward, Open Inverse and the three
forward gamut modes. Exercise both Density limits and Clip Negative.
The quality report separates float32 implementation error from float64
round-trip error. Blender tests use public fixtures from that same
float64 model to compare prepared Grades, isolated stages, signed XYZ
and forward-only Output. These checks use synthetic inputs and require
no training images.

```sh
buck2 test --remote-only \
  //products/perceptual-grade-dctl/tests:numerical \
  //libraries/perceptual-grade-lut-fit:pg011_reference_tests \
  //products/perceptual-grade-blender/tests:dctl_pg01_parity
buck2 build --remote-only //products/perceptual-grade-blender:pg01_proof
```

Resolve GPU execution and its localized controls require verification in Resolve.

## Blender extension

Blender checks are organized by behavior in
`products/perceptual-grade-blender/tests/BUCK`. Numerical tests cover
prepared settings and color resolution. Policy and runtime tests cover event
transitions, publication, lifecycle, capture freshness, and rollback. Native
tests inspect generated node templates and evaluated graphs. Installed tests
exercise the packaged extension in Blender, including Shader and Compositor
paths where applicable.

Examples of focused target groups include:

```sh
buck2 test --remote-only \
  //products/perceptual-grade-blender/tests:preparation \
  //products/perceptual-grade-blender/tests:warp6 \
  //products/perceptual-grade-blender/tests:policy_bank_publication \
  //products/perceptual-grade-blender/tests:preparation_runtime \
  //products/perceptual-grade-blender/tests:node_templates
buck2 test --remote-only \
  //products/perceptual-grade-blender/tests:technical_report_audit \
  //products/perceptual-grade-blender/tests:handbook_audit
```

Installed tests establish behavior for the Blender versions and execution
profiles they name. They do not imply compatibility with every Blender build,
render device, or color-management configuration. Record the tested host,
working space, render method, precision, and device for a host-specific result.

## Books and publication

The report audit checks chapter coverage, evidence paths, policy anchors, and
source comments. The handbook audit checks the built site and print exports
against the manual's supported scope. Book tests cover assembly, local links,
generated media, archive contents, and publication safety.

Build the site and print outputs with the targets in the
[book product README](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-book/README.md).
Use the report and handbook audit targets after changing a chapter, anchor,
generated asset, or publication contract. Publish only after reviewing the
built site and the outputs relevant to the change.
