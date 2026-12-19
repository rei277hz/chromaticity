# Testing Perceptual Grade

Use Buck2 remote execution from the repository root. Choose focused test
targets that exercise the changed product contract.

## DCTL, fitter and reference model

The Resolve numerical tests compile the generated DCTLs and compare the
float32 results with float64 calculations. They exercise the six common
stages followed by one XYZ Output stage. Check the independent RGB shoulders in each of the
three gamuts, the default hard limit and the open-range bypass. The Warp
tests cover Exposure across the hue seam, near neutral and at high saturation.
The LUT fitter tests compare the differentiable model with reference replay.

```sh
buck2 test --remote-only \
  //products/perceptual-grade-dctl/tests:numerical \
  //libraries/perceptual-grade-reference/tests:warp6 \
  //libraries/perceptual-grade-reference/tests:output \
  //libraries/perceptual-grade-lut-fit:tests
```

Resolve GPU execution and its localized controls require verification in Resolve.

## Blender extension

Blender checks are organized by behavior in
`products/perceptual-grade-next-blender/tests/BUCK`. Numerical tests cover
prepared settings and color resolution. Policy and runtime tests cover event
transitions, publication, lifecycle, capture freshness, and rollback. Native
tests inspect generated node templates and evaluated graphs. Installed tests
exercise the packaged extension in Blender, including Shader and Compositor
paths where applicable.

Examples of focused target groups include:

```sh
buck2 test --remote-only \
  //products/perceptual-grade-next-blender/tests:preparation \
  //products/perceptual-grade-next-blender/tests:warp6 \
  //products/perceptual-grade-next-blender/tests:policy_bank_publication \
  //products/perceptual-grade-next-blender/tests:preparation_runtime \
  //products/perceptual-grade-next-blender/tests:node_templates
buck2 test --remote-only \
  //products/perceptual-grade-next-blender/tests:technical_report_audit \
  //products/perceptual-grade-next-blender/tests:handbook_audit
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
