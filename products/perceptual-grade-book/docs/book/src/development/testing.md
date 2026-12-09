# Testing Perceptual Grade

Run the Next Blender targets from the repository root with Buck2 remote
execution. Choose the tests that exercise the changed contract.

## Shared model and DCTL sources

The `preparation` target includes `test_dctl_parity.py`. A compiled test host
runs the seven generated DCTLs in order, with float32 values at each stage
boundary. The test compares final XYZ D65 with the reference model and the
open-range Blender CPU evaluation used by Stack baking (`forward_rgb_open`).
It runs the Blender calculation in Linear Rec.709, Linear Rec.2020 and ACEScg,
converts each result back to XYZ, and checks exact alpha passthrough.

The samples include black, mixed-sign XYZ and positive and negative HDR.
The test covers the source defaults and a grade with all six stages active
at three Appearance crossover widths. For each pixel, the largest absolute
XYZ component error may be at most 0.1% of that pixel's largest absolute DCTL
output component, with an absolute tolerance floor of \(10^{-7}\). Native
Blender tests exercise the generated node graph and the standalone Grade's AP1
output guard. Resolve GPU execution and its localized controls require
verification in Resolve.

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
