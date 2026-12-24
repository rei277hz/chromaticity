# Testing Perceptual Grade

Use Buck2 remote execution from the repository root. Choose focused test
targets that exercise the changed product contract.

## DCTL, fitter and reference model

The Resolve numerical tests compare the compiled float32 transform with
the float64 A02 fit model using the fixed 1,000-nit highlight anchor.
Check Open Forward, Open Inverse, and the three forward gamut modes.
Exercise the shared Limit with distinct cyan, magenta and yellow thresholds.
The Blender tests compare prepared Grades with the analytic reference,
including the signed XYZ path and the separate RGB Output. Public fixtures are generated from the
same float64 grade used in fitting. The independent nine-look study replays
private charts with photographic and uniform weights. It measures normalized
AP1 reconstruction error against a fixed 2 × 10⁻⁸ limit. That study has a
different sample population from the public product parity checks.
The current frozen replay passes 17 of 18 fits. The uniform open Fuji 8547
fit exceeds the limit at 38 AP1 samples and 10 Hue and Density probes.
See the [study results](https://github.com/rei277hz/chromaticity/blob/main/libraries/perceptual-grade-lut-fit/README.md#numerical-soundness) for the full verdict.

```sh
buck2 test --remote-only \
  //products/perceptual-grade-dctl/tests:numerical \
  //libraries/perceptual-grade-lut-fit:a02_reference_tests \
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
