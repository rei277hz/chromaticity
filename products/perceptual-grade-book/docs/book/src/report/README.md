# Technical Report

This report documents Perceptual Grade's A02_1000 model, host adapters
and development contracts. The reference in `libraries/perceptual-grade-lut-fit`
evaluates the same signed scene-linear transform used for fitting. The
[Resolve DCTL](development/architecture.md#resolve-dctl-product) and Blender
Next implement that model with 203-nit diffuse white and a shared 1,000-nit
Highlights landmark. Each adapter has its own precision and execution path.

The companion User Manual describes the Blender controls and Resolve node
setup. Both editions link the latest published packages, which may lag the
source design documented here.
[English manual](https://rei277hz.github.io/perceptual-grade/manual/en/index.html) ·
[简体中文用户手册](https://rei277hz.github.io/perceptual-grade/manual/zh-Hans/index.html)

`products/perceptual-grade-book/technical-report-audit.json` records chapter
scope, source and test evidence, and stable policy anchors. The report audit
checks chapter coverage and source references. Reviewers also verify that each
claim matches the implementation.

Submit [issues](https://github.com/rei277hz/perceptual-grade/issues) to the
downstream project and [pull requests](https://github.com/rei277hz/chromaticity/pulls)
to this development repository. Both books' GitHub toolbars link here.
