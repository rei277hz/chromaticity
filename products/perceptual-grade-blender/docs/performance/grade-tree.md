# Grade node tree benchmark

The benchmark runs the packaged extension in separate background Blender sessions
for Shader and Compositor. Each shared Grade starts from a fixed
Linear Rec.709 reference. Output remains at its node defaults because
these measurements require an edit that prepares and publishes a Grade. Each case changes
one authored control and measures five edits from that same reference. The
report includes the reference settings and edit values.

## PG 0.1.4 native graphs

The generated template report counts every live node, including Output
and validity checks. Pixel operations count scalar work downstream of
the pixel input before backend optimization. The CPU and GPU columns
are cost estimates. They do not measure rendering time.

| Native Grade graph | Nodes | Pixel operations | CPU weight | GPU weight |
| --- | ---: | ---: | ---: | ---: |
| Compositor | 620 | 732 | 1,430 | 1,112 |
| Shader | 647 | 771 | 1,477 | 1,175 |

The first signed JMh implementation used 698 and 726 nodes respectively.
Reusing the post-Exposure coordinates at Output, evaluating the cone
continuation as vector operations and preparing regional gain in the
existing parameter bank removed 91 nodes in each editor. Preserving
`J² + 50 M` in Warp Density adds 12 nodes and 14 scalar operations
in Shader. Compositor uses one more multiplication to keep HDR
intermediates in range in Auto. The two capacity lookups still read
six texels. PG 0.1.4 keeps the same node counts as PG 0.1.3. Gamut compression
adds one scalar operation per pixel and raises the estimated CPU and GPU
weights by 44 and 16 in each editor. The complete Stack
graphs use 556 and 519 nodes. A Stack encodes its interpolated RGB
before applying Output.

Reproduce the counts from the repository root.

```sh
buck2 build --remote-only '//products/perceptual-grade-blender:node_templates[report]' --show-output
```

## Historical PG 0.1 in Blender 5.2.6

The node counts, timings and saved baseline below predate signed JMh.
Use the current structure report to measure the signed JMh templates.

| Native graph | Nodes | Pixel operations | CPU weight | GPU weight |
| --- | ---: | ---: | ---: | ---: |
| Compositor | 811 | 972 | 1,957 | 1,511 |
| Shader | 839 | 1,007 | 1,999 | 1,567 |

Direct regional gain in raw saturation removes 55 nodes in each editor
and 61 scalar operations per pixel. The previous complete graphs with
[Relative Chroma](../kernel/OUTPUT.md) used 866 Compositor and 894 Shader
nodes. Output and validity still account for 358 Compositor nodes and
355 Shader nodes. Grade Stack uses the same
Output stage after LUT interpolation. Its complete graph has 605 nodes
in the Compositor and 568 in the Shader Editor.

Output evaluates capacity at the original and final lightness. Each
evaluation reads two primary-angle rows and one packed cell. This takes
six pixel-dependent texture lookups, down from 24. Output uses 456 scalar
operations per pixel, with CPU weight 887 and GPU weight 687, in either
editor. These figures estimate work before backend optimization.

In the installed PG 0.1 run (`grade_tree_benchmark.run_id=pg01-raw-saturation`),
the 12 controls each received five edits in each editor. The ranges
span the per-control medians, excluding scheduler waits, viewport
rendering and Gizmo plot delivery.

| Graph | Preparation | Edit through publication |
| --- | ---: | ---: |
| Compositor | 2.095–2.445 ms | 14.738–16.003 ms |
| Shader | 1.895–2.195 ms | 15.118–16.359 ms |

Publication used most of that time. Each edit wrote one 8,192-byte
parameter bank. All edits reused the 54,384-byte capacity image without
writing to it. The historical run used six controls, so the two timing
ranges describe different workloads.

## Historical comparison in Blender 5.2.6

The reference is revision `867be55facef`. Both revisions used the same
[operation counter](../../tools/generate_node_templates.py) on the generated
Grade templates, after pruning. For the reference measurement we added the
counter to a separate checkout and kept the original graph unchanged.

| Graph | Nodes | Per-pixel scalar operations | CPU estimate | GPU estimate |
| --- | ---: | ---: | ---: | ---: |
| Compositor reference | 779 | 758 | 1,641 | 1,211 |
| Compositor previous model | 537 | 610 | 1,206 | 942 |
| Reduction | 31.1% | 19.5% | 26.5% | 22.2% |
| Shader reference | 834 | 768 | 1,653 | 1,227 |
| Shader previous model | 568 | 645 | 1,248 | 998 |
| Reduction | 31.9% | 16.0% | 24.5% | 18.7% |

The earlier package test required every count to stay below the corresponding
reference. Halving both costs would have required at most 389 nodes and 379
scalar operations for Compositor, or 417 nodes and 384 operations for
Shader. Linear, chart decoding and Output together use 297 operations
in each graph, leaving 82 or 87 for all other stages under that target.

### Historical work by stage

| Stage | Compositor nodes | Compositor operations | Shader nodes | Shader operations |
| --- | ---: | ---: | ---: | ---: |
| Linear and chart encoding | 71 | 100 | 77 | 100 |
| Warp Hue and Density | 39 | 38 | 45 | 48 |
| Tone and shared H–K rescaling | 89 | 85 | 97 | 95 |
| Black Level | 17 | 16 | 17 | 16 |
| Toning | 67 | 84 | 71 | 94 |
| Saturation and Chroma Compression | 75 | 61 | 79 | 61 |
| Warp Exposure | 29 | 29 | 31 | 34 |
| Decode | 69 | 102 | 75 | 102 |
| Output and validity | 73 | 95 | 73 | 95 |
| Bank binding, endpoints and alpha | 8 | 0 | 3 | 0 |

The previous model shared one rescaling between Warp and Tone because Warp
preserved the magnitude that Tone read. The direction after Toning
stayed fixed through Saturation, Compression and Exposure. The previous graph
reused this direction and its eccentricity through decode. Its Output stage
chose the positive or negative shoulder width in each channel and
evaluated one vector expression. The [coefficient banks](../kernel/COLOR_TABLES.md)
still use two 8 KiB images and nearest reads of exact segment data.
The old parameter layout assigned 285 texels, including 257 samples
for Tone. The previous model assigned 73 texels in total. Four exact Tone segments
take eight texels for endpoints and coefficients. Preparation computes
these values directly from the controls, with no per-color grid sweep.

## Counting method

```sh
buck2 build --remote-only --show-output '//products/perceptual-grade-blender:node_templates[report]'
```

`grade_work` reports totals for the whole tree and for nodes downstream
of pixel Color or Alpha. The latter excludes uniform settings and bank
selection work independent of the pixel. Dynamic texture reads count
once per sample. Scalar arithmetic counts once per lane, multiply-add
twice, a three-lane dot product five times, and a binary selection once
per lane. Packing, unpacking and wiring are free in this model. A vector
operation can reduce node count while leaving the scalar work unchanged.

The weights follow the [fit cost model](../../../../libraries/perceptual-grade-lut-fit/src/warp_cost.py).

| Operation | CPU | GPU |
| --- | ---: | ---: |
| Arithmetic | 1 | 1 |
| Texture lookup | 2 | 4 |
| Division or modulo | 6 | 4 |
| Square root | 4 | 4 |
| Exponential or logarithm | 12 | 4 |
| General power | 24 | 10 |
| Trigonometric | 16 | 8 |
| Inverse trigonometric | 24 | 16 |

These estimates precede compiler optimization. Throughput depends on
the backend, texture cache behavior and hardware. Measure playback
and render time independently.

## Historical installed preparation times

In the [Blender 5.2.6 benchmark](grade-tree-baseline.json), each of six
controls was edited five times per tree. The ranges below span the six
per-control medians. Each edit wrote one 8,192-byte bank, with no image
replacements. This run measures the installed extension on the Linux
worker. The old benchmark used a different Blender build and control set,
so a timing speedup cannot be inferred from the two runs.

| Graph | Preparation | Edit through publication |
| --- | ---: | ---: |
| Compositor | 2.13–2.47 ms | 9.60–10.48 ms |
| Shader | 2.46–2.90 ms | 12.20–13.70 ms |

## Read a run

- **Node counts.** Every surviving kernel node counts once, under the first
  construction phase that emitted it. Linear includes the appearance encoding,
  followed by the open stages in the table above. Separate counts
  cover parameter binding, group endpoints, decode, RGB Output and alpha
  restoration. Scope capture adds no nodes to the resident Grade kernel.
- **Helper bytes.** Each of the two banks holds one 512 × 1 RGBA32F
  parameter image. Each image occupies 8,192 bytes of raw pixel storage.
  An edit can change
  the active payload by writing into an existing image. The report distinguishes
  payload changes, bytes written, time spent writing and packing, and replacement
  of a Blender Image datablock. The byte counts describe RGBA32F pixel storage.
- **Timing.** Edit, preparation, publication, and total durations are reported
  as medians for each control. The total spans the confirmed RNA setting edit
  through publication of its current node tree, with scheduler waits excluded.
  Helper preparation, write, and pack times describe work within these phases.
  Preparation components can overlap. Viewport redraw, Viewer evaluation, and
  Gizmo plot delivery fall outside the timed interval.

## Interpreting the budgets

The report checks each complete Grade tree against a strict limit of
1,000 nodes and each mutable bank against a strict limit of 10 MiB.
CI enforces the node limit and checks the open graph and Output
separately. The Output budgets use the measured values above. The bank
size limit is diagnostic.
Check its exact image shape, per-edit writes and reuse when reviewing a
change to parameter storage.

Two other measurements cover different parts of the workflow. The
`preview_fps_timing` report compares the reciprocal of p95 bank preparation
time with half the fastest observed Grade playback rate. A slow display
makes this diagnostic easier to satisfy. The manual `template_timing`
tests require at least a 5× median speedup over procedural creation.
That speedup applies to new trees. Ordinary edits reuse the existing tree.

## Compare and refresh

Build `//products/perceptual-grade-blender/tools/reports:grade_tree_benchmark`
with `--remote-only` and export its directory using `--out`. Use a fresh
`-c grade_tree_benchmark.run_id=<id>` for each independent measurement. The run
ID is included in the report and measurement action identity. Remote execution
may rerun the measurement even when its inputs and run ID are unchanged.

`report.md` summarizes the run and its differences from the checked-in
[reference](grade-tree-baseline.json). `report.json` retains the samples and
environment. Timing comparisons require a matching environment and workload.
Review node counts, image footprints, per-edit writes, and timing deltas
before updating the reference. After accepting the measurements, copy the
exported `baseline.json` to `products/perceptual-grade-blender/docs/performance/grade-tree-baseline.json`.
