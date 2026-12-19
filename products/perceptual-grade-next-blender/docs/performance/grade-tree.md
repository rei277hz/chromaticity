# Grade node tree benchmark

The benchmark runs the packaged extension in separate background Blender sessions
for Shader and Compositor. Each shared Grade starts from a fixed
Linear Rec.709 reference. Output remains at its node defaults because
these measurements require an edit that prepares and publishes a Grade. Each case changes
one authored control and measures five edits from that same reference. The
report includes the reference settings and edit values.

## Direct cone decoding in Blender 5.2.6

The generated Grade templates now pass the closed cone responses straight
to the physical inverse. This saves 83 nodes per tree compared with
`2f9cd3a16b20`. The decoder saves 79 nodes after checking all three
response magnitudes independently. Reusing the cone signs saves four
more at entry. The first use of the scaled opponent pair moved from Warp
to Linear, shifting two nodes between those counts.

| Production tree | Previous total | Direct total | Previous decode | Direct decode |
| --- | ---: | ---: | ---: | ---: |
| Shader | 917 | 834 | 211 | 132 |
| Compositor | 862 | 779 | 205 | 126 |

Rebuild `//products/perceptual-grade-next-blender:node_templates[report]`
with `buck2 build --remote-only --show-output`. The lengths of the arrays
in `grade_node_attribution` give the counts after pruning. Timing and FPS
were outside this comparison.

### Experimental reductions

Each temporary variant used the same production interfaces, two parameter
banks and pruning rules. Savings are relative to direct decoding. Only the
direct decoder is in the extension.

| Experiment | Shader | Saved | Compositor | Saved |
| --- | ---: | ---: | ---: | ---: |
| Indexed Warp anchors | 761 | 73 | 722 | 57 |
| Vector RGB Output | 770 | 64 | 715 | 64 |
| Vector cone operations | 801 | 33 | 746 | 33 |
| All three | 664 | 170 | 625 | 154 |

- **Warp** sampled two adjacent records with nearest filtering and wrapped
  the last sector to the first. The number of image samplers fell from 60
  to 44 in Shader and from 30 to 22 in Compositor. Verify the seam and
  texel addressing at reduced precision before adopting this change.
- **Output** used vector powers and per-channel masks for the CMY shoulders.
  Check rounding close to the activation boundaries, especially for Affected Only.
- **Cone operations** used vector opening, closing and expansion. Keep the
  independent domain checks and test both signs at the response join and pole.

### Render comparison

Each variant and the direct decoder rendered 1,024 Linear Rec.709 samples
per tree with an active Grade. The samples covered signed HDR values, neutrals,
both signs of lightness near all six Warp sector boundaries and stepped alpha.
The five Output cases covered bypass, hard clipping, soft shoulders, extreme
mixed thresholds and Affected Only. The Compositor also received NaN, infinity
and a finite input large enough to round a closed response to the pole.

Cycles CPU, EEVEE and the GPU Compositor matched the direct decoder's RGB
exactly on these samples. The GPU paths used Mesa software rendering. In the
CPU Compositor, only vector Output and the combined variant differed, both
at the extreme thresholds. The peak per-pixel error was `1.85e-8`, measured
as `max(abs(variant - direct)) / (1 + max(abs(direct)))` across RGB.
All channels and decode margins agreed within absolute and relative
tolerances of `2e-6`. No variant changed decode validity, visible pixels
in Affected Only, alpha, or the magenta result for invalid inputs.

Against the Blender NumPy path, the peak error by the same measure was
`4.87e-6` on CPU and `7.19e-6` with Mesa for both production and prototypes.
That comparison covered valid pixels and excluded Affected Only.

## Read a run

- **Node counts.** Every surviving kernel node counts once, under the first
  construction phase that emitted it. Linear includes the appearance encoding,
  followed by Warp, Tone, Adaptance and Appearance. Separate counts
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
Neither result blocks CI. The current 8,192-byte bank has ample headroom.
Check its exact image shape, per-edit writes and reuse when reviewing a
change to parameter storage.

Two other measurements cover different parts of the workflow. The
`preview_fps_timing` report compares the reciprocal of p95 bank preparation
time with half the fastest observed Grade playback rate. A slow display
makes this diagnostic easier to satisfy. The manual `template_timing`
tests require at least a 5× median speedup over procedural creation.
That speedup applies to new trees. Ordinary edits reuse the existing tree.

## Compare and refresh

Build `//products/perceptual-grade-next-blender/tools/reports:grade_tree_benchmark`
with `--remote-only` and export its directory using `--out`. Use a fresh
`-c grade_tree_benchmark.run_id=<id>` for each independent measurement. The run
ID is included in the report and measurement action identity. Remote execution
may rerun the measurement even when its inputs and run ID are unchanged.

`report.md` summarizes the run and its differences from the checked-in
[reference](grade-tree-baseline.json). `report.json` retains the samples and
environment. Timing comparisons require a matching environment and workload.
Review node counts, image footprints, per-edit writes, and timing deltas
before updating the reference. After accepting the measurements, copy the
exported `baseline.json` to `products/perceptual-grade-next-blender/docs/performance/grade-tree-baseline.json`.
