# Grade node tree benchmark

The benchmark runs the packaged extension in separate background Blender sessions
for Shader and Compositor. Each shared Grade starts from a fixed, non-neutral
Linear Rec.709 reference with Tone and Color controls active. Each case changes
one authored control and measures five edits from that same reference. The
report includes the reference settings and edit values.

## Read a run

- **Node counts.** Every surviving kernel node counts once, under the first
  construction phase that emitted it. Linear includes the appearance encoding,
  Tone includes Unified Chroma, and the Stage 3 Color aggregate includes Warp,
  Adaptance, Scale, chart-state conversion, and H-K repair. A separate detail
  table splits that aggregate into Web, Adaptance, Scale, chart state, H-K
  repair, and remaining Color nodes. Separate counts cover parameter binding
  setup, group endpoints, output projection and guarding, alpha restoration,
  and scope support. The Gizmo captures the Grade input and computes the
  vectorscope, Tone histogram, and appearance distribution from that capture.
  Opening it adds zero nodes to the resident Grade kernel. Its temporary
  capture graph belongs to the isolated capture worker.
- **Helper bytes.** Each row gives the role, bank, dimensions, format, and raw
  pixel bytes. The two mutable banks each hold parameter, Web, Web toe, and
  Adaptance images. The fixed output boundary and Adaptance inverse lookup
  each have one image per Grade kernel, shared by both banks. The inverse
  lookup comes from the generated template and needs no preparation on edits.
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
