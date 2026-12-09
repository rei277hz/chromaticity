# Architecture and runtime

Perceptual Grade has one analytic model and two product adapters. The
reference library defines the grading equations and inverse contract. The
Blender extension prepares and publishes native node resources, while the
Resolve product generates an ordered chain of DCTLs. The adapters keep host
constraints at their boundaries and use the model as the mathematical source
of truth.

![Perceptual Grade model, Blender runtime, and Resolve DCTL flow](../assets/illustrations/runtime-flow.svg)

<p class="figure-caption">The reference model feeds two product paths. Blender prepares current Grade resources for native evaluation and diagnostics. Resolve builds localized DCTL stages that execute serially in a node chain.</p>

## Shared model boundary

`libraries/perceptual-grade-reference` owns the analytic forward transform,
its inverse, and the numerical contracts used by the products. Product-specific
code handles authoring, host graph construction, storage, and execution. Tests
compare those adapters with the reference at the boundaries each product
supports.

Both products evaluate Linear, cone encoding, Warp, Tone, Adaptance,
Appearance and Output in that order. Blender uses a native Grade graph or a
complete Stack LUT. Resolve converts scene-linear XYZ D65 to signed cone
responses and returns XYZ D65 after Output repair and effects.

Standalone Blender Grades project out-of-range results into the linear ACEScg
(AP1) cube from 0 to 1024 per channel before converting to the scene working
space. Blender Stack entries and the default reference model use an open-range
decode. Resolve likewise preserves signed and HDR values in its XYZ output.

## Blender runtime

| Area | Owner | Responsibility |
|---|---|---|
| Composition and public API | `src/__init__.py`, `src/application.py` | Add-on registration, shared callback router, feature startup, and ordered shutdown |
| Host callbacks | `src/host/callbacks.py` | Feature-owned Blender handlers and timers, with retryable removal |
| Grade | `src/features/grade/` | Authoritative settings, color authoring, preparation, parameter-bank publication, and native Grade and Stack nodes |
| Bake | `src/features/bake/` | Route eligibility, freshness, capture jobs, image publication, and graph wrappers |
| Vectorscope | `src/features/vectorscope/` | Capture demand, source routes, freshness, analysis, editor interaction, and drawing |
| Gestures | `src/features/interaction/` | Shared gesture admission and coordination for Grade controls and the Gizmo |
| Shared runtime | `src/runtime/` | Reusable lifecycle, worker, resource, image-publication, and capture primitives |
| Numerical preparation | `src/kernel/` | Settings resolution, model preparation, runtime template binding, and kernel interfaces |

The composition root constructs one `HostCallbackRouter` and passes it into
Grade registration. Each feature registers callbacks under its own owner key.
The application coordinates feature shutdown and keeps retry state when host
cleanup fails. Feature callbacks own their response to Blender events; the
router owns callback installation and removal.

Grade settings are authoritative. Preparation derives complete immutable
resources from a settings snapshot. Publication stages every required role in
an inactive parameter bank, validates the receipts, then switches the shared
selector. Native graphs bind the prepared data through fixed templates. Render
preflight reconciles the current settings with the installed kernel before
evaluation. A current failure selects the visible error path and
alpha-preserving magenta output.

Bake and Vectorscope share capture primitives and a graph walker that supplies
source observations and fingerprints. Bake freezes a supported input and
settings snapshot for its worker. Vectorscope captures the Grade input and
retains samples for later analysis. Each feature decides when its source is
eligible, whether a result is fresh, and which results it may publish.

One host-thread scheduler admits renders, lifecycle recovery, Grade image
previews, plots, consistency work, and Bake. Its ordering is exact render
preflight, lifecycle work, a bounded Grade image-preview service turn, plots
and only their required promoted consistency, ordinary consistency, then
Bake. A waiting plot receives a turn after the preview's 100 ms service
window, before that preview resumes, unless render or lifecycle work is ready.
Foreground plots win ties, followed by the newest request. The scheduler
dispatches work on Blender's main thread. Feature owners manage the workers
and consume their completion receipts.

Appearance Distribution and the Tone Curve histogram share an evaluation
of the final Grade on cached input pixels. Changes to the Grade trigger
a fresh evaluation using those cached input pixels. GPU capture resources are released before a CPU worker computes
the plots. A scheduler poll on Blender's main thread delivers the completed
result to the scope policy for publication.

Policy modules reduce events into state and authorized effects. Runtime
adapters execute those effects against Blender and return receipts where later
decisions depend on completion. This keeps transitions host-free and leaves
external mutations in the effect consumers. The policy chapter documents the
individual lifecycle contracts.

## Resolve DCTL product

The DCTL build assembles shared `.dctlh` fragments with localized control
declarations. Its default product target emits seven English DCTL files and
seven Simplified Chinese DCTL files.

| Position | DCTL | Boundary |
|---|---|---|
| 1 | Linear | Scene-linear XYZ D65 adjustments |
| 1B | XYZ Input | XYZ D65 to signed cone responses |
| 2 | Cone Warp | Six fixed hue anchors with linearly interpolated Exposure and two-axis opponent transforms |
| 3 | Cone Tone | H–K-aware tone curve and black compression |
| 4 | Cone Adaptation | Four tonal a/b targets, interpolated by the magnitude of post-Tone achromatic lightness |
| 5 | Cone Appearance | Muted Gain, Saturation Contrast and Pivot, Shadow and Highlight Chroma, C Tone Crossover and Width |
| 6 | XYZ Output | H–K repair, Subtractive Density, optional saturation compression, and decode to scene-linear XYZ D65 |

`products/perceptual-grade-dctl/BUCK` declares the source tree, locale catalogs,
generator, outputs, and conformance targets. `src/` holds the shared DCTL
fragments and UI specification. The generator combines them into Resolve's
entry points and localized controls. The test harness compiles the generated
sources and checks interfaces, portability, numerical behavior, and ordering
against independent calculations.

Resolve users place the seven DCTL files on serial nodes in the listed order.
Its input and output boundaries accept scene-linear XYZ D65. XYZ Output performs
H–K repair, applies Subtractive Density to achromatic lightness, then optionally
compresses saturation before decoding. Standalone Tone and Color J/C and
prototype variants have explicit opt-in build targets. The original five-file
workflow is available from `:dctl_legacy`.

## Change ownership

Put a behavior change in the product feature that owns it. Keep shared runtime
primitives host-neutral and extract them when multiple features need the same
contract. Keep the analytic equations in the reference library, and update the
matching product tests when an adapter changes observable behavior. Build and
validation commands are documented in [Building, testing and provenance](building.md).
