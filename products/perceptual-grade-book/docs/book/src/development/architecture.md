# Architecture and runtime

The Blender extension prepares and publishes native node resources from
Grade settings. Resolve runs PG 0.1 in a single DCTL. Both
products work with signed modCAM16 coordinates and a 203-nit D65 reference.

![Perceptual Grade model, Blender runtime, and Resolve DCTL flow](../assets/illustrations/runtime-flow.svg)

<p class="figure-caption">Blender prepares current Grade resources for native evaluation and diagnostics. Resolve runs one localized transform with a scene-linear XYZ D65 boundary.</p>

## Model boundaries

`libraries/perceptual-grade-lut-fit` owns PG 0.1, the grading model for
product version 0.2.0. Its `pg01_spec` declares physical controls and
landmarks. Its float64 `pg01_reference` maps physical
settings to the same grading functions used by the fitter. Public probes
include isolated stage edits, hue seams, signed HDR colors, forward and
inverse grades and all three Output gamuts. They require no training images.

The [operation order](#resolve-dctl-product) applies to both products.
Blender uses a native Grade graph or a complete Stack LUT. The DCTL
evaluates the equations directly. Parity checks compare each implementation
with the common float64 model.

Blender applies Output in the scene working space. Stack entries exchange
open-range RGB and apply the Stack's Output settings once to the final result.
Resolve defaults to an open grade. Its three forward gamut modes apply Output
inside the same node after the open grade.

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

The consuming node owns its static Output settings, including when the node
has no linked Grade or enabled entries. They are bound through private inputs.
Bake and scope capture track them separately from Grade preparation.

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

Install one language edition, English or Simplified Chinese. Both files accept
and return scene-linear XYZ D65 with Y = 1 at 203 nits. In forward mode the
following operations execute within one transform.

| Operation | Effect |
|---|---|
| Linear | Apply the XYZ matrix and exposure, then enter the open appearance chart |
| Hue and Density | Map six hue anchors and six midpoints, preserving H–K brightness |
| Tone | Map H–K magnitude through a monotone rational quadratic spline with adjustable contrast at Low Midtones, Midtones and White |
| Regional Saturation | Apply a lightness-weighted gain in stops to raw saturation at fixed hue and H–K magnitude |
| Black Level | Lift black with a fade to zero at ±55 J_A |
| Toning | Shift cone opponents at five lightness anchors, from 9.5 stops below white to 1,000 nits |
| Saturation | Apply contrast around a fixed raw modCAM16 saturation pivot, then scale chroma in stops |
| Warp Exposure | Interpolate by final hue and protect neutrals |
| Optional Output | Compress relative chroma for AP1, Rec.2020 or Rec.709, adjust lightness with Density, then optionally clip negative RGB after decoding |

The DCTL applies compression in the open chart. It reads the same capacity
table at the incoming and adjusted lightness, retaining the compressed
fraction at the new lightness. The final result is linear XYZ D65 in every mode.

`products/perceptual-grade-dctl/BUCK` declares the source tree, locale catalogs,
generator, outputs, and conformance targets. `src/` holds the shared DCTL
fragments and localized labels. The generator combines them with the shared
control specification to produce Resolve's
entry points and localized controls. The test harness compiles the generated
sources and checks interfaces, portability, numerical behavior, and ordering
against independent calculations.

Open Inverse reverses the open operations, including Linear. Output
can discard information and has no inverse. Apply any display rendering in
a separate node.

## Change ownership

Put a behavior change in the product feature that owns it. Keep shared runtime
primitives host-neutral and extract them when multiple features need the same
contract. Update the matching model and product tests when an adapter changes
observable behavior. Build and
validation commands are documented in [Building, testing and provenance](building.md).
