# Blender runtime policies

<a id="grade-policy.overview"></a>

This chapter documents the Blender runtime policy layer in
`products/perceptual-grade-blender`. The policies are host-free Python:
they observe facts from Blender or a worker, reduce one event at a time, and
return effects for a runtime consumer to perform. They do not call Blender,
start threads, write images, or send process commands themselves.

Each machine is a small protocol:

```text
state + event -> policy.step(...) -> new state + effects
```

An effect is the policy's authorization for one external operation. The runtime
executes it. When completion affects later decisions, an operation receipt
returns as the next event; synchronous authoring admission needs no completion
event. This keeps transitions testable while making the side-effect boundary
explicit.

![The policy and effect-consumer boundary](../assets/illustrations/grade-policy/00-policy-layer.svg)

<p class="figure-caption">Grade settings remain authoritative. Runtime observations enter a pure reducer. Its effects authorize adapter operations, and receipts return as events.</p>

## What a policy stores

<a id="grade-policy.contract"></a>

The design goal is to store independent facts and derive readiness from them.
The simplification candidates below identify places where the implementation
still duplicates facts or phases. A signature is an immutable correlation key
for a request. Job IDs and observer tokens distinguish receipts whose lifetimes
must not be confused. The render gate correlates publication through the exact
active ticket and its exclusive scope. Absence is `None`; an empty string is
never a stand-in for "no demand".

The common safety rules are:

* Correlation checks govern receipts. Stale helper sessions, job IDs, and
  gesture tokens are ignored. Render publication requires the exact active
  ticket and matching scene and time inside its exclusive scope. During a
  gesture, a superseded node result may still become a preview. A node-owned
  Grade can also display a superseded full result from active timeline playback.
* One-shot completion receipts cannot complete the same slot twice. Declarative
  node output effects deliberately repeat on idempotent events so the consumer
  can reconcile host state; preview receipts can also repeat.
* A current failure clears the renderable installation and selects the visible
  error path. A stale failure cannot damage newer demand.
* The consumer executes effects in order and reports success or failure. Policy
  code never performs a best-effort side effect in an exception handler.

The `proofs/*_proof.py` modules describe these transition contracts and
examples. Invariant parses each module as restricted Python and checks the
declared properties against the Python source under their stated assumptions.
It does not prove Blender's native observations, image validity, thread
affinity, worker implementation, or collection bookkeeping. The runtime tests
and installed Blender tests cover those adapter premises.

Read an edge as **event or receipt [condition] / requested effect**; the condition
and effect are omitted when unnecessary. Each box represents one phase, or one
configuration of facts for a policy that has no phase field. Phase labels match
the implementation; configuration labels describe derived states rather than
additional stored flags. Sequential phases always have separate boxes.
`running` and `desired` abbreviate preparation signatures; `current` and
`pending` in the observer figure abbreviate tokens. For synchronous
transactions, `success` and `failed` abbreviate operation receipts.
Entering a synchronous operation phase requests its namesake effect; those
repeated effect names are omitted from edges. A semicolon separates alternative
events. The helper's operation effects are described in its lifecycle section.

A **double border** marks an absorbing state: later events cannot leave it.
Some policies name that phase `terminal`; others retain names such as `released`
or `closed`. Finality does not imply success. The publication transactions share
their `terminal` phase between successful and failed paths, and resource
retirement can finish without deleting anything. Ordinary states such as `idle`,
node `error`, and helper `failed` can still transition and have a single border.
The policy/effect-consumer overview above depicts data flow rather than states.

The figures emphasize lifecycle decisions; the prose describes correlation
checks, unchanged-state receipts, and less common transitions. Explanatory
notes and the numbered simplification candidates stay outside the boxes.

The sequence diagrams below follow those decisions through their effect
consumers and Blender operations. Time runs downward. `opt` encloses optional
work, `loop` repeated work, `alt` alternative paths, and `par` concurrent work.
The frames describe control flow rather than additional stored states. Related
policies share a sequence when they participate in the same interaction.

## Warp projection: certify each complete grade

<a id="grade-policy.warp-projection"></a>

The six primary destination hues must remain distinct and wind once
around the circle. Blender checks the angular gaps in both the authored
and float32 representations. Each gap must be at least 0.0001 degrees.
A midpoint lies between 5% and 95% of its destination interval, and all
primary and midpoint density gains are positive. These constraints let
the inverse locate a unique half-sector, recover the source hue and undo
the density gain. Warp Exposure runs after compression. Its common
positive gain preserves the ratio used by Neutral Protection.

![Blender Warp authoring](../assets/illustrations/grade-policy/10-warp-authoring-sequence.svg)

<p class="figure-caption">An edit supplies a complete candidate for the Warp certificate. The authored settings determine the resulting prepared Grade.</p>

## Preparation: latest demand, one worker

<a id="grade-policy.preparation"></a>

`src/policy/preparation.py` is used by `src/runtime/preparation.py`. Its state is
just `desired_signature` and `running_signature`. A request always replaces the
latest demand. If no work is running, the request also returns
`prepare_signature`; otherwise it waits for the current physical worker to
retire. A preview receipt publishes an intermediate result but does not free the
running slot. A final receipt for the running signature retires that slot and,
when a newer request exists, authorizes the newest successor.

![Latest-demand preparation scheduling](../assets/illustrations/grade-policy/01-preparation.svg)

<p class="figure-caption">A superseded success can still be delivered as a preview. A superseded failure is suppressed, and the latest demand is started after the old worker's final receipt.</p>

Progressive Stack preparation can publish an intermediate LUT while its worker
continues toward the final resolution. Direct Grade preparation produces one
full result. `src/policy/host_preparation.py` governs the physical Stack writer.
Preview delivery and cancellation keep the writer occupied. If closing the
writer fails, the runtime can deliver the failure while it retries retirement.
The slot remains blocked until close succeeds or the backend confirms shutdown.

The owning runtime also fences source lifetimes. `runtime/preparation.py`
coordinates the asynchronous Grade preparer and the main-thread-polled Stack
helper. The Grade preparer owns its worker pool. Withdrawing demand leaves the
physical slot occupied until the Grade work or Stack helper retires.
When a serial worker reaches a withdrawn request, it reports withdrawal.
If demand changes from A to B and back to A before that receipt arrives,
the coordinator starts A again after the old attempt retires.

The coordinator and host use the same replacement rule for staged receipts.
A late preview cannot overwrite a full result waiting for the same input.
Collection excludes removed readers and suppresses previews where only a
full result is allowed. Starting the next scheduled request waits for the
prior receipt and for frame reconciliation. A current reader can withdraw
redundant work. Frame evaluation also fences publication itself.

If the coordinator itself fails, it keeps the original exception and discards
undelivered preparations. Later requests and render waits report that cause.
The scheduler and the legacy timer both use `src/policy/preparation_failure.py`.
Once the publication gate admits a pass, the host withdraws queued work,
clears pending installations and installs error output on readable nodes.
Acknowledgement requires a complete scan and verified fallback groups for
every reader in the same lifecycle generation. A new unprotected reader
requires another pass. The failed coordinator stays unavailable for ordinary
requests. Active helper work remains owned and polled until retirement.

Each physical job records the playback session that requested it, or `None`
for ordinary requests. The job's preview and final receipts carry the
originating session to every subscriber. When a request reuses an already
prepared value from the cache, its new receipt carries that request's session.
Equal signatures share prepared values across sessions. The receipt's session
determines whether playback can display that value after the playhead has
moved on.

### Preparing one Grade snapshot

<a id="grade-policy.preparation-join"></a>

A worker prepares the complete six-stage Grade from one frozen settings
snapshot, including the full Tone table. After that worker returns, a second
executor call packs the prepared parameters into an immutable RGBA32F image.
Only then can the runtime deliver the Grade for publication.

Both executor calls are shielded. If the caller cancels, the preparation
slot stays occupied until the running operation returns. A failure in
numerical preparation skips image assembly. A packing failure also reaches
the caller before any installation can start.

## Central scheduling and recovery

<a id="grade-policy.scheduler"></a>

`src/policy/scheduler.py` defines the scalar priority contract used by
`src/runtime/scheduler.py`. The scheduler admits and orders host-thread work.
Feature owners still run their worker lanes and retain authority over source
signatures, publication, and rollback. Render preflight and lifecycle recovery
remain correctness work. Its priority order is exact render preflight,
lifecycle work, a direct Grade image-preview service turn, plots and their
required promoted consistency, ordinary consistency, then Bake. Plot
generations are latest-only. Foreground plots win ties, followed by the newest
request. Only consistency tasks required by the selected plot are promoted.

When a direct Grade image preview and a plot are both pending, the preview gets
a bounded 100 ms service window. New plot requests cannot displace the direct
Grade task during that window. A ready plot then receives a turn before the
preview resumes, unless render or lifecycle work is ready. The window bounds
scheduler preference. Image publication still depends on preparation and on
Blender permitting the write. A dependent Stack LUT task lists the affected
direct Grade publication tasks as prerequisites, so an edit reaches those
Grade nodes before their dependent Stack.

Initial extension enable uses a `starting` phase. It permits Grade consistency
and exact render work while fencing plot captures and manual Bake. The startup
task inventories project data after Blender releases its restricted
registration context, repairs Grade kernels, and then reconciles Bake output
selection. File load and undo use a stricter `recovering` phase. They discard
old task demand, repair Grade kernels before Bake output reconciliation, and
admit plots only after the saved project is coherent. Exact render preflight
can establish consistency for its own scene and frame during that fence.

When the scope has matching cached input pixels, its plot task can run while
Grade and Stack kernel updates are pending. On a cache miss, the scheduler can
promote the upstream consistency tasks needed for a fresh capture. The Live
Grade scopes section below follows both paths through analysis and publication.

The host scheduler advances one bounded unit at a time. A higher-priority task
may request cancellation at a worker checkpoint, while the feature owning the
physical operation continues polling until retirement. Failed owners remain
visible and retry with bounded backoff. Saving never serializes executor
queues. Load recovery discards plot demand and reconstructs consistency from
authoritative settings, receipts, and Bake provenance before accepting new
plots.

The application lifecycle uses `src/policy/application.py` to order partial
registration, rollback, shutdown, and timer retry. Grade observers, critical
render admission, scheduler dispatch, and receipt collection are separately
serviced so one observer failure cannot suppress unrelated authorized work.
`src/policy/compositor_probe.py` owns the timing probe's configuration,
playback, evaluation draining, restoration, and wrapper lease release. The
Blender adapter reports each native receipt to that same policy. During
measurement, frame reconciliation preserves the connected or isolated
inputs only while the leased topology, image and selected branch match.
A failed restoration remains pending. A confirmed file replacement lets
the probe discard obsolete native references. Neither policy proves native
API behavior or scheduler fairness. Runtime and installed tests check those
boundaries.

The scalar policy proof is paired with scheduler selection, coalescing,
startup and recovery admission, synchronous render dispatch, and source-scoped
preparation tests. Runtime ordering tests do not import Blender.

### Poll ownership and missing-poll regressions

A task must remain registered until its physical work retires or its result is
published. Removing a source's ordinary consistency task does not imply that a
running Stack LUT job has stopped. When its last source is forgotten, the
runtime registers a scheduler-owned retirement poll, cancels the orphaned job,
and keeps polling it until the GPU lane is released. A shared job stays with
its remaining source when only one subscriber is forgotten. The regression
tests are `test_forgotten_active_lut_job_gets_scheduler_owned_retirement_poll`
and `test_shared_lut_job_stays_with_remaining_source_after_first_source_forget`.

Vectorscope CPU analysis has the same poll-ownership requirement. Its Future
runs on the single-worker executor, but completion is observed and published
on Blender's main thread. If an in-flight analysis loses its scheduler task,
the next poll re-registers it. Lifecycle recovery retires obsolete analysis
without publishing it. The regression tests are
`test_poll_restores_scheduler_task_for_in_flight_analysis`,
`test_lifecycle_recovery_retires_stale_analysis_without_publication`, and
`test_pixel_analysis_runs_off_main_thread_and_publishes_on_main`.

## Node output policy

<a id="grade-policy.node-output"></a>

`src/features/grade/policy/node.py` is the per-node decision layer. The runtime creates and
updates it from `src/features/grade/host.py` and consumes its effects in `_consume_effects`. The
state records current demand, the installed signature and quality, whether a
gesture is active, the preparation correlation signature, and an optional
error. It does not store an `output_mode` flag. `output_mode()` derives one of
`current`, `preview`, `pending`, or `error`.

Only this predicate permits rendering:

```text
desired_signature == applied_signature
and desired_signature is not None
and applied_quality == "full"
and error is None
```

A new request may retain the last-good installation as a preview. A preparation
receipt authorizes a build; an installation receipt records the resulting kernel.
A current error removes the applied kernel from the policy state and selects
the fail-closed output. A later request clears that error and starts again;
`recovery_result` can also clear it when recovery installs a full result for
the current non-`None` signature.

The build consumer instantiates a native tree from the product's generated
`node_templates.blend` library and binds the prepared parameter banks or Stack
LUT. Its runtime index identifies the Shader/Compositor tree type, resource
slots, and expected structure. There is one Stack topology per tree type;
preview/final resolution, cube strides, and atlas-height scaling come from a
dedicated 1×1 RGBA32F runtime configuration image bound alongside the LUT and
working-space basis images.

The library contains a Grade kernel, a Stack kernel, and a private bake wrapper
for each of the two tree types, plus six pending/error fallbacks for their
supported interfaces. The build records each tree's node count, link count, and structure digest
in the shipped `kernel/node_templates.json` manifest. The installed extension
and its tests consume the same generated library and Stack shader.

Template loading introduces no independent policy machine. Append, binding,
validation, and cleanup execute only as consumers of existing installation,
bank-publication, and resource-retirement effects. A missing or incompatible
template is an installation failure and follows the existing visible-error
path. The asset contains topology and static data; Grade settings and prepared
payloads remain authoritative. File load and render preflight keep their
existing reconciliation obligations.

After appending a template and binding its runtime resources, the consumer
checks its structure against the manifest. Adoption, playback, and full
validation check that the two banks own distinct parameter images with valid
receipts. Playback requires both images to be clean and packed. Full validation
also checks the sampler wiring and reads the active bank's pixels. A fresh
socket-to-link index supports wiring checks without repeated scans of the
tree for each socket.

Both standalone Grade templates apply [Output](../theory/hk-guard.md)
in linear working RGB after decoding. Stack templates apply it after the
open result returns from the ACEScg grid. Each consuming node owns one
switch and seven static values. The node effect consumer binds those inputs
and checks their values on reconciliation.

The graph checks the source, chart and decoded RGB values, and the final
RGB against the strict bound `abs(x) < FLOAT_MAX`. NaN, infinity and values
at or beyond this bound select magenta. The graph bounds the unused operand
to zero on invalid pixels before mixing. Shader passes the separate alpha socket through.
Compositor restores source alpha after selecting the output color. These
per-pixel checks run inside the installed graph. A publication or installation
failure instead selects the node's error fallback.

The preparation signature identifies shared prepared Grade data; the desired
kernel signature can additionally identify the node's graph context. A current
preparation receipt must match both correlations. During a gesture, a superseded
success can update the preview. During forward or reverse playback, a node-owned
Grade can also preview a superseded full result when its originating session
matches the node's active session at delivery and installation. Stopping playback
closes that session and requests the selected frame. During playback, the frame
handler reconciles evaluated demand and offers a queued completion to the
publication gate before the next Viewer evaluation can start. Once current
full output exists, later receipts cannot replace it. A preview cannot
downgrade a full installation of the same signature.
`presentation` reissues the derived output policy without starting new work.
`gesture_begin` and `gesture_release` change only gesture participation; release
does not discard a retained preview. `request(None)` clears demand and the
applied kernel. `dispose` resets the entire lifecycle and emits only disposal,
without a presentation effect. The consumer fences subscriptions and releases
references through the resource policy.

The host shows a retained kernel as an updating preview. With no installed
kernel, pending presentation may use an identity placeholder. A current error
selects visible magenta output with alpha preserved; render preflight must not
release a frame with this error or with merely pending/preview output.

An ordinary pending or error group can replace a graph only after the
publication gate checks for native readers. A blocked replacement is retried
while its node record and demand still match. A later edit or lifecycle
change prevents the old effect from overwriting newer output.

Live Output changes and Stack installation share a synchronous reader
transaction in `src/features/grade/policy/delivery.py`. The adapter checks the
reader's ownership and graph admission before writing. It reads back the
binding before notifying consumers and checks it again after delivery.
An old request cannot roll back a newer owner's settings. Failed delivery
requires rollback and visible error output while the request still owns the
reader.

Shared Grade and Stack edits use the indexed consumers for ordinary updates.
If the index or a reader is unavailable, `reconciliation.py` retains a
revision for the pending scan. All readers must have accepted current demand
or verified error protection before that revision can settle. A newer edit
invalidates the earlier scan, including when the edit arrives during refresh.

The Compositor also waits for the Viewer. Each live scene and node pair
gets a new generation on publication, reattachment or return from Bake.
The Viewer policy checks each visible scene against the newest successful
evaluation's start snapshot. An incomplete scan preserves existing bindings
and keeps the node marked Updating. A failed request rolls back its own
changes only, and the retry receives a fresh generation.

![Node output and installation policy](../assets/illustrations/grade-policy/02-node.svg)

<p class="figure-caption">Presentation is derived from authoritative demand and installation facts. A stale receipt cannot replace a current result, and a preview is never render-ready.</p>

![Preparation and node output workflow](../assets/illustrations/grade-policy/01-preparation-node-sequence.svg)

<p class="figure-caption">A, B, and C are successive requests. Outside a gesture or playback, the node keeps its previous installation Z until C is ready. The optional intermediate receipt applies to progressive Stack preparation. Direct Grade skips that branch. Only A's final receipt releases its worker slot. A successful installation makes C current. A current failure selects magenta and preserves alpha.</p>

`stack_replace` and `grade_changed` are scalar observations. They may authorize
reconciliation, but they do not themselves change the node's kernel state. The
runtime owns ordered Stack membership and Grade lookup; this proof does not
prove those collections.

**Simplification candidate J2.** Rebuild observations return the same state and
add a `rebuild` permission to the resulting presentation effect. A stateless
policy helper could authorize that reconciliation while the lifecycle reducer
continues to own presentation. This is a possible organizational reduction,
not evidence of redundant stored state. Keep reconciliation behind an effect
consumer, including on these state-preserving transitions.

### Changing Grade ownership

<a id="grade-policy.conversion"></a>

Converting between shared and Per-Node Grades changes which object owns
settings and animation. The conversion policy checks the staged settings,
kernel, Output, connections and animation before migration and again before
source removal. Once removal has been authorized, confirmed source absence
commits the replacement even if its native deletion callback raised.
If the source survives, restoration must be verified before backup release.
Uncertain removal or failed restoration blocks the affected output and
preserves recovery data.

## Helper process lifecycle

<a id="grade-policy.helper"></a>

`src/policy/helper.py` governs one helper process and one physical work slot.
`runtime/execution.py` translates its effects into process and transport
operations. Protocol version 2 is shared by the host and worker through
`runtime/transport.py`. Each runtime launches once and creates a UUID session
and a random hello token. Both sides check the session on incoming frames.
The host checks the protocol version and token in the worker's `hello` before
dispatching the probe. A replacement runtime creates a fresh session, so it
can safely reuse numeric job IDs.

Startup proceeds from `stopped` to `starting`, then `probing` after `hello`, and
to `ready` only after a successful probe result matches `probe_id` and
`active_id`. The probe result is published and leaves the work slot idle.
Ordinary submissions are accepted afterward and dispatch through their own
submit transition. A preview for an ordinary active job publishes while its slot
remains occupied. A final result or cancellation retires that slot and can
dispatch the next queued job. A cancel request keeps the slot occupied until a
matching final receipt or physical exit. Timeout events carry the deadline
stage and have an effect only when that stage matches the current phase.

The adapter enumerates queued jobs in order. The policy keeps the first live
candidate other than the finishing owner. Before sending a command, dispatch
checks that the job is still queued, owns the slot and belongs to the probing
or ready phase.

![Helper process lifecycle](../assets/illustrations/grade-policy/03-helper.svg)

<p class="figure-caption">Shutdown escalates from a channel shutdown request to terminate, kill, and an explicitly unretired condition. Physical exit settles work before cleanup is attempted.</p>

![Helper process workflow](../assets/illustrations/grade-policy/03-helper-sequence.svg)

<p class="figure-caption">The process and transport perform only operations requested by helper effects. Cancellation leaves active work owned until its final receipt or physical exit. Shutdown deadlines control escalation; cleanup begins only after exit and completes through its own receipt.</p>

Failure or timeout moves a live process toward termination. A channel shutdown
uses `stopping`; a process without that transport uses `terminating`. Terminate
and kill timeouts lead to `unretired`, which keeps ownership visible rather than
pretending cleanup succeeded. After physical exit, one publication effect
settles the owned probe or job, and a separate queue effect cancels or fails
pending work. The policy enters `retiring`. Cleanup
may be retried; only a successful cleanup receipt reaches `closed` or `failed`.
Cleanup failure itself requests no new work; a later `shutdown` event requests
another cleanup attempt. `failed` can still become `closed` on shutdown, so
only `closed` has the absorbing-state border.

| Observation | Additional runtime detail |
|---|---|
| Shutdown during starting, probing, or ready | Enter `stopping` when a channel exists; otherwise `terminating`. Failure enters `terminating` directly. |
| Cancel the startup probe | Withdraw startup and shut down; a late successful probe cannot grant readiness. |
| Cancel active ordinary work | Send cancellation but retain the physical slot until a matching result/cancel receipt or exit. |
| Poll while the process lives | Authorize channel pumping, or listener acceptance during starting/stopping. No transport work after retirement. |
| EOF during normal operation | Enter the failure path. EOF during shutdown is insufficient evidence of process exit. |
| Timeout | Ignore a stale stage; escalate starting/stopping to termination, terminating to killing, and killing to unretired. |
| Planned exit, with no earlier error | Settle outstanding work as cancellation; otherwise preserve the first causal failure. |
| Shutdown after `failed` | Reach `closed`; cleanup already succeeded. |

## Production bank publication

<a id="grade-policy.bank-publication"></a>

One selector switches each native Grade kernel between two parameter banks.
Each bank contains one 512×1 RGBA32F image, or 8,192 bytes of pixel data.
The first 257 texels hold the Tone residual's value, slope, and curvature at
the endpoints of its 256 lookup cells.
The remaining used texels hold conversion matrices, Tone anchors and scalars,
stage flags, the six Warp anchors and Neutral Protection, the four
five Toning targets, and the Appearance controls. Output edits leave both banks untouched.

Publication stages the inactive image while readers use the active one.
Before selection, the consumer checks the parameter schema, the
`parameter` role, the dimensions, the packed state, and the content receipt.
If an inactive image has the expected receipt and its packed pixels match the
new payload, staging can reuse it. Otherwise the consumer rewrites, packs,
and verifies it. A fresh or repaired Grade initializes both banks. When a tree
needs replacement, the consumer appends its native template and binds both
images before reporting a clean staging result.

The consumer reads the selector back before delivery. Delivery invalidates
the selected image, records the bound generation, and dispatches installation
results to the affected nodes. It verifies the actual installation and
signature on each current reader, including a preview. It then requests compositor recalculation for
each consuming scene, including nested Grade users, by assigning the scene's
current `compositing_node_group` through its RNA setter.

![Production two-bank publication](../assets/illustrations/grade-policy/04-bank-publication.svg)

<p class="figure-caption">One selector publishes the parameter image for all six stages. An invalid active bank first closes output, then repairs both banks. A selection or delivery failure restores the old selector before failing closed.</p>

![Bank publication workflow](../assets/illustrations/grade-policy/04-bank-publication-sequence.svg)

<p class="figure-caption">The consumer verifies the staged parameter image before changing the selector. It appends and binds a native template only when the graph needs replacement. Failed selection or delivery restores the old selector before bounded failure-output closure retries.</p>

The reducer derives the candidate as `1 - active_bank` from a valid active
index. An invalid active image enters `repair_gate` and requests failure-output
closure. The host checks for a complete set of affected readers and reads
back each visible error group before repair. A confirmed closure enters
`stage` with the repair effect, which
rebuilds both banks. Ordinary staging enters the same phase and updates the
inactive bank.

A failed stage or unclean pack requests failure output. A selector readback or
delivery failure first attempts to restore the old selector and graph bindings.
If the original readers or lifecycle no longer authorize the transaction,
the policy stops it before it can overwrite a successor.
The reducer authorizes one retry at each closure phase. A second failed
closure reports `indeterminate`. Confirmed final closure reports
`failed_closed`, and successful delivery reports `committed`. All three
outcomes enter the same absorbing `terminal` phase.

At save time, `runtime/image_publication.py` consumes the bank policy's
packing decisions for generated dirty parameter images. Successful packing
requires both a packed file and a clean Image. Native errors propagate to
the save handler. This path leaves the selected bank and publication generation
as they were.

## Bake requests and managed output

<a id="grade-policy.bake"></a>

Bake is a separate production transaction for the shared Grade and Grade Stack
nodes. Per-Node Grade nodes deliberately have no bake controls: their purpose is
animated, key-framed adjustment, so turning those values into a static image
would discard the workflow they represent. Shader and Compositor Grade/Stack
nodes use the same policy and manager, while each node owns a private wrapper
around its live kernel and its own baked-output selector.

`src/features/bake/controller.py` coordinates the Blender Image transaction,
source observations, and output selection. It retries deferred selector
changes under the graph gate, including changes on nodes without a receipt.

`src/features/bake/policy/bake.py` stores the request phase and optional request signature.
The signature correlates the accepted request until retirement or withdrawal.
Restoration and containment retain the transaction's recovery data independently
of that signature. Terminal effects carry errors for the manager to
report. A successful request follows
`idle -> queued -> checking -> freezing -> frozen -> running -> ready -> publishing -> activating -> terminal`.
`cancelling` is entered when a running helper must be withdrawn. A request is
accepted only with a non-empty signature, a free queue slot, and no other
request for that node. `can_enqueue()` is a stateless predicate over queue
capacity and per-node ownership. Queued, running, and deferred-publication
requests together are bounded at eight. At click time the manager accepts
the route and source revision. Preparation requests consistency, and a later
turn verifies the live graph under admission immediately before freezing the
scene. That verification checks full-quality kernels, the actual output
selectors, ordinary output outside inspection, and the current input sources.
The adapter checks the observations again after freezing. Only a matching
snapshot can reach `frozen`, and the helper starts after a final signature check.
Cooperative pause retains an eligible frozen snapshot until the old helper
retires. Each request has a unique artifact directory containing `bake.exr`.

The manager alternates regular work and publication or recovery when both
need service. A later request can pass a blocked one only when their
destinations and inputs are known to be independent.

The manager associates later policy events with their accepted request. Node
deletion withdraws the accepted request by its saved identity, so retirement
can proceed after Blender invalidates the node wrapper. The execution runtime
correlates helper receipts by session and job ID, and the
manager checks the returned signature before reporting completion. The policy
compares the current source signature at completion, publication, and
activation. Dependency generations still contribute to freshness checks. A
successful completion whose route has changed is discarded, and a queued result
is retired without touching the image. Changes during a helper run request
cancellation. Load, undo, and frame lifecycle events withdraw all accepted work.
Publication
and activation begin only inside the host gate. The manager sends the
publication event after acquiring the gate. If the gate is busy, the ready
artifact remains in a deferred publication queue and is retried later. Once
image publication has started, the transaction owns the gate through activation
or rollback, so a partially committed image cannot be observed as current.
Activation failure restores the captured image and metadata in the same scope
before the node is returned to live output. Running cancellation retains helper
ownership until its final receipt or physical shutdown; a failed helper close
retains ownership and its error for retry. Terminal retirement removes the job
and temporary snapshot files. `terminal` is absorbing and does not itself imply
success.

`output_policy()` derives output from the node's Use Bake setting, managed
Image validity, and live-kernel error. Turning Use Bake off selects live output
and retains the Image binding. When Use Bake is on, a valid Image remains
selected when its inputs change and the node displays a freshness warning with
the reason. An invalid selected Image or an unrecoverable live
kernel selects the visible error path. Toggle availability depends on Image
validity and live-kernel health. When several Grade nodes select a shared
Image, a successful rebake updates the Image once and synchronizes every
reader. Rollback likewise synchronizes all readers. Each reader keeps its own
input receipt.

![Bake request and publication policy](../assets/illustrations/grade-policy/09-bake.svg)

<p class="figure-caption">A stale or cancelled request is retired before publication. Publication admission, image commit, activation, and rollback are one fenced transaction. An already published Image remains selectable with a warning when its inputs change.</p>

![Bake request workflow](../assets/illustrations/grade-policy/09-bake-sequence.svg)

<p class="figure-caption">The helper writes bake.exr in the request's private artifact directory. A changed graph/settings digest or dependency generation before publication discards the artifact. The gate commits a managed float Image, activates the requesting node, and synchronizes shared readers. A publication or activation error triggers restoration or containment. Load and undo restore the selection and receipt and rebaseline transient source generations.</p>

### Route selection and source constraints

`src/features/bake/routes.py` discovers the effective upstream graph and supplies
a small graph/settings digest plus a cheap observation of each source Image.
It resolves the exact graph owner and nested group occurrence, rejecting
ambiguous occurrences. It preserves
the legacy distinction between Image and UV bakes:

* An Image bake evaluates one output pixel per texel of a single ordinary still
  Image source through a pointwise graph with unlinked source coordinates. It
  uses the source image dimensions. A value-only Shader graph with no source
  Image is the explicit constant case and produces a 1x1 Image. Image-domain
  sources must not be UDIM/tiled, sequences or movies, or multiview/multilayer;
  the destination Image cannot also be an input. In the isolated snapshot,
  ordinary source textures use flat projection, closest interpolation, extended
  edges, and identity texture mapping so each output pixel samples its source
  texel directly. UV-route sources retain their captured sampling settings.
* A UV bake is selected for a material graph with multiple image inputs, linked
  source coordinates, surface-dependent inputs, or an existing UV-domain
  destination. It requires an active render UV
  map in the 0-1 tile, finite non-degenerate faces, bounded non-overlap, the
  selected material slot, and a render-visible mesh in the selected scene.
  Alembic and mesh-cache geometry, topology-changing modifiers, unsupported
  UV/deformation modifiers, hidden render meshes, and world UV routes are
  rejected explicitly. A pixel budget limits image dimensions, and a separate
  comparison budget bounds the UV overlap check.
* A Compositor bake uses the compositor graph and its native output route. A
  compositor constant uses the scene's scaled output canvas rather than the
  Shader constant's 1x1 result. It cannot write a UV-domain destination.
  Unsupported compositor sources and scene/render observations become part of
  the signature or block the route before a helper is started. Shader to RGB,
  movie-clip, and mask sources are rejected explicitly.

The persisted bake receipt stores a small signature over the graph/settings
digest, route and UV context, and cheap metadata for every unique source Image:
its semantic ID, source kind and path, dimensions and channels, color and alpha
modes, packed or external status, packed size when available, and external-file
stat facts (device, inode, size, mtime, and ctime when available) for the image
and relevant sidecars. `src/features/bake/freshness.py` keeps runtime per-ID
generations for referenced Images, Meshes, and Objects, together with the durable
receipt codec. Blender evaluates mesh attributes, vertex weights, and custom
normals from the saved mesh. Their values are not scanned for a digest.
Observing these facts reads no source Image pixels or
packed/external Image bytes. Source and bake payloads are never hashed; small
graph/settings and metadata digests are allowed. During the admitted freeze,
the adapter copies each unique source Image once so the helper evaluates a
stable snapshot. The `.blend`, `.npy`, and `.exr` payloads are not hashed.

The helper returns the request signature with its pixels. For an output that
uses the scene canvas, this signature includes the expected pixel dimensions
so resizing the canvas cancels pending work. A published bake keeps the
original receipt signature and the Image's actual dimensions. Restoring the
canvas size therefore clears a size warning without a rebake.

The graph digest records effective socket values and links. Linked sockets
ignore unused defaults, and unavailable sockets do not enter the digest. The
fingerprint version makes older receipts stale while keeping their valid baked
Images selectable.

The bake settings digest uses the same Linear, Tone, and Grade field lists as
the host. It records Warp anchors and Neutral Protection, Tone controls,
five Toning targets, Appearance controls, and Output settings. The
target, its enabled Stack entries, and live upstream Grades or Stacks
therefore contribute their numerical settings to the receipt.

Freshness warnings are derived from the receipt, cheap Image metadata, per-ID
generations, graph/settings digest, and live route observation; no duplicate
`ready` or `stale` flag is stored. Nodes bound to a managed Image remain tracked
while Use Bake is off. A notified source update persists a source-invalidated
marker on each affected node's receipt, including when its cheap signature is
unchanged. A detected route, Grade, or Stack mismatch leaves the receipt
intact and warns while a valid Image remains selected when Use Bake is on.
Rebaking or explicitly binding an Image records a new node-specific baseline.
Output selection separately fails closed for an invalid Image or failed live
Grade.

Dependency notifications advance generations for changed Images, Mesh geometry,
Object transforms and changes to evaluated geometry. Bake and Gizmo share
the Object classifier. Plain meshes report their own geometry changes.
Objects with modifiers or shape keys can change evaluated geometry even when
their base mesh is unchanged. Shading-only notifications can come from
selector reconciliation and leave the input intact. An incomplete update
batch invalidates all tracked Bake sources, including pending work. A
replacement ID behind the same route also invalidates the source receipt.

After file load or undo, transient per-ID generations are rebaselined against
the cheap persisted metadata. A matching receipt with no recorded source update
clears the freshness warning.
A mismatched receipt remains available for a warning and does not disable a
valid selected Image. A valid Image without a readable receipt is marked
unverified. Rebaseline does not claim that pixel contents were checked.
External-file changes that preserve the recorded metadata may therefore be
missed. Scripts that change an Image
must explicitly invalidate it with
`bpy.ops.perceptual_grade.invalidate_image(image="Image Name")` or the
extension's exported `invalidate_image(image)` Python function; calling
`image.update()` alone does not reliably notify the tracker. Changes made by
scripts while the add-on is inactive can also be missed when their cheap
metadata is unchanged.

Passive reconciliation compares the cheap observations and per-ID generations;
it performs no image-sized hashing. Request, completion, publication, and render
boundaries check the current receipt, graph/settings digest, generations, and
metadata before accepting or activating output. This intentionally accepts the
documented blind spot for unnotified edits that preserve all recorded cheap
facts.

### Native evaluation and wrapper graph

`src/runtime/capture_host.py` opens an isolated `.blend` snapshot and restores
float Image sidecars. `src/features/bake/worker.py` evaluates the native Blender
graph. Shader Image and UV
bakes both run on Cycles CPU in the private scene. Switching the foreground
engine or Cycles device preserves pending and published Shader bakes.
An upstream managed UV bake
requires the UV route to preserve its surface sampling coordinates.
Cycles captures RGB and alpha in native passes through the Grade helper Image
nodes. A Grade Stack bake evaluates the complete node tree containing its 65^3
LUT; it does not run a Python approximation of the LUT. Compositor bakes use a
native compositor output/File Output EXR path. Render Layers inputs are
rendered by their scene's engine, which contributes to their freshness.
The worker returns a receipt only
after dimensions, channels, finite pixels, and the expected route identity have
been verified; it does not hash the `.blend`, `.npy`, or `.exr` payloads.

`src/features/bake/graph.py` instantiates a private wrapper template for each Grade or Stack node
that uses baking. Authoritative Grade settings still determine the embedded
live kernel; the wrapper holds only the node's derived selection and reader.
A managed Image
reader and a live/baked selector sit beside it, with independent Color and
Alpha selectors in Shader graphs. Shader wrappers expose an optional Vector
input used only by baked sampling; when it is unlinked, the reader uses the
captured bake UV map, or the active render UV map for an Image bake. Compositor
wrappers use the compositor switch. Copies have private wrappers and selectors;
shared Grade nodes continue to share their live Grade kernel, and the managed
Image may also be shared. Updating the live kernel preserves the wrapper's
outer socket identities and its per-node Image binding.
The receipt identifies Grade and Grade Stack sockets by their public names,
including when they occur upstream. It ignores the generated `Socket_N`
identifiers of live, wrapper, and fallback interfaces, which can change during
kernel recovery. Rebuilding derived kernels therefore preserves a matching
receipt when the authoritative settings and public connections are unchanged.

### Managed Image publication

Bake publication uses the bake reducer's admitted transaction, `ImageSnapshot`
capture/restore helpers, and `PublicationGate.commit()`. The destination is a
managed packed float RGBA Image with bake metadata, dimensions, domain, UV map,
and freshness receipt. A new destination is installed only after the artifact
receipt is valid; an existing shared destination is captured before pixels,
colorspace, alpha mode, precision, and metadata are changed. Any failure in
packing, metadata, activation, or signature admission restores that snapshot
and synchronizes all readers. A successful rollback returns the initiating node
to live output with a visible bake error. Failed restoration invalidates the
managed Image and closes affected readers with visible failure output.
Rollback requires the same lifecycle generation, operation and complete set
of readers. Metadata and selection readback must agree before restoration
can succeed. After a failed restoration the manager retries containment
without replaying old pixels. Each attempt checks the invalid schema and
confirms protection through a fresh reader inventory.

## Resource adoption and retirement

<a id="grade-policy.resources"></a>

`src/policy/resources.py` checks ownership, working space, completeness
and image validity before adopting a resource. All Shader and Compositor
readers of the same Grade must agree on the two bank identities, selected
bank and generation. For a direct Grade, `kernel_status()` checks the graph
signature and both the kernel and active image preparation receipts against
the same settings snapshot. A validated older graph can supply an updating
preview during undo. A matching graph with a mismatched bank is rejected.

Local Grade ownership uses the containing datablock and a UUID stored on the
node. Renaming a node preserves its ownership, and copying a node gives the copy
a new UUID. The add-on rebuilds older name-owned kernels from the stored Grade
settings. Adoption and initial render preflight check generated graph structure
against the shipped template manifest and verify packed Grade parameter and
Stack LUT pixels against their content receipts.

The lifecycle coordinator attempts gesture restoration, subscription cleanup,
Bake withdrawal, and cache invalidation before Blender replaces IDs on load,
undo, or redo. A failed gesture restoration still allows the remaining steps
to run. Reconciliation releases the pinned resources and repairs installed
output after Blender finishes replacing the data. `src/policy/lifecycle.py`
tracks the generation of each replacement and ignores receipts from an older
generation. Recovery needs a complete inventory and a fresh check that
published outputs are current before it can reopen ordinary work.

The reducer sequences disposal, retention, and retirement. Disposal fences subscriptions,
then detaches the node's Grade and kernel references. Retirement observes the
native resource. A live, owned resource whose observation requests
`retain_for_undo` returns `Effects(action="retain")`, then terminates without
eviction or removal. The effect consumer sets the fake user; callbacks and
cleanup paths do not perform that retention mutation independently. A live,
owned, zero-user, unprotected resource without that retention requirement is
eligible for eviction; a non-live wrapper can be evicted directly. After
eviction, the policy requires a fresh eligibility observation before native
removal. This adds a branch to the existing resource policy, not a new machine.

![Resource adoption and retirement](../assets/illustrations/grade-policy/06-resources.svg)

<p class="figure-caption">Adoption is a conjunction predicate. Deletion is a separate receipt sequence with a fresh zero-user and protection check. The retention branch described here ends after its policy-authorized fake-user effect.</p>

![Resource retirement workflow](../assets/illustrations/grade-policy/06-resources-sequence.svg)

<p class="figure-caption">Disposal optionally adds the fencing and detachment prefix to retirement. The consumer obtains native facts again after eviction, so the original zero-user observation cannot by itself authorize native deletion. Undo-retained fallbacks take the retention branch instead.</p>

### Persistent fallback lifetime and undo

Blender's `ID.users` counts current references; it does not count every raw ID
reference retained by undo memfiles. A fallback with no current readers can
still be part of an earlier undo state. Ordinary cleanup therefore preserves
published pending/error node groups, including legacy helpers. It does not
use a zero user count to infer that undo has released them.
Legacy fallback recognition checks marker presence, so a historical marker
whose value is `0` or `False` still receives retention.

The fallback pool is lazy and has six supported variants:

| Output | Shader, no Vector | Shader, Vector | Compositor |
| --- | --- | --- | --- |
| Pending passthrough | one reusable group | one reusable group | one reusable group |
| Error magenta, preserving alpha | one reusable group | one reusable group | one reusable group |

Acquisition scans the current Blender datablocks, tries the current group
first, and reuses a local group only after its host type, mode, interface, topology,
effective settings, and exact manifest structure receipt validate. A marker or
matching name alone cannot admit it. Otherwise the runtime appends the matching
shipped template and validates it before publication. It retains no RNA wrapper
cache across undo, load, or graph changes. Each valid variant is immutable and
can be shared by independent readers. A pending→live→pending transition reuses
the retained pending group, while fake-user protection keeps its identity
available through reader removal and save/load.

An invalid historical helper is retained unused rather than repaired in place,
adopted, or deleted. A new validated group supplies current output. Repeated
external corruption can therefore leave additional unused historical IDs; the
six-variant contract bounds the reusable variants, not every historical ID in
a user file. A failed candidate that has never been published still follows
the ordinary candidate-cleanup path. No settings texture, template variant,
graph emitter, or runtime color equation is added by this lifetime repair.

The native fallback-pool regression exercises sharing, reader removal,
pending→live→pending publication, save/load, and traversal of retained groups.
The installed gesture/undo regression also checks the pooled groups across
undo. See `tests/native/test_fallback_pool.py` and
`tests/installed/gesture_undo_runner.py` in the Blender extension.

**Simplification candidate R1.** The `disposal` and `retirement` entry paths
already share the suffix beginning at `observe`. Their two initial phases exist
only to issue the first effect. An initializer returning `(state, effects)` could
remove these entry phases, at the cost of a different runtime runner contract.
Disposal must still fence and detach before observation. Ordinary retirement
begins with observation. Native
user counts remain authoritative for current readers; the independent
`retain_for_undo` observation protects historical fallback references that
those counts do not represent. A Python reader-count ledger would duplicate
current Blender state.

## Gesture observer and participants

`src/features/interaction/policy/gesture.py` supplies scalar decisions to
`src/features/interaction/runtime.py`. The coordinator owns the per-window gesture
collections, target filtering, and native event routing. The policy owns token
allocation, observer handoff, phase checks, deferred completion, participant
release, and undo permission.

### Observer installation

<a id="grade-policy.observer"></a>

The observer state has `current_token` and `pending_token`, plus a monotonically
allocated serial. The first window observation invokes an installation. During a
replacement, the current observer remains admitted while the new token is
pending. Only an installation receipt for that pending token can promote it;
failure leaves the current observer. A lost current observer may leave a
pending replacement alive. Reset invalidates callbacks but preserves the serial.
The figure separates pending installation with and without a current observer;
losing the current observer while a replacement is pending moves between those
configurations. Reset always clears
both tokens, including from pending. Native input must match the current token;
an explicit adapter event with token `None` remains allowed. Handoff also checks
the captured gesture token and its armed/active phase. After installation, the
coordinator replays the latest move/finish or requests handoff for a newer gesture.

![Observer handoff policy](../assets/illustrations/grade-policy/07-gesture.svg)

<p class="figure-caption">A stale installation or loss receipt has no authority. The current observer stays usable until the pending native installation succeeds.</p>

### Gesture participation

<a id="grade-policy.gesture"></a>

The coordinator stores `armed`, `active`, and deferred finishing phases for each
gesture, together with its participating node targets. Movement of at least
three pixels on either axis crosses the active
threshold. Release or cancel is deferred until the native widget has applied its
final value; observation then authorizes participant completion. Activation
begins a node gesture unless another active participant already owns it, in which
case it requests a refresh. An armed gesture that finishes without activating
refreshes a changed target. Only the final active participant releases a node.
Manual undo requires a confirmed, changed, adapter-owned gesture. Auto Key
also requires confirmation and a live target.

Cancellation belongs to the gesture token. A new press cannot confirm a
cancelled Warp edit while Blender's finish callback is outstanding. The
adapter retains the original fields through a failed restoration and retries
on the observer timer. Readback and reader notification must succeed before
release. A removed owner or a replacement frame ends the obligation without
writing old values into the new scene state.

Deferred handoff and finish observations are obligations retained by the
gesture record. A single stable timer services them, and the persistent window
observer remains a recovery path if timer installation fails. A matching
observer token must consume a handoff. Repeated callback registration does not
grow the host timer registry. If the window list is unreadable, the observer
retains missing windows until a complete scan can confirm their removal.

Auto Key stores field-level authored receipts from the active gesture, along
with its press frame and animation binding. It excludes frame-evaluation and
sync writes. If the playhead moved after a confirmed authored edit, the
recorded value is inserted into the original bound channel only when that
channel is uniquely identifiable and safe to edit. Ambiguous ownership reports
the existing visible animation error. The pre-evaluation callback may restore
an active Gizmo edit while the original values are still live. Once a new
frame evaluates, even returning to the same frame number cannot authorize a
delayed cancellation to restore the original fields.

![Gesture participation in the runtime coordinator](../assets/illustrations/grade-policy/07b-gesture-participants.svg)

<p class="figure-caption">The policy checks scalar token and phase facts. The runtime remains responsible for collection order, lookup, target filtering, and native event delivery.</p>

![Observer and gesture workflow](../assets/illustrations/grade-policy/07-gesture-sequence.svg)

<p class="figure-caption">Observer acknowledgement precedes token promotion. Movement activates participants; finishing waits until the native widget has applied its final value. The coordinator releases a node only when its final active participant finishes, with optional auto-keying and adapter-owned undo handled by its effects.</p>

## Render preflight

<a id="grade-policy.render-preflight"></a>

`src/policy/render_preflight.py` protects the render boundary. A ticket records
the requested scene pointer, frame, and exact subframe. The gate binds the
ticket to the matching native render lease and admits only its active ticket
into an exclusive render-preflight scope. The gate uses object identity to
match a publication to that ticket and lease.

The main-thread consumer resolves the requested scene, sets its requested
frame and subframe, reconciles the affected Grade nodes, and waits for their
preparations. Affected Only inspection temporarily selects the live branch
without changing Use Bake. The host restores normal output under the graph
writer and verifies the inspection control, actual Image and selectors,
including both Color and Alpha in a Shader wrapper. Every frame requires
fresh graph validation because a handler can modify a native selector
without changing Grade settings. The consumer validates the exact Grade signature and current outputs, then
reads the live Blender scene and time again before publishing. Publication
rechecks that this remains the sole native evaluation and that no other host
reader is active. Only a receipt for the active ticket with matching scene,
time, and Grade signature releases the render. Any mismatch or failure
enters `failed` with an error. The consumer attempts to install visible
failure output before delivering the failed ticket. This needs fresh
exclusive access for the same parked ticket. Render and lifecycle repair
both rescan the live readers and verify their error groups. An incomplete
scan or a silent write failure permits one immediate retry. A failure to
establish protection is reported and cannot release a successful frame.
When a render lease
ends, the gate invalidates and wakes any ticket bound to that lease.

The foreground timer services render preflight before collecting compositor
Viewer updates. A Viewer failure is reported separately and retried on a
later tick. It cannot delay release of a validated render or put unrelated
Grades into error.

![Render preflight authorization](../assets/illustrations/grade-policy/08-render-preflight.svg)

<p class="figure-caption">Only the active ticket can publish inside its exclusive scope. Release requires matching scene and time, the exact validated Grade signature, and current output.</p>

![Render preflight workflow](../assets/illustrations/grade-policy/08-render-preflight-sequence.svg)

<p class="figure-caption">The render thread waits while the main thread sets the requested scene time, reconciles Grade kernels, then validates the live scene time, signature, and outputs. Only the active ticket may publish while its render has exclusive access. The failure path attempts to install visible error output before delivering the failed ticket.</p>

`PublicationGate` checks the render lease at admission and builds the
publication event from the main thread's observations inside the active
ticket's scope. A failure event carries its error. The render thread wakes
after the consumer completes any required failure handling and signals delivery.
Render and compositor evaluation leases in `PublicationGate` account for
native jobs from start to matching finish and protect image writes while
those jobs run. Render preflight admits an exclusive main-thread scope for
its own render lease when other activity permits it.

Ordinary publication reserves the writer and repeats native inspection
before entry. A nested graph write also checks for readers, including any
evaluation that began after the outer writer entered. The publication policy
defers on unreadable native activity or a change of epoch during inspection.
Releasing resources after a lifecycle reset requires the same quiescent
epoch and no pending ticket.

## Live Grade scopes

<a id="grade-policy.vectorscope"></a>

`src/features/vectorscope/` owns the Linear vectorscope, Warp density, Tone
histogram, Appearance Distribution and Output chromaticity diagram. The runtime reads a small, loaded
Compositor Image directly when its buffer preserves the evaluated values.
Native captures use an isolated Compositor tree or Shader AOVs with the active
viewport projection. Bake and the scopes share a native capture helper and
submit independent jobs. The capture ownership policy keeps each snapshot
until the exact attempt confirms retirement. A thrown poll can report failure
while the helper still reads the snapshot. The adapter retains the outcome,
retries failed cancellation, and checks retirement before releasing the files
or restarting the request.

The scope tracks source identity separately from the analysis requested for
those pixels. A Linear or Tone edit reuses matching Grade input samples. A
frame change, viewport change, or upstream edit can require a fresh capture.
The host scheduler selects eligible plot work by foreground editor and then
request priority. Repeated edits replace the queued analysis for that editor.

The capture ticket reserves a turn. Both direct Image reads and helper
snapshots check the current route signature, source identities, capture
epoch and upstream readiness during acquisition and again at handoff.
If an Image link changes from A to B before the read and returns to A
before the next scheduler turn, B's pixels cannot enter A's cache.
Intentional playback pins still permit reuse of previously captured data.

The invalidation policy combines all observations in a dependency update.
An output-only change can leave input samples intact. A transform can be
checked against a fresh route signature. Evaluated geometry changes such
as shape-key edits can change pixel coverage while the base mesh stays
identical. Those changes and incomplete observations invalidate captured
pixels. Replacing an input with a same-named Blender ID retires the old
capture and playback pin. Current or former outputs that also supply input
pixels remain dependencies. Both Tone plots receive the same invalidation.

After capture, one CPU worker applies the open Grade and node Output to the input
pixels and re-encodes the resulting working RGB in the appearance chart. For
already-final output or a muted node, the captured RGB goes directly to
analysis. The Linear vectorscope uses the final RGB. The Tone histogram and
Appearance Distribution use the appearance of that same result. The Warp
panel also requests a density plot from both representations. Output plots
colored density on CIE 1931 xy with the scene working-space triangle. Affected
Only filters the plot and live preview to pixels changed by the candidate
mapping. Fully transparent
and nonfinite input samples contribute no density.

Blender's main thread polls the worker and publishes complete results. During
continuous edits, a completed distribution for the same source generation may
advance the displayed trace while a newer analysis is queued. Only a result
matching current demand becomes current. A completion from an obsolete source
or older than the displayed generation cannot overwrite the plot. White drag
retains its starting input receipt and samples while its edits change the
analysis.

The Linear analysis plots alpha-weighted Rec.709 Cb/Cr density. The focused
tests cover histogram coordinates, sample filtering, and receipt ordering.
The installed Blender tests exercise the Node Editor display through Linear
edits, source changes, and playback.
[Focused tests](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/tests/runtime/test_vectorscope.py) · [Installed Blender tests](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/tests/installed/test_vectorscope_native.py).

## How the proofs should be read

A proof describes properties of the policy under stated assumptions.
Runtime and installed tests check the observations supplied by Blender.

* `proofs/preparation_proof.py` proves latest-demand replacement and receipt
  correlation. `proofs/host_preparation_proof.py` checks exclusive writer
  admission and retirement. Worker tests cover executor cancellation.
  `proofs/preparation_failure_proof.py` checks admission, retry and
  acknowledgement of coordinator failures.
* `proofs/lifecycle_proof.py` checks generation fencing, complete inventory
  admission and the conditions for reopening after recovery.
* `proofs/application_proof.py` checks ordered shutdown and retry after
  partial startup or failed retirement. `proofs/compositor_probe_proof.py`
  checks playback, draining and restoration before probe completion.
* `proofs/scheduler_proof.py` checks scalar priority comparisons,
  preemption, lifecycle admission, and bounded retry delays. Runtime tests
  exercise selection among queued tasks, resource ownership, and completion
  polling. Installed Blender tests exercise publication and recovery with
  real Grade and Stack nodes.
* The A02 Lean proofs check real-arithmetic properties of the Linear map,
  spline and chroma operations. Numerical parity tests exercise finite
  precision. The Warp certificate checks wrapped hue gaps and one full turn.
* Runtime Grade preparation tests cover numerical preparation followed by image
  assembly, failure delivery, and cancellation that waits for worker retirement.
* `proofs/node_proof.py` proves current/full/error presentation decisions.
  Runtime checks and host tests must establish kernel structure, image contents,
  and graph ownership.
* `proofs/delivery_proof.py` checks reader admission, notification and commit.
  `proofs/reconciliation_proof.py` protects intervening edits from an earlier
  inventory pass. `proofs/conversion_proof.py` checks conversion, recovery
  and release of backups.
* `proofs/resources_proof.py` checks kernel adoption and bank agreement.
  `proofs/compositor_proof.py` checks binding generations and acknowledgement
  of visible results. Scene discovery and native pixel checks remain adapter
  responsibilities.
* `proofs/publication_proof.py` checks exclusion of readers at writer entry
  and nested graph writes. `proofs/capture_ownership_proof.py` checks that
  release requires physical retirement of the current attempt.
* `proofs/helper_proof.py` proves job and deadline-stage fencing, successor
  selection, dispatch, escalation, exit ordering and cleanup ownership.
  Transport session and token validation and queue enumeration remain adapter
  contracts.
* The bank and resource requirements prove fail-closed sequencing and
  eligibility predicates, including the bank's per-phase closure retry bound
  and save-packing decision. Their consumers perform native operations and
  collect receipts. The resource retention branch proves that an admitted
  `retain_for_undo` observation cannot authorize removal; native undo pointer
  lifetimes, fake-user persistence, and acyclic restored graphs remain host-test
  premises.
* `proofs/gesture_proof.py` checks token ownership, deferred handoff,
  cancellation, restoration, participant release, keyframing and undo.
  Native tests check field provenance across frame evaluation, F-Curve
  readback and recovery from timer registration failure.
* `proofs/render_preflight_proof.py` proves scene/time correlation, exact
  publication signatures, and fail-closed mismatches. It does not prove
  Blender's live scene observations or exclusive host-scope premises.
* `proofs/vectorscope_proof.py` proves scalar
  publication conditions. `proofs/vectorscope_scope_proof.py` proves per-scope freshness and active
  capture admission. `proofs/vectorscope_invalidation_proof.py` checks
  dependency classification, batch precedence and cache reuse.
  The runtime owns editor-keyed storage, establishes
  capture identity, and applies publication effects on Blender's main thread.
* `proofs/bake_proof.py` proves bounded queue capacity, signature admission,
  current-input checks, stale-result discard, cancellation, publication and
  activation rollback, and the derived live/baked/error output policy.
  `src/features/bake/manager.py` consumes those decisions. `src/features/bake/routes.py` and
  `src/features/bake/worker.py` specialize route discovery and Blender evaluation. The shared
  `runtime/capture_snapshot.py` freezes the native scene and its image buffers.

The preparation queue properties are `running_request_only_replaces_latest_demand`,
`final_receipt_starts_latest_successor`, and
`obsolete_failure_does_not_publish_error`. The node uses
`full_quality_is_required_for_current_output`,
`current_failure_clears_applied_output`,
`stale_full_result_updates_drag_preview`, and
`lagging_full_playback_receipt_requires_authorization_at_delivery`. The helper uses
`stale_job_receipt_is_ignored`, `stale_stage_timeout_has_no_effects`,
`cancel_request_retains_active_slot`, and
`cleanup_failure_retains_owner_and_error`. The production bank uses
`repair_requires_successful_closed_receipt`,
`selector_change_requires_clean_staging_receipt`, and
`failed_delivery_restores_original_selector`. Resource deletion uses
`deletion_requires_eviction_and_fresh_eligibility`; gesture behavior uses
`observer_handoff_commits_only_after_ack`,
`last_participant_authorizes_release`, and `native_finish_never_pushes_undo`;
render release requires the active ticket, its requested scene and time, and
the exact Grade signature observed after reconciliation. Failures carry an
error and enter the visible failure path before the render thread is released.
These are the concrete contracts behind the diagrams and prose above.
Bake uses `request_requires_valid_signature`,
`completion_requires_current_signature`,
`publication_requires_current_signature`,
`publication_failure_authorizes_rollback`,
`activation_failure_authorizes_rollback`,
`valid_artifact_remains_baked`,
`source_invalidation_requires_tracked_receipt`,
`toggle_requires_valid_artifact_and_live_kernel`, and
`manual_bypass_selects_live_output`. These properties establish the policy's
authorization boundary; native snapshot correctness and rollback success remain
adapter premises. The `request_runs_and_publishes` and
`failed_request_retires_without_publishing` witnesses exercise successful and
failed request paths. The mutations `skip_current_signature_check`,
`select_live_for_valid_bake`, `allow_invalid_artifact`,
`drop_live_error_guard`, `drop_source_tracking_requirement`, and
`allow_invalid_toggle` check that the corresponding properties detect weakened
contracts. Helper session, job ID, and result-signature validation are runtime
contracts.

## Follow one edit through the layer

Suppose the last installed kernel is `Z`, with full quality. The user changes
settings quickly enough to request `A`, then `B`, then `C` while `A` is still
running. The node policy and preparation policy each retain different facts:
the node tracks what may be displayed, while the preparation scheduler tracks
which immutable snapshot occupies its worker.

| Event | Demand, worker, and installation |
|---|---|
| Settled before edit | Demand `Z`; worker idle; `Z` full, current. |
| Request `A` | Demand `A`; start worker `A`; retain `Z` as preview. |
| Request `B`, then `C` | Demand becomes `C`; `A` stays in the worker slot; `Z` remains preview. |
| Final success for `A` | Retire `A` and start `C`. Outside a gesture and playback, the node keeps `Z` as its preview. |
| Final success for `C` | Worker idle; matching preparation authorizes build `C`; `Z` remains preview. |
| Installation success for `C` | Demand and installation are `C` full; presentation becomes current. |

If `A` fails instead, the preparation policy suppresses that obsolete failure
and starts `C` after `A` retires. If the current `C` build fails, node policy
clears the applied kernel and moves to error output. This trace explains why
the two signature state machines are not redundant: one correlates prepared
data, and one correlates a node's installable graph and rendered output.

## Source map and reproduction

This chapter's diagrams link to authored D2 in the repository's
[`docs/book/diagrams`](https://github.com/rei277hz/chromaticity/tree/main/products/perceptual-grade-book/docs/book/diagrams)
directory. All figures use the pinned D2 distribution's ELK layout engine.
The generated figure hashes, layout flags, and renderer pin are recorded in the
[diagram provenance manifest](../downloads/provenance/grade-policy-diagrams.json).
The links below open the policy implementations, formal requirements, and
runtime consumers.

* Preparation scheduler: [policy](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/policy/preparation.py) · [requirements](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/proofs/preparation_proof.py) · [consumer](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/runtime/preparation.py).
* Warp authoring checks the complete six-anchor geometry before an edit enters the Grade. [Projection and certificate](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/kernel/warp6.py) · [A02 control limits](https://github.com/rei277hz/chromaticity/blob/main/libraries/perceptual-grade-lut-fit/src/a02_spec.py) · [Blender RNA tests](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/tests/native/test_warp_rna.py).
* The Grade preparation runtime prepares the snapshot and packs its parameter image. [Implementation](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/grade/preparation.py) · [runtime tests](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/tests/runtime/test_grade_preparation.py).
* Node output: [policy](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/grade/policy/node.py) · [requirements](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/proofs/node_proof.py) · [consumer](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/grade/host.py).
* Helper process: [policy](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/policy/helper.py) · [requirements](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/proofs/helper_proof.py) · [consumer](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/runtime/execution.py).
* Production bank publication: [policy](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/grade/policy/bank_publication.py) · [requirements](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/proofs/bank_publication_proof.py) · [consumer](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/grade/bank_publication.py), called from `features/grade/host.py`.
* Resource lifecycle: [policy](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/policy/resources.py) · [requirements](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/proofs/resources_proof.py) · [consumers](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/runtime/resource_lifecycle.py), [Grade resources](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/grade/resources.py), and [fallback acquisition](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/grade/host.py).
* Gesture coordination: [policy](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/interaction/policy/gesture.py) · [requirements](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/proofs/gesture_proof.py) · [consumer](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/interaction/runtime.py).
* Render preflight: [policy](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/policy/render_preflight.py) · [requirements](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/proofs/render_preflight_proof.py) · [consumer](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/runtime/publication.py), resolved from `features/grade/host.py`.
* Bake requests: [policy](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/bake/policy/bake.py) · [requirements](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/proofs/bake_proof.py) · [manager](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/bake/manager.py) · [routes](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/bake/routes.py) · [worker](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/bake/worker.py) · [wrapper graph](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/bake/graph.py).
* Live scope publication: [policy](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/vectorscope/policy/scope.py) · [publication requirements](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/proofs/vectorscope_proof.py) · [scope requirements](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/proofs/vectorscope_scope_proof.py) · [consumer](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/src/features/vectorscope/runtime.py).

Regenerate the diagram assets and both English reading formats from the
repository root with the declared Buck2 targets:

```sh
buck2 build --remote-only //products/perceptual-grade-book/diagrams:assets
buck2 build --remote-only \
  '//products/perceptual-grade-book:site[html]' \
  '//products/perceptual-grade-book:technical-report[pdf]' \
  '//products/perceptual-grade-book:technical-report[epub]'
```

The site target includes the English and Simplified Chinese editions; the policy
chapter and its 18 generated SVGs appear only in English. The diagram source
files, D2 archive, renderer adapter, and figure manifest are declared Buck2
inputs, so the first command is reproducible without a system D2 installation.

Build and run the product policy evidence with Buck2's remote execution:

```sh
buck2 build //products/perceptual-grade-blender:verify_policies --remote-only
buck2 build //products/perceptual-grade-blender:proof_bake --remote-only
buck2 test //products/perceptual-grade-blender/tests:policy_verification --remote-only
buck2 test //products/perceptual-grade-blender/tests:policy_preparation \
  //products/perceptual-grade-blender/tests:policy_node \
  //products/perceptual-grade-blender/tests:policy_helper \
  //products/perceptual-grade-blender/tests:policy_resources \
  //products/perceptual-grade-blender/tests:policy_bank_publication \
  //products/perceptual-grade-blender/tests:policy_gesture \
  //products/perceptual-grade-blender/tests:policy_render_preflight --remote-only
buck2 test //products/perceptual-grade-blender/tests:policy_bake \
  //products/perceptual-grade-blender/tests:bake_manager_runtime \
  //products/perceptual-grade-blender/tests:runtime_bake_routes \
  //products/perceptual-grade-blender/tests:bake_installed --remote-only
buck2 test //products/perceptual-grade-blender/tests:vectorscope \
  //products/perceptual-grade-blender/tests:vectorscope_native --remote-only
```

These checks are deliberately scoped to `products/perceptual-grade-blender`.
The proofs establish the policy decisions. Runtime and installed-host tests
exercise native image writes, process operations and gesture observers.
