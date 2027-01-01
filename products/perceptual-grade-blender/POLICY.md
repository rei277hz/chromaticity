# Grade Policies

The Blender product's policies govern Grade and Gizmo scheduling, physical
worker ownership, lifecycle recovery, render admission, per-node output,
helper lifetime, generated-resource retirement, parameter bank publication,
Bake scheduling, and gesture coordination. These host-free
policies use the Invariant verifier. Packaging requires source-bound evidence
for every policy module. Proof evidence remains a separate build artifact.

Follow a decision across every event, scheduled turn and receipt. The same
production policy owns all steps needed to enforce a shared property, even
when different callbacks supply the events. A scheduler turn only grants the
opportunity to make progress. When a native observation must remain true
through a write, perform both inside one admission and verify the receipt
before releasing it. Across a yield, retain the outstanding obligation and
its identity, then recheck the facts needed by the next operation.

Application policy orders feature registration, partial startup rollback and
shutdown. Retiring the shared capture helper precedes final feature release.
A failed shutdown step remains owned until retry. A failed work observation
fences ordinary scheduling while critical work remains eligible. The
Compositor timing probe follows a separate policy through link configuration,
playback, evaluation draining and restoration. Frame reconciliation preserves
the probe's connected or isolated inputs only while the leased wrapper,
image, links and selected mode still match. An actual Bake or inspection
change takes precedence. A failed restoration retains
the obligation to recover the original links, mode and scene state. Confirmed
replacement of the native owner permits the probe to discard its obsolete
references. A failed timer removal can retry without replaying graph edits.
The recording keeps the index of the phase whose link reset was admitted.
It derives the pass and named condition from that index, starting with
pass 1, `live_connected`. A pending phase change leaves the recorded
condition intact until the next link reset.

Preparation stores only optional desired and running signatures. While one
snapshot prepares, each request replaces the newest demand. Completion retires
the active work and immediately authorizes the latest successor. A successful
superseded result can become a pending preview. An obsolete failure leaves
the newest demand intact. Absence is `None`, never an empty signature.
Serial workers check demand again when they reach the front of the queue.
Withdrawal retires that attempt. If the same signature is requested again
before its receipt arrives, the coordinator starts it again.

The coordinator and host use the same policy to stage receipts. Once a
full result is waiting, a later preview for that input cannot replace it.
Collection rejects removed readers and previews on non-progressive lanes.
The scheduler waits for outstanding publication and frame reconciliation
before starting a successor. If the reader is already current, the policy
withdraws redundant demand. Each recipient is checked again after an earlier
reader's native callbacks. A changed state may require a fresh decision.
A replaced receipt, a lost owner or an obsolete failure cannot override the
current reader, even when a newer receipt has the same signature.

Each scene holds the publication fence through evaluation. A frame post
queues a distinct observation before leaving evaluation, even at the same
frame number. The observation remains outstanding through Grade refresh
and Bake reconciliation. A new post supersedes the earlier observation.
An incomplete scan, a deferred writer or a reader requeued during the pass
keeps the fence closed. After inventory succeeds, a hard failure also
requests protection for the observed readers.

If the coordinator itself fails, ordinary preparation stops. Both the scheduler
and the legacy timer use the same admitted delivery pass. It withdraws queued
preparation, clears deferred publications and installs error outputs for
readable owners. Acknowledgement requires a complete inventory and verified
error groups on every reader in the same lifecycle generation. An unreadable
owner, failed write or displaced pass leaves work pending. An unprotected
reader appearing after delivery reopens the obligation. Acknowledgement
leaves the failed coordinator closed to work.

The host preparation policy owns the physical Stack writer. The runtime
observes demand across all subscriptions sharing the same request and
correlates receipts by work identity. A cooperative cancellation can race
with a successful final result. On confirmed cancellation, a still-demanded
request can restart once the writer has retired. A failed close settles the
logical request with an error and keeps the slot occupied until a successful
close or confirmed backend shutdown. Retirement retries leave the scheduler
free to deliver failures. GPU capture still requires physical retirement.
The writer returns one operation and an optional logical completion. A combined
cancel and poll operation polls only after cancellation succeeds. Requeue
releases the previous slot first under the same locks.

Bake and Gizmo use the same capture ownership policy for each helper attempt.
An exception from polling is a logical failure. Only a positive retirement
observation for the same attempt releases its snapshot or permits a restart.
The adapter retains the result until then, retries failed cancellation and
checks retirement again after unreadable observations. Bake can still accept
a successful result that races with a cooperative pause. A cancellation retry
also inspects retirement even if cancellation throws. The two policies have
different retry obligations. Their proofs distinguish every pair of writer
phases and every pair of capture phases by the effects of specific events.

Promoted consistency tasks inherit ordering from the requesting plot. The
scheduler addresses pause effects to the actual owner. The scope adapter
reconciles queued work when cached samples are evicted.

Each scheduler effect names one operation and, for task work, one submission.
Selection without a runnable target returns an empty effect. Withdrawal
removes the exact submission before invoking its pause callback. Completion
releases its reservations without pausing. When work fails, the original
owner receives both a possible pause error and the work error, even if the
pause callback submits a replacement. Preview yield releases the group and
assigns a fresh serial together.

The scheduler assigns a fresh serial to each submission and each cooperative
preview yield. A task's first serial identifies its service until withdrawal.
Replacing that task preserves the 100 ms preview deadline, and a later
submission after withdrawal starts a new turn. A task has one due time.
A wake or a frame boundary can bypass an ordinary polling delay. Failed work
keeps its backoff until the deadline, with retries capped at 3.2 seconds.

An ordinary image preview or a deferred Output socket retry can share its
timer callback with one completed plot analysis. Selection retains the
runnable plot submission until the host callback returns. The scheduler
checks that the submission is still live and ready,
with no pending render, lifecycle or frame work and no playback pin. A
replacement cannot inherit this opportunity. The check spends no plot turn
and leaves the preview deadline and the next service decision intact.

An Output retry keeps lifecycle priority. Both a successful final write
and a normal deferral permit the check. Withdrawal, replacement, a failed
observation or an exception cancels the offer. While a write is deferred,
an editor refresh can still request a cached drag start against the latest
authored settings. An Output task in error backoff blocks this exception.
The host gate still controls the actual socket write.

The plot callback can only poll a finished CPU analysis of cached samples
belonging to its editor and uninterrupted source, outside playback. It
uses the same acceptance and publication checks as an ordinary poll.
Collection cannot advance capture, preempt a resource owner or submit
another analysis. Newer settings coalesce for the next dispatch.

After reconciling all editors, a refresh can offer their observed drag
tickets for one cached CPU start. The scheduler first checks for new Grade
work and makes its ordinary selection. Only a selected interactive plot
with the same submission can take the offer. An owed preview, pending
render, lifecycle or frame work, a playback pin or another capture owner
blocks the start. Readiness, timing and backoff still apply. The offer
cannot preempt work, acquire the GPU or run a capture.

The scope must still have a held drag, an idle worker and the same queued
ticket, revision, source epoch and cached pixels outside playback. A denial
leaves the ordinary scheduling path available. An authorized start counts
as a plot turn even if the worker finishes during submission. A waiting
preview gets the next turn. No offers persist between refreshes.

During a held drag, the overlay may borrow a completed cached analysis for
one draw before the scheduler collects it. The editor, frame, stage, working
space, settings, source epoch, revision, active worker and exact request
must still match. The worker must own the plot task outside playback and
lifecycle transitions. Tone borrows the histogram and distribution together
only when the distribution requests that same source and analysis. During
a Warp drag the disk and the requested ring, if any, suffice for a preview.
Current Warp results require all five slices and the disk. An incomplete,
cancelled or failed job leaves the ordinary readout in place.

The borrowed data carries `preview` status and the existing clock. It can
follow the controls one frame ahead of the viewport. Drawing never waits,
publishes, retires the task or changes the white target. Only the scheduler
can publish a worker's result as current. Releasing the pointer ends this
draw path immediately, even before the next editor observation.

Each input plot's generation identifies its latest request while a source generation
is present. Releasing the editor clears demand and keeps the counter so a
reopened editor cannot accept old work. Only the latest request can be queued.
Replacing its ticket preserves queue position. Removing and rejoining the
queue requires a new turn. The worker and displayed capture keep their own
generations because either can lag behind demand. A cached or matching result
marks the plot as published for that demand. An unavailable source keeps
the error revision without keeping a live request.

The source generation is the first ticket of the current uninterrupted source.
Issued tickets at or above that boundary belong to it. A replacement or reopen
starts strictly above all previously issued tickets, even when the original
signature returns. This rule applies to the active and displayed captures.
The scheduler's busy reservation spans all editors, including intervals in
which the host is creating a handle or handing pixels to the analysis worker.
The publication decision uses only the current receipt and has no state.

The plot capture policy checks the active request, live route, source
identities, capture epoch and upstream readiness on both sides of a direct
Image read or helper snapshot. Only a matching handoff can supply samples.
Cached slider updates and authorized playback pins retain their own reuse
conditions.

Gizmo invalidation combines dependency observations into the strongest
required action. A route change requests a fresh signature comparison.
Changed pixels, unverified evaluated geometry and incomplete observations
invalidate the captured samples. Output-only updates leave input samples
intact, unless the output is also a sampled input. Replacing a live input
ID retires its capture and playback pin even if its name stays the same.
The Tone histogram and Appearance Distribution receive the same
invalidation. Reusing an analysis requires matching source, source generation,
capture and analysis signatures.

Appearance Distribution owns a separate demand and ordered display receipt.
It consumes the input analysis without scheduling a second capture. Its
revision and request ticket reject stale deliveries. Its analysis generation
prevents an older result from replacing a newer plot. A redraw between input
publication and distribution refresh can show a retained distribution. Both
Tone plots must agree on source, capture, settings and analysis generation
before the distribution can be current. Playback end keeps the plot and clears
its ordering for the next demand.

Gizmo playback begins and ends once per scene. Each editor can freeze cached
samples or retain the exact worker producing its input. A compatible earlier
capture can replace a queued frame after the editor releases that demand.
Without either source, the scheduler can offer one synchronous capture turn
at playback start, subject to its ordinary readiness checks. Losing the worker
without usable samples releases both Tone plots. Frozen plots remain marked
as updating. Stopping playback releases the pin and allows fresh demand.

Per-node policy stores desired and last-applied kernel signatures, the current
preparation correlation signature, applied quality, gesture and inspection
state, and an optional current error. The runtime retains ordered Stack Grade IDs and sends
scalar observations for stack changes and referenced Grade edits. The policy
decides whether settings need preparation, whether those observations authorize
reconciliation, whether an async receipt may authorize a kernel build, and
derives current, preview, pending, or error presentation. Each transition
authorizes at most one of preparation, build, rebuild and disposal. Presentation
and inspection can still be reapplied when the logical state is unchanged.
Blender translates host and runtime receipts into policy events and applies
only effects the reducer returns. A last-good kernel remains visible as an updating preview until
replacement. When none exists, pending policy allows an identity placeholder. Only an exact
full-quality current installation is ready for rendering. A current failure
selects magenta output until a new request. Reducer effects alone authorize
preparation, reconciliation, result delivery, graph installation, and
presentation.

Live Output writes, inspection, Stack installation and Compositor adoption
share a delivery policy. The current owner must have graph admission to change
a binding. Adoption checks an existing graph without rewriting it. Native
readback precedes delivery, and a second check follows notification. Only a
verified delivery commits. Superseded work cannot restore over a successor.
The reconciliation policy coalesces incomplete Grade or Stack reader scans.
An intervening edit supersedes the scan revision even during refresh.
Completion requires all readers to have accepted current demand or verified
error protection within the same lifecycle generation.

Inspection temporarily selects the live branch without changing Use Bake.
The host rechecks the current reader under the graph writer before changing
or restoring inspection. It observes the editor, Output page, selected node
and binding again at delivery. A displaced editor requests restoration.
The next reader for that editor waits until the old reader has released
inspection. Verification checks the actual inspection control, bound Image,
Color selector and independent Shader Alpha selector.

Native template instantiation is part of those existing graph-installation and
bank-staging effects. The consumer appends a schema-checked bundled tree, binds
the authoritative parameter banks or Stack LUT, and reports installation only
after the complete result is valid. The loader has no independent scheduling or
publication authority and introduces no policy machine. Missing, corrupt, or
incompatible assets return through the current failure receipt; they never
silently retain stale output or fall back to a runtime graph emitter.

Helper policy owns startup/probe admission, transport polling, shutdown
escalation, and cleanup receipts. Cancelling the startup probe withdraws startup;
a late successful probe cannot grant readiness. Successful probe completion
publishes its result and enters `ready` with the work slot idle. Ordinary work
is submitted afterward. Physical process exit settles job outcomes before
fallible cleanup, so cleanup failure cannot hide the worker
error. An incompletely cleaned helper remains owned until an explicit close
retry succeeds. Selection keeps the first queued candidate other than the
finishing owner. Dispatch rechecks the active identity, queued status and
helper phase. Queue enumeration, payload transfer and joins remain adapter
contracts.
Protocol version 2 and the session field are shared by the host and worker.
Every frame carries the helper owner's session UUID; the initial worker hello
also carries the protocol version and a random token checked by the host. Work
receipts carry a numeric job ID. The reducer owns at most one job. Its role
distinguishes a queued startup probe, a dispatched probe and ordinary work.
This distinction survives shutdown until physical exit. A queued probe cannot
send a result. Timeout receipts must match the current deadline stage.
Helper policy returns an ordered tuple of commands. It installs the deadline
before process control, publishes a completed job before dispatching its
successor, and settles the owner and queue before cleanup. The runtime consumes
these commands in order and rechecks dispatch authority after callbacks.

Resource policy decides adoption from native observations and sequences disposal
through subscription fencing, detachment, cache eviction, and fresh eligibility
checks. Native deletion requires zero users and successful cache invalidation.
An invalid wrapper can authorize eviction, never another native deletion. Native
counts and host identities remain observations rather than a duplicate Python
ownership ledger.
Direct retirement and the receipt of a detach operation both require a
fresh observation, even if detachment partly failed. Retaining a fallback
for undo and removing an eligible resource are final actions. The consumer
executes these actions and records any exception before it stops. No later
receipt can authorize another operation.

The resource policy also classifies installed kernels. For a direct Grade,
the graph and preparation signatures come from one settings snapshot. The
kernel and its selected image must both carry that preparation signature.
Shader and Compositor readers for one owner and working space must agree
on bank identities, selector and generation. A validated older frame may
remain a preview during recovery. A matching graph with the wrong bank
cannot use this exception. Only full quality can be current.

Grade conversion authorizes staging, animation migration and source removal
in order. Before migration and again before removal, the adapter checks the
authoritative settings, full-quality kernel, Output binding, connections and
animation targets. Confirmed source removal commits the change even if a
native callback raised after deleting the node. If the source survives,
rollback must verify restoration before releasing backups. Uncertain removal
or failed restoration keeps recovery data and blocks unverified output.

File load, undo and redo start a new lifecycle generation. The policy fences
ordinary work before cleanup and rejects receipts from superseded generations.
After invalidation and quiescent release, recovery inventories the live nodes,
refreshes changed demand and publishes at most one source per turn. Reopening
requires settled queues and a fresh check of ownership, authoritative Grade
settings, full-quality graphs and Output bindings after Bake reconciliation.
Temporary conflicts retry after 20 ms. Repair failures authorize visible error
output and retry after 200 ms. Scoped render permits expire on exit or a new
generation and cannot complete global recovery. A render may use banks already
verified against its settings. It fails if updating them would affect nodes
outside its scope.

An empty scan establishes absence only when all owners were readable in the
same lifecycle generation. Startup replaces the Grade consumer and Stack
entry indexes together. Partial scans preserve prior ownership, keep frame
updates queued and prevent lifecycle recovery from reopening. Readable nodes
can still receive error output. Render admission requires complete scene
inventories both before and after publication, even when the two signatures
agree.

Startup checks for a live producer for each unfinished Grade. It waits for
scheduled work and requests repair when a reader has lost its producer.
After Bake reconciliation it scans again. Only current Grades with verified
ordinary output selections and no outstanding frame or Bake work release
the startup fence.

Render preflight policy correlates a ticket with the exact native render
lease, scene, frame, subframe and published Grade signature. The ticket
identifies the lease by its epoch. Its terminal state owns the diagnostic,
and the waiting thread receives the original exception when available.
The gate checks ticket identity, queue membership and native activity
under its lock. A waiting worker can defer before admission.
Inline render callbacks require immediate service of their own ticket. A
live failure requests visible error output before delivery. Every frame
requires fresh validation of native graphs and effective output bindings.
The failed ticket must reacquire exclusive access before changing any graph.
Render and lifecycle failures recheck the live inventory after installing
error groups and retry once on incomplete or unverified protection. Detached or
lifecycle-invalidated tickets cannot revoke a replacement render's output.
The gate delivers each terminal result once. Thread wakeups, native activity
observations and Blender graph operations are covered by runtime and installed
tests.

The publication policy reserves an ordinary writer and confirms admission
after checking native activity again. Nested graph writes repeat reader,
callback and native job checks. An unreadable job or a callback during the
inspection defers the write. Only the exact parked render ticket can allow
its own render lease during preflight. Releasing lifecycle resources after a
reset requires an unchanged epoch and no outstanding ticket.
Ordinary fallback writes blocked by native readers are retried only while
the same record and node state still own the original output effect. Both
the pending and error graphs require native readback. A rejected pending
graph enters the error path. While error installation is unverified the
node reports that protection is unconfirmed. The magenta message requires
verification of the actual error graph.

Viewer freshness is tracked per scene and live Compositor node. A successful
evaluation acknowledges only the generations in its start snapshot. Between
main-thread collections each scene retains the first successful snapshot
at the highest epoch newer than its collected snapshot. Failures and late
receipts cannot displace it. Only collection changes visible freshness. Every
visible scene must match. Incomplete membership or visibility observations
retain bindings and keep the presentation pending. Reattachment and a retry
after a failed evaluation request allocate new generations. Rollback is
conditional on the binding still belonging to the failed transaction.

Parameter publication stages and packs the inactive bank before selecting it.
The fixed slots `BANK_A` and `BANK_B` use native selector indices 0 and 1.
Either slot can be active.
A damaged active bank requires verified error groups on all affected readers
before repair. Delivery checks the selector and the installed signatures on
every current reader, including previews. Losing publication authority stops
the transaction without rolling back a replacement. A selection or delivery failure attempts
selector restoration, checks the Blender readback, and fails closed for the
source's current users. During file save, the bank policy authorizes packing
dirty generated parameter images. The save handler verifies that Blender
reports a packed file and a clean image before
accepting a successful pack.

Bake policy bounds accepted requests and authorizes enqueue, helper start,
cancellation, publication, activation, rollback, and retirement. The accepted
request signature remains in policy state, while later policy events are scoped
to that request by the manager. Closure and changed inputs share one withdrawal
rule. Matching inputs leave the request alone. A cancelling worker keeps the
accepted signature, and withdrawing a publishing or activating request clears
its signature so the native receipt must roll back.
The execution runtime correlates receipts by
session and job ID. The manager validates the result signature before reporting
completion. Each request writes `bake.exr` in a unique artifact directory.
Preparing the kernels schedules an inspection. Under the publication gate
the manager rechecks the route, input identities and effective full-quality
output before freezing the scene. It repeats the checks after freezing and
compares demand again before helper dispatch. Only verified snapshots can
survive a cooperative pause. Recovery and ordinary work take alternating
turns. A later request can pass a blocked one only with confirmed independence.
Publication and activation recheck the current source signature and freshness
observations, including dependency generations. Incomplete update batches
invalidate all tracked sources. A new ID behind an unchanged route also
invalidates its receipt. A deferred publication retains
its finished artifact until admission is available, while an edit
discards it. The runtime serializes helper work and keeps snapshot files alive
until physical cancellation completes. Publication, activation, and rollback
share one gate admission. Runtime and installed tests cover the host
transactions and native pixel evaluation. The proof covers the policy's scalar
authorizations.

Publication and restoration write the Image validity marker only after the
packed pixels and metadata pass their checks. Rollback restores the previous
dependency baseline and preserves invalidations received during the attempt.
It requires the same operation, generation and complete reader set. The
adapter verifies metadata and selections after writing. Failed restoration
withdraws permission to replay the snapshot. Containment rechecks the
invalid schema and reader inventory before retirement.
A failed transaction can retire after confirmed restoration. If restoration
fails, retirement requires an invalid Image, a complete reader inventory and
verified error output for every reader. Incomplete containment keeps the
request and fences the affected output. Each retry obtains fresh admission
and repeats only containment. Replacement of Blender IDs discards recovery
work tied to the old IDs.

Use Bake selects the bound managed Image while it is valid and the live Grade
has no error. Each node keeps its own input receipt when returning to live
output or when inputs change. A mismatch displays a warning and leaves the
selection in effect. Returning to the recorded engine and inputs clears the
mismatch. A tracked source update persists on the receipt until a successful
rebake or explicit Image binding establishes a new baseline. Rebaking a shared
managed Image updates the pixels for all its readers. Each reader compares
its own live inputs against its own receipt.

The active receipt and the pending request can depend on different sources.
An edit exclusive to a pending route triggers a request check and leaves
the existing receipt alone. Rebaking also keeps a temporary watch on each
reader's previous sources. Rollback restores each binding and its own
outstanding warning, including edits seen during activation. Retirement
releases the temporary watches. Save, explicit invalidation and scheduled
reconciliation share one consumer. A rejected warning write retains its
obligation, and a nested edit cannot be acknowledged by an earlier write.
Explicit Image selection withdraws the old destination before observing
the new route. The Image, receipt and source binding must still belong to
that selection before the observation can establish a new baseline.

Gesture policy decides observer admission, handoff, participation, deferred
completion, and undo permission. Its runtime coordinator stores the per-window
registries and supplies observations to those decisions. A pending observer replaces
the current observer only after native installation succeeds. Activity is derived
from participating gestures; only the final participant releases a node. Native
gestures never authorize manual undo checkpoints. Reset preserves monotonically
allocated identities while invalidating previous observers and callbacks.

Each press owns at most one deferred handoff or finish. A stable timer
services a snapshot of pending observations. Registration failure leaves
the same work available to the persistent window observer. Finish displaces
handoff, and stale callbacks cannot complete a new gesture. Only a complete
window inventory can authorize cancellation for a vanished window.

Cancellation takes precedence over a replacement press and delayed finish.
An edit keeps its restoration baseline and participation until readback
confirms restoration, its owner disappears or a frame change supersedes the
edit. Failed restoration retries from the gesture timer. Only confirmed
changes to live targets may insert keyframes or request adapter-owned undo.

Section and Gizmo resets use the same gesture ownership. A reset captures
every affected group before writing, then verifies defaults before and after
notifying readers. Failure restores all captured groups. Until restoration
is confirmed, a conflicting edit cannot replace the baseline.

Auto Key captures authored fields and their actual values, including Warp
compensation. The press records its frame, arming state and animation binding.
Evaluation cannot replace an authored value or add unrelated channels.
A confirmed edit may finish on a later frame using its original value and
frame. If live RNA has changed, direct insertion requires one unambiguous,
editable F-Curve on the same bound Action and slot. Uncertain insertion
reports an animation error on the node. The adapter checks the entire batch
before inserting, rechecks each channel, and verifies the frame, value and
binding before continuing. Only verified native creation can establish a
new Action and slot. Unexpected mid-batch failure stops later inserts.
Blender may already have accepted earlier keys. Gizmo cancellation may
restore the original fields before evaluation, but loses that permission
once the frame epoch advances.

Collection bookkeeping is trusted runtime code, covered by ordinary tests.
Gesture proofs check scalar decisions using observations from that code: current
tokens, participation, deferred completion, and undo permission. They do not prove
list filtering, lookup, order preservation, or iteration. Stack order and
membership are likewise observed by the runtime; node policy proves how its
scalar rebuild authorizations are handled.

Effect consumers retain native handles and exception details, execute authorized
effects, and return observations. Native hit testing, event delivery, resource
validity, clean packing, GPU behavior, and thread affinity still require adapter
and installed-Blender tests. These proofs do not establish those host premises
or replace the real widget, save-dialog, and populated-Stack acceptance tests.

## Policy representation

The counts below measure stored fields or returned effects per transition.
A smaller effect record restricts combinations of permissions. It does not
imply that any lifecycle phases were interchangeable.

| Policy | Previous representation | Current representation |
| --- | --- | --- |
| Input capture | 17 state fields | 13 state fields |
| Appearance Distribution | Same 17 fields as capture | 10 state fields |
| Capture publication | 4 unchanged state fields | Stateless decision |
| Helper | 16 effect fields | 1 ordered command sequence |
| Host preparation | 8 effect fields | 1 operation and 1 completion |
| Capture ownership | 4 effect flags | 1 operation |
| Grade node | 8 effect fields and 2 reducer layers | 6 effect fields and 1 reducer |
| Bake | 2 withdrawal branches | 1 withdrawal rule, same 2 state fields |

## Working on a Grade proof

Start with the module that owns the decision. For example, the
[scheduler](src/policy/scheduler.py) decides whether a render takes priority
over a foreground plot. Its [proof](proofs/scheduler_proof.py) names the
claim `render_precedes_plot`. The mutation `ignore_class_order` changes the
priority comparison and requires that claim to detect the regression.
See the [Invariant authoring guide](../../libraries/invariant/README.md)
for the proof syntax.

From the repository root, focus on the claim or its mutation while editing.
Use the function name for `invariant.focus`.

```sh
buck2 build --remote-only -c invariant.focus=render_precedes_plot \
  '//products/perceptual-grade-blender:proof_scheduler[focus]'
buck2 build --remote-only -c invariant.focus=ignore_class_order \
  '//products/perceptual-grade-blender:proof_scheduler[focus]'
```

Run `[check]` for the scheduler's base obligations and mutation selectors.
It skips the solver runs on mutated policies. Use `[inventory]` to find
missing or newly declared names. Open the `inventory.txt` path printed by
the second command.

```sh
buck2 build --remote-only '//products/perceptual-grade-blender:proof_scheduler[check]'
buck2 build --remote-only --show-output '//products/perceptual-grade-blender:proof_scheduler[inventory]'
```

Review each difference against the intended behavior before editing
[`proofs/inventory.bzl`](proofs/inventory.bzl). Its `scheduler` entry maps the
runtime path `policy/scheduler.py` to the required claims, witnesses and
mutations. The same key selects `proofs/scheduler_proof.py` and the Buck target
`:proof_scheduler`. One runtime source can have multiple proof modules, as
`vectorscope` and `vectorscope_scope` do for `features/vectorscope/policy/scope.py`.

Build the full target to check the reviewed inventory and replay the mutation
counterexamples. Only the full proof supplies packaging evidence. The
[CI formatter](../../tools/ci/README.md#lint-and-local-formatting) checks
formatting and runs Ruff on the product's Python proof modules.

```sh
buck2 run //tools/ci:format --
buck2 build --remote-only //products/perceptual-grade-blender:proof_scheduler
```

## Product verification

Run the complete policy suite and the relevant runtime tests remotely.

```sh
buck2 build //products/perceptual-grade-blender:verify_policies --remote-only
buck2 test //products/perceptual-grade-blender/tests:policy_verification --remote-only
buck2 test //products/perceptual-grade-blender/tests:policy_preparation --remote-only
buck2 test //products/perceptual-grade-blender/tests:preparation_runtime //products/perceptual-grade-blender/tests:policy_render_preflight //products/perceptual-grade-blender/tests:scheduler //products/perceptual-grade-blender/tests:scheduler_render //products/perceptual-grade-blender/tests:vectorscope --remote-only
buck2 test //products/perceptual-grade-blender/tests:policy_node //products/perceptual-grade-blender/tests:policy_conversion //products/perceptual-grade-blender/tests:policy_bake --remote-only
buck2 test //products/perceptual-grade-blender/tests:policy_helper //products/perceptual-grade-blender/tests:policy_resources //products/perceptual-grade-blender/tests:policy_bank_publication //products/perceptual-grade-blender/tests:policy_gesture --remote-only
```

On pushes and pull requests, [CI](../../tools/ci/README.md#product-builds-proofs-and-tests)
checks this product's policies, PG 0.1.4 equations and extension package.
The selected tests include numerical comparisons with LUT-fit, GPU checks,
installed Blender behavior and native UI acceptance. All selected targets
belong to this product. They can build shared sources and tools as prerequisites.

The product's verifier regressions exercise assumption-guided expansion using
the helper policy and focused safety cases. They check that unreachable branches
are pruned while reachable errors, contradictory premises, and unsafe
assumptions still fail. Structural checks avoid machine-dependent timing limits.
