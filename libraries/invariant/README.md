# Invariant

Invariant checks a small, pure Python policy against a separate Python proof
module. Edit the policy and its proof side by side. Buck runs the verifier and
Z3 during the build. The extension ships only the handwritten policy.

## Check one change

Open the repository root in your editor. [Pyright configuration](../../pyrightconfig.json)
gives each proof directory its own policy import root. The
[marker declarations](typing/invariant_spec.pyi) provide signatures and
completion. No Python package installation is needed for these imports.
The verifier reads the proof as an AST and never imports or executes it.

Start with the [lifecycle policy](src/lifecycle.py) and its
[proof](proofs/lifecycle_proof.py). A cancelled worker may still occupy its
slot. The claim checks three consequences of cancellation.

```python
from invariant_spec import machine, claim, assume
from src.lifecycle import State, Event, new, step

machine(State, Event, step, initializers=(new,))


@claim
def cancellation_retains_occupancy(state: State, event: Event) -> None:
    assume(event.kind == "cancel")
    after, effects = step(state, event)
    assert after.leases == state.leases
    assert after.busy == state.busy
    assert not effects.reclaim
```

Use the function name to select just that claim. Quote Buck subtargets so the
shell leaves the square brackets intact.

```sh
buck2 build --remote-only -c invariant.focus=cancellation_retains_occupancy \
  '//libraries/invariant:lifecycle_proof[focus]'
```

For a product example see the [Grade scheduler workflow](../../products/perceptual-grade-blender/POLICY.md#working-on-a-grade-proof).

| While editing | What Buck checks |
| --- | --- |
| `[focus]` with `-c invariant.focus=<name>` | One claim, witness, contract with postconditions, or mutation. A mutation checks its detectors on both the original and changed policy and replays the counterexamples. |
| `[check]` | All ordinary obligations and every mutation selector. Skips solver runs on changed policies. |
| `[inventory]` | Lists missing and unlisted names and proposes the current lists for review. Leaves the checked-in inventory alone. |
| Default target | Requires the reviewed inventory, proves the original policy, runs every mutation and assembles the evidence. |

```sh
buck2 build --remote-only '//libraries/invariant:lifecycle_proof[check]'
buck2 build --remote-only --show-output '//libraries/invariant:lifecycle_proof[inventory]'
buck2 build --remote-only //libraries/invariant:lifecycle_proof
buck2 test --remote-only //libraries/invariant:tests
```

## Write a proof

Put each proof in `proofs/<key>_proof.py` directly under the owning component.
Use the same key in `POLICY_REQUIREMENTS` in that component's `proofs/inventory.bzl`.
Set `runtime_source` relative to `src/` and list the required `properties`,
`witnesses` and `mutations`. Buck rejects missing, unregistered or nested proofs.
For example, the [framework inventory](proofs/inventory.bzl) uses `lifecycle`
for [`lifecycle_proof.py`](proofs/lifecycle_proof.py). A product that only uses
shared proofs can list those dependencies in its
[own inventory](../../products/hdr-color-picker-blender/proofs/inventory.bzl).

Use an explicit `from src.… import …` for the policy and import only the
markers you use from `invariant_spec`. The policy path must match the module in
the Buck rule. Imports precede one `machine(State, Event, step, initializers=(new,))`
declaration. Decorated functions follow. Use direct type annotations, unique
names, and plain positional parameters. There are no arbitrary top-level calls,
wildcard imports, aliases, or Python test fixtures in a proof.

* **Claims** quantify over every value of the typed parameters that satisfies
  the `assume` clauses. Write assumptions first, then single assignments or
  fixed-length tuple unpacking, then one or more assertions. Each assertion
  must follow from the original premises. An earlier assertion cannot justify
  a later one or hide an unsafe expression.
* **Witnesses** use the same syntax with `@witness`. One input must satisfy all
  assertions together. A witness demonstrates that the desired behavior can
  occur. Contradictory assumptions fail both claims and witnesses.
* **Invariants** use `@invariant` on a predicate with signature
  `(state: State) -> bool` and one return expression. Every initializer must
  establish the predicate and each admitted event must preserve it. A
  `Literal` event kind gives each variant its own checks. Claims about valid
  states can explicitly use `assume(predicate(state))`. Policies can also
  use claims alone.
* **Contracts** use `@contract(target)` on a function with the parameters of
  `target` followed by its typed `result`. Write `requires(...)` before
  `ensures(...)`. Calls must satisfy preconditions. Each function body is
  checked, including helpers that no claim calls.
* **Mutation controls** select one expression in a policy function and
  replace it in memory. Use the original parameter or local variable names
  in the selector. Each detector must be an earlier claim or a contract with
  postconditions. For a contract, every postcondition must detect the change.
  A mutation needs a unique structural match and a concrete Python replay
  for every designated detector.

For example, these declarations belong after the machine declaration with
`witness`, `mutation` and `change` added to the marker imports.

```python
@claim
def no_double_start(state: State, event: Event) -> None:
    assume(state.busy)
    assume(event.kind == "start")
    assert not step(state, event)[1].start


@witness
def admit_initial_worker() -> None:
    assert step(new(), Event("start", 1))[1].start


@mutation(step, detects=(no_double_start,))
def admit_busy_worker(state: State) -> None:
    change(not state.busy and not state.stopping, to=not state.stopping)
```

```sh
buck2 build --remote-only -c invariant.focus=admit_busy_worker \
  '//libraries/invariant:lifecycle_proof[focus]'
```

When adding or renaming a claim, witness or mutation, inspect `[inventory]`
and update the reviewed lists for that key in `proofs/inventory.bzl`.
The full build rejects omissions, unexpected names and duplicates.

## Read a failure

Buck prints diagnostics from the remote action, including source locations.
A counterexample can show the input records, local values and the assertions
that failed when replayed through Python. Other failing assertions may need
different inputs. A failed replay never turns a failed claim into a success.

| Diagnostic | What to inspect |
| --- | --- |
| Contradictory premises | Check whether the assumptions and parameter domains admit any input. |
| Unsafe evaluation | Check the reported operation, including optional values, indexing, division and preconditions. Only earlier assumptions can guard later ones. |
| Unreachable witness | Find a single path that satisfies every assertion. |
| Mutation selector | Compare the expression with the policy and the reported match locations. |
| Missing counterexample | Check whether the changed branch is reachable and the detector actually observes the regression. |
| Solver inconclusive | Use the reason and focused check to isolate the query. A timeout fails the proof. |

## Inspect the evidence

```sh
buck2 build --remote-only --show-output \
  '//libraries/invariant:lifecycle_proof[report]' \
  '//libraries/invariant:lifecycle_proof[receipt]' \
  '//libraries/invariant:lifecycle_proof[timings]'
```

The base proof runs once. Buck can then schedule and cache each mutation
independently. Assembly checks that all stages agree on the inputs, obligation
coverage, solver queries and replays. Only a successful full build produces
package evidence. The receipt binds the exact policy, authored proof,
normalized requirements, reviewed inventory, verifier, solver and report.
Each obligation records the hash of its complete SMT query. Solver timings in
seconds are a separate output and do not affect the package.

## Scope of the proof

A policy defines frozen records, initializers, a pure transition function and
acyclic helpers. A transition returns a state/effects pair or a record with
`state` and `effects` fields. The supported subset includes immutable scalars,
records, fixed and variadic tuples, optional scalar values, assignments,
conditionals, constructors and `dataclasses.replace`. Use `None` for absence.

Established assumptions can prune a branch only when its full path condition
is demonstrably false. The verifier retains inconclusive branches and checks
premise safety separately. Unsupported syntax fails verification.

Collection scans and updates, host callbacks, native observations and effect
execution belong in adapters. Test those boundaries separately. The proof
covers the modeled implementation and declared obligations. It does not
establish host behavior, operating system behavior or scheduling fairness.
