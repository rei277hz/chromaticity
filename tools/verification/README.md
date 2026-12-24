# Verification and artifact gates

`buck2 build --remote-only //:verify` combines the A02_1000 Lean proofs with
the shared Invariant and Blender runtime checks. Handwritten Python defines
machine behavior. Source-bound proofs supply build evidence and produce no
runtime code. See [the framework authoring guide](../../libraries/invariant/README.md).
The [Blender Grade policy guide](../../products/perceptual-grade-next-blender/POLICY.md)
describes the product's own requirements, proofs and delivery gate in
`//:verify_next`.

## Source-bound machine verification

The reusable source model, symbolic interpreter, obligation builder and concrete
counterexample evaluator live in `libraries/invariant/verification/`. Requirements name invariants,
function pre/postconditions, relational properties, witnesses, source mutations
and loop induction clauses. Initialization establishes the invariants; each
admitted event preserves them. Helper calls, result types, definedness, exceptional
paths and loop exits are checked against the actual implementation.

Exact identities distinguish booleans, integers and Unicode strings. Finite enum
labels use nominal solver values; unrestricted strings use codepoint sequences.
Arbitrary finite tuple queries retain duplicate and empty-input behavior. Loop
induction proves counting, universal checks and cyclic selection without bounding
sequence lengths. Requirements cannot assume an unproved helper summary.

The [Blender runtime requirements](../../libraries/blender-runtime/requirements/)
and [inventory](../../libraries/blender-runtime/requirements/inventory.bzl)
name the properties, positive witnesses and source mutations.
Counterexamples execute through ordinary Python; unsupported syntax, solver
unknown/timeouts, vacuity, missing claims and nonreproducing controls fail closed.
Native observations and receipt identity remain explicit adapter premises.

Each `invariant_proof` action declares the policy, `.inv`, mandatory inventories,
all verifier modules and pinned Z3 wheel as an exact closure. The checker validates
its executing modules and solver against those inputs. Successful artifacts include
SMT queries, the report and a receipt. The receipt binds the closure, source,
requirements, report and mandatory claim inventories.
Current Buck actions use a ten-second per-query timeout and Z3 4.15.4.

```sh
buck2 build --remote-only //libraries/invariant:verify //libraries/blender-runtime:verify
buck2 test --remote-only //libraries/invariant:tests
buck2 test --remote-only //tools/verification/tests:invariant_packaging
```

The interpreter, contract binding, supported Python semantics, build tools and
Z3 are trusted. The checker is not itself proved correct by Lean. Native behavior,
scheduling fairness and unconditional eventual recovery remain outside these
protocol proofs.

## Lean mathematics

`//products/perceptual-grade-next-blender:a02_proof` checks Lean theorems in
[the fitting library](../../libraries/perceptual-grade-lut-fit/proofs/) using
pinned Lean and Mathlib. It audits transitive axioms. Per-product numeric tests
separately exercise the implementations against the float64 reference.

## Archive integrity

Product archives contain exact declared runtime sources; proof bundles remain
outside the archive. Packaging checks mandatory claims, witnesses, replayed
mutations, complete input inventories, and that each shipped policy source matches
its proof receipt. Changed or missing evidence removes stale ZIPs and reports
rather than leaving a previously accepted artifact. The package report records
accepted source, report and closure hashes. Native safety assumptions are not
expanded by an archive integrity check.

The [component packaging guide](../../build_defs/README.md) describes the source
ownership and private namespace layout checked by these gates.

The architecture gate rejects retired package imports, product cross-imports
and native dependencies in mathematical packages. The generic Invariant framework
has no Blender dependency. The Blender picker uses the shared
`blender_runtime` adapter. Grade has its own host integration and checks the
kernel against A02_1000. DCTL generation has no Blender dependency.

```sh
buck2 test --remote-only //tools/verification/tests:package_boundary //tools/verification/tests:invariant_packaging
buck2 test --remote-only //tools/verification/tests:archive //tools/verification/tests:grade_archive
buck2 test --remote-only //tools/architecture/tests:components
```

## Runtime and native regressions

Framework tests exercise typed function bindings, exact domains, immutable
effects, initializer validation, Store preview/commit behavior and App/Store
identity isolation. Policy and product tests exercise scheduler/output traces,
worker occupancy, retries, ownership and native adapter behavior. Installed
tests load real extension archives in pinned Blender.

The Blender Grade installed tests cover animation, Undo, native display,
publication, bake artifacts and helper retirement. Their finite traces complement
the symbolic policy proofs. The [Grade architecture](../../products/perceptual-grade-next-blender/ARCHITECTURE.md)
describes the host assumptions.

## Historical material

The machine INVARIANT sources, Z3 proofs/checkers, unfinished Rocq migration,
proof-specific tests and requirements, receipts and migration reports are
archived outside the source tree at `../perceptual-grade-proof-archive/` relative
to the repository root. The archive records original paths and file hashes.
Pre-cutout documentation is retained there as historical context.

The archived results apply only to their original inputs. Archived DSL sources,
generators, receipts and historical equivalence reports are not inputs to the
shared `.inv` proofs. The current gate verifies the checked-in Python source
and its current obligations; it does not claim preservation of all historical
formal obligations or revive the unfinished Rocq migration.
