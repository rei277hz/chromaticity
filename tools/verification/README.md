# Verification and artifact gates

`buck2 build --remote-only //:verify` combines the PG 0.1.4 Lean proofs with
the shared Invariant and Blender runtime checks. Handwritten Python defines
machine behavior. Source-bound proofs supply build evidence and produce no
runtime code. See [the framework authoring guide](../../libraries/invariant/README.md).
The [Blender Grade policy guide](../../products/perceptual-grade-blender/POLICY.md)
describes the product's own requirements, proofs and delivery gate in
`//:verify_perceptual_grade`.

## Source-bound machine verification

The [verifier](../../libraries/invariant/verification/) reads a policy and
its `*_proof.py` module as Python syntax trees. It checks initialization and
preservation of declared invariants, function contracts, transition claims
and positive witnesses. It also checks helper calls, result types, definedness
and exceptional paths. Runtime code supplies observations such as collection
membership and native receipt identity. Adapter tests cover those premises.

Each proof owner lists its reviewed obligations in `POLICY_REQUIREMENTS` in
`proofs/inventory.bzl`. Each key selects `proofs/<key>_proof.py`. See the
[Invariant example](../../libraries/invariant/proofs/inventory.bzl),
[Blender runtime policies and coordinators](../../libraries/blender-runtime/proofs/inventory.bzl)
and [Grade policies](../../products/perceptual-grade-blender/proofs/inventory.bzl).
The [picker inventory](../../products/hdr-color-picker-blender/proofs/inventory.bzl)
lists only its shared proof dependencies.
The [Grade workflow](../../products/perceptual-grade-blender/POLICY.md#working-on-a-grade-proof)
shows how to check a single claim.

The [`invariant_proofs` macro](../../build_defs/invariant.bzl) checks file coverage
and declares one `invariant_proof` target per local key. Each target binds the
policy, proof module, required inventory, verifier sources and pinned Z3 wheel.
The checker verifies that its running modules and solver match those inputs.
Buck runs the base proof first, then checks each source mutation independently.
Each mutation must produce a concrete counterexample for every designated
claim, and the verifier must reproduce it in Python. Unsupported syntax,
inconclusive solver answers, timeouts and vacuous premises fail verification.

The final action checks the results against the same inputs and assembles
the SMT queries, normalized requirements, report and receipt. The receipt
binds the original and normalized proof, runtime source, inventory, verifier,
solver and report. The `[check]`, `[focus]` and `[inventory]` subtargets help
authors iterate without producing a package receipt. The default Buck timeout
is ten seconds per query.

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

`//products/perceptual-grade-blender:pg01_proof` checks Lean theorems in
[the fitting library](../../libraries/perceptual-grade-lut-fit/proofs/) using
pinned Lean and Mathlib. It audits transitive axioms.
[Compression.lean](../../libraries/perceptual-grade-lut-fit/proofs/PerceptualGrade/Compression.lean)
proves that increasing Compression Reach cannot raise relative chroma when
capacities are positive. At full reach, output chroma stays within the sampled
capacity at the adjusted lightness. Per-product numeric tests separately
exercise the implementations against the float64 reference.

## Archive integrity

Product archives contain the exact declared runtime sources. Proof bundles
remain outside the archive. Packaging checks mandatory claims, witnesses,
replayed mutations, complete input inventories and solver query hashes.
It compares every covered runtime source with its proof receipt. Changed or
missing evidence removes stale ZIPs and reports. The package report records
accepted source, report and closure hashes.

The [component packaging guide](../../build_defs/README.md) describes the source
ownership and private namespace layout checked by these gates.

The architecture gate rejects retired package imports, product cross-imports
and native dependencies in mathematical packages. The generic Invariant framework
has no Blender dependency. The Blender picker uses the shared
`blender_runtime` adapter. Grade has its own host integration and checks the
kernel against the [PG 0.1.4 reference](../../libraries/perceptual-grade-lut-fit/src/pg014_reference.py).
DCTL generation has no Blender dependency.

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
the symbolic policy proofs. The [Grade architecture](../../products/perceptual-grade-blender/ARCHITECTURE.md)
describes the host assumptions.

## Historical material

The machine INVARIANT sources, Z3 proofs/checkers, unfinished Rocq migration,
proof-specific tests and requirements, receipts and migration reports are
archived outside the source tree at `../perceptual-grade-proof-archive/` relative
to the repository root. The archive records original paths and file hashes.
Pre-cutout documentation is retained there as historical context.

The archived results apply only to their original inputs. The current gate
verifies the checked-in Python policies against their current Python proof
modules. Historical equivalence reports and the unfinished Rocq migration
remain outside its scope.
