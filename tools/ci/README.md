# GitHub CI and formatting

CI checks only `products/perceptual-grade-blender`, including its policy
proofs. [Lint](../../.github/workflows/lint.yml) and
[Build and badges](../../.github/workflows/build.yml) run for pull requests
targeting `main` and for pushes to `main`. Topic-branch commits are checked in
the pull request context instead of running the same workflows again on push;
commits reaching `main` receive a post-merge run, which can publish the badges.
Both workflows use the local
`setup-buck2` composite action, which installs a checksum-verified standalone
Buck2 binary and retains its bundled prelude. Release `2026-10-15` contains the
existing `2026-10-14-9a1876786f32806f6b65fc51f4c1c3077efc38a5` binary.

## Pre-PR dependency check

Run `tools/ci/check_dependency_urls.sh` from the working copy before submitting
a PR. The previous `tools/ci/check_debian_package_urls.sh` command runs the same
expanded check. This step runs outside the hosted workflows.

The script builds `//tools/ci:dependency_url_preflight` in a temporary
Buck2 project with the working copy's pin maps. Buck2 can reuse files from
remote content storage after a HEAD request even when its action cache is
disabled. The temporary project omits that storage address so Buck2 must
download the files and verify their SHA-256 digests. The check continues
after individual failures and cleans up on exit.

- [Debian packages](debian_package_urls.bzl) include the native libraries
  used by Blender and the GUI tests. Register new Debian pin maps there.
- [Blender pins](../../third_party/blender_pins.bzl) supply both the builds
  and this check. It covers Linux x64 and macOS arm64 distributions of
  Blender 5.3.1 and 5.2.6 LTS, plus the two platform wheels for `bpy` 5.3.1.
  The check downloads both platforms' files on Linux without mounting a DMG,
  unpacking an archive, or running Blender.
- The [Perceptual Grade release record](../release/perceptual_grade.bzl)
  pins the Blender node library from the signed downstream sync. Preflight
  checks the same download and SHA-256 as the release build.

Rust dependency versions are centralized in [`third_party/rust`](../../third_party/rust/README.md).
There is not yet a safe live crates.io freshness check. Buck's current download
API requires a known checksum, while sparse-index metadata changes as crate
releases arrive. A pre-PR check must wait for a Buck-managed way to retrieve
that metadata without requiring worker Internet access.

## Lint and local formatting

The shared `//tools/ci:format` runner checks formatting and runs Ruff and Buck's
Starlark linter in CI and locally. Under `products/perceptual-grade-blender`, Buildifier
formats `BUCK`, `BUCK_TREE`, `PACKAGE`, `.bzl` and `.bxl` files, including the
reviewed proof inventory in `proofs/inventory.bzl`. Taplo formats TOML
configuration, `.toml.in` templates and the shared `products/versions.toml`
registry. Ruff formats and lints only `*_proof.py` files under the product's
`proofs/` directory. This includes new, untracked proofs. Runtime Python,
tests, other products and JSON files stay outside this Python check.

The proof formatter uses a line length of 100 and isolated settings. Ruff
rule E712 is disabled because a policy effect can be `Optional[bool]`.
The assertion `value == False` must reject `None`. The `--fix` option applies
formatting and reports any remaining lint errors without rewriting assertions
to satisfy lint rules.

Run the same Buck2 command locally from a Git or Sapling working copy root. Buck2
resolves checksum-pinned Buildifier, Ruff and Taplo inputs for the shared runner.

```sh
buck2 run //tools/ci:format --
# Apply Buck, Starlark, TOML and Python proof formatting for the extension
buck2 run //tools/ci:format -- --fix
```

## Product builds, proofs, and tests

[The CI selection](targets.json) builds `:verify_policies`, `:pg01_proof`
and `:extension`. The first two check the runtime policies and the Lean
proofs for the PG 0.1.4 equations. The CI selection check requires every
declared Grade proof in both `:verify_policies` and `:policy_evidence`, and
requires the extension to consume that evidence bundle. This covers distinct
proofs for the same policy source. The selected tests cover Grade preparation,
CPU and GPU behavior, packaging and installation. Native Blender tests
exercise render preflight, continuous slider dragging, undo, image saving
and Stack preparation.

`:release_bundle` exercises the release archiver with the current development
packages. It checks that different Blender serializations of the same graphs
produce identical ZIPs and that changed graphs or incorrect hashes stop the
export. The [release target](../release/README.md) additionally requires both
archives to match the recorded release hashes.

`:preparation` and `:stack_cpu` use synthetic colors and controls evaluated
by the [PG 0.1.4 reference](../../libraries/perceptual-grade-lut-fit/src/pg014_reference.py).
The prepared Grade checks cover the open forward and inverse transforms,
all three Output gamuts and alpha preservation. The CPU Stack checks compare
open forward and inverse results at LUT vertices. `:persistent` renders the
same synthetic mixed Grade through both the native Compositor and Shader.
It compares open and compressed results in XYZ for ACEScg, Linear Rec.709
and Linear Rec.2020, and checks alpha.

`:package` counts nodes in the generated Shader and Compositor Grade graphs.
It also counts scalar operations that depend on pixel data and applies
separate CPU and GPU weights. Warp, forward Output and the rest of the
graph have separate budgets. PG 0.1.4 retains the Warp invariant J² + 50 M.
The new shoulder adds one scalar operation per pixel in each graph and
preserves the node counts.
These are static estimates before backend fusion. Run timing and benchmark
reports on demand using the product's Buck targets.

The Blender suite `:dctl_pg01_parity` checks the standard PG 0.1.4 DCTL.
It compares Blender pixels directly with the compiled DCTL, including all
three output gamuts, partial travel and independent clipping. Buck generates the
`:quality_report` fixture from the compiled FP32 PG 0.1.4 DCTL and the live FP64 LUT fitter's `PG 0.1.4`
model. The suite checks all five modes, both open round trips, and the
reference round trip on 2,190 synthetic colors per case. It also checks
that both localized files have the same numerical code and controls.
No private LUTs, photos or graded EXRs are required.

Every selected label belongs to `products/perceptual-grade-blender`.
The [dependency guard](check_targets.py) rejects external validation
targets and retired proof namespaces. The extension owns the Lean check
and reads its [source files](../../libraries/perceptual-grade-lut-fit/proofs)
from the fitter. Shared sources, resources and toolchain dependencies may
build as prerequisites.

CI uses its [Debian runtime](Dockerfile)
with local execution in a disposable checkout, without requiring a remote
execution service. The CI container allows 65,536 open files for concurrent
processes. Its helper requires `CI_DISPOSABLE_CHECKOUT=1` and a `CI_CACHE_DIR`
outside the checkout; it changes that checkout's managed `.buckconfig` block to
local execution. Do not invoke it in an active development checkout.

## Reports and badges

Each workflow run retains its own build and test evidence. Public badges update
automatically from the latest published default-branch push run and describe the
selected product targets. The badges become available
after the first default-branch push run publishes the `ci-status` branch.
Their linked summary records the commit, timestamp, target results, and workflow
run.

Build counts come from Buck's target build report. Test counts come from actual
test-result events, not from successful compilation of test executables. Each
suite is one selected Buck test target and may contain many test cases.
Synthetic download checks are excluded; skipped, failed, missing, and incomplete
results remain visible and cannot produce an all-passing badge. Reports and logs
are retained as workflow artifacts for 14 days, including when commands fail.

The Markdown report is also appended to the GitHub Actions step summary. Its
test catalog lists each selected target ID, a purpose maintained in
[`targets.json`](targets.json), the suite result, duration, and attempt count.
Durations sum Buck-reported execution time across attempts, so parallel suites
can make the sum differ from the workflow's wall-clock time. Skipped and omitted
results and test discovery events are not counted as attempts. A rerun result
counts only when Buck reports its duration. Duration is `n/a` when there is no
completed timing or any counted attempt has a missing or invalid duration; the
report records such timing gaps as issues. Rows with measured durations sort
from longest to shortest, followed by suites without complete timing.

Only a default-branch push run can update the public `ci-status` branch. The
final publishing job alone has repository write permission; it publishes two SVG
badges and their JSON/Markdown summary without committing to the source branch.
Older runs cannot overwrite newer published results. Cancelled runs retain the
previous published result and its original timestamp. No personal access token,
GitHub Pages site, or external badge service is required. Repository rules must
allow the workflow's `GITHUB_TOKEN` to write `ci-status`; do not protect that
generated branch with source-branch review requirements. Forks should update
the README badge URLs to their own repository.
