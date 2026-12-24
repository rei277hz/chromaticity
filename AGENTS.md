# Visual Output Consistency

- Treat authoritative Grade settings as the source of truth; generated kernels and displayed results are derived data.
- A last-good result may lag while a replacement is being built. Never present a partial or stale result as current.
- If a Grade kernel cannot be updated or recovered, never silently bypass the Grade or keep rendering its stale output as if it were current. Fail closed with a visible error and magenta output that preserves alpha; stop a render when the host provides a reliable way to do so.
- Reconcile derived Grade kernels after file load and before rendering.
- Blender `ID.users == 0` does not prove that undo history has released an ID. Keep published pending/error fallback node groups retained with a policy-authorized fake user; reuse only freshly manifest-validated groups and never reclaim published or legacy fallbacks during ordinary cleanup.

# State Machine Design

- Store only independent facts needed to decide transitions or enforce safety. Derive readiness and other redundant values from authoritative state instead of storing duplicate flags.
- Include only events and effect fields that have a real caller or contract. Keep effects empty when a transition has no effect to request; for declarative policy effects, return the resulting policy on idempotent transitions when consumers must reconcile external drift.
- Represent absence with `Optional[T]` and `None`, not sentinel values such as an empty string. Keep annotations and formal requirements consistent with that choice.
- Preserve asynchronous safety with the smallest useful correlation data. Accept a completion only when its signature or generation still matches current demand; use a generation when equal signatures cannot make results interchangeable or request ordering is not guaranteed.
- Treat a machine's returned effects as the sole authorization for the external side effects they represent. Route every such mutation through an effect consumer; use composition so one decision applies all required operations, without class inheritance or direct side effects in callbacks and error handlers.

# Validation Scope

- Do not run tests, proofs, lint, formatting checks, or other validation for `libraries/perceptual-grade-core` or `products/perceptual-grade-blender`.
- CI checks only `products/perceptual-grade-next-blender`, including its policy proofs. Shared build and tool dependencies are permitted, but unrelated validation targets are not.
- Keep CI target selection and formatting scoped to that product; do not use repository-wide validation selectors.

# Development Execution

- Run builds, tests, proofs, and other executable validation only through Buck2 with remote execution (`--remote-only`). Do not run test modules, build scripts, proof scripts, or other validation directly from the local shell.
- The shared `//tools/ci:format` runner may check and format files in its fixed next-blender scope. Other local formatter use is permitted only for a specifically identified code range; keep it scoped to `products/perceptual-grade-next-blender`.
- The shared formatter runner is the specific exception to remote execution. Use `buck2 run //tools/ci:format --` to check formatting and `buck2 run //tools/ci:format -- --fix` to format the selected next-blender files and run Starlark lint. Buck2 builds its pinned formatter tools, then the runner edits or inspects the checkout because formatting operates on working files.
- Non-Buck2 build and validation scripts are strictly forbidden. Configure or deploy a compatible remote execution environment as needed, then use Buck2 for the actual build and validation work.
- Fetch external dependencies through Buck-managed client/daemon download actions such as `http_file`/`ctx.actions.download_file`. Verify pinned checksums before supplying artifacts to remote actions through CAS.
- Remote execution workers must not require external Internet access. Do not move downloads into ordinary `ctx.actions.run` commands or enable worker DNS/Internet access to make builds pass. Mirror fallback must preserve the client/daemon download boundary; if the pinned Buck API cannot express it, report that limitation instead of bypassing the boundary.
- Do not use `local_only=True` as a substitute for Buck-managed downloads. Under `--remote-only`, Buck rejects actions that cannot execute remotely; there is no per-rule local-execution exception.

# Contributing with Sapling

- Keep the working copy on the local `main` bookmark. To sync it, first ensure the working copy is clean, then run `sl pull -B main`, `sl bookmark -f -r remote/main main`, and `sl goto main`. `sl pull` fetches commits; it does not switch the working copy by itself.
- Commit directly on the active local `main` bookmark. Do not create a separate topic bookmark for routine changes. Local commits may remain ahead of `remote/main` until they are submitted or pushed.
- Make signed commits with `sl commit -m "..."`. Use `sl amend` or `sl amend -m "..."` to update the latest unpublished commit. Do not amend commits already pushed to a shared branch or PR; add a follow-up commit instead. When GPG pinentry is needed, do not attempt the command in the agent shell; give the user the exact commit or amend command to run in an interactive terminal.
- Before submitting a PR, run `tools/ci/check_dependency_urls.sh` from the working copy. It checks each distinct URL and SHA-256 pair for Debian packages, native Blender distributions, and `bpy` wheels with a fresh Buck2 download.
- Keep Debian package pins in the maps loaded by `tools/ci/debian_package_urls.bzl`. Add new Debian pin maps there. Keep Blender archive and `bpy` wheel pins in `third_party/blender_pins.bzl` so the builds and preflight use the same downloads.
- When the user requests one PR containing multiple local commits, confirm that the GitHub repository's default branch is `main`, then push the local `main` head to one remote PR branch with `sl push --rev main --to <pr-branch> --create default`. Create one PR from that branch with `gh pr create --repo rei277hz/chromaticity --base main --head <pr-branch>`. The PR branch must preserve the local commits atop `remote/main`, and the local working copy stays on `main`. Verify the PR base, head, commit list, and uniqueness. Use `sl pr submit` when a PR per draft commit is intended.
- After a PR is merged, sync and return to `main` with `sl pull -B main`, `sl bookmark -f -r remote/main main`, and `sl goto main` before starting the next change.
- Check `sl status` before committing. Do not commit local build outputs or tool state such as `buck-out/` or `.sl/`.
