# chromaticity

[![Lint](https://github.com/rei277hz/chromaticity/actions/workflows/lint.yml/badge.svg?branch=main)](https://github.com/rei277hz/chromaticity/actions/workflows/lint.yml)
[![Linux build targets](https://raw.githubusercontent.com/rei277hz/chromaticity/ci-status/builds.svg)](https://github.com/rei277hz/chromaticity/blob/ci-status/README.md)
[![Linux test suites](https://raw.githubusercontent.com/rei277hz/chromaticity/ci-status/tests.svg)](https://github.com/rei277hz/chromaticity/blob/ci-status/README.md)

Color grading, HDR color pickers, and reusable color-science libraries for
Blender, DaVinci Resolve, and the web.

Build/test badges update automatically from the latest published default-branch
push run and cover the selected Next Blender builds and tests. They become
available after the first publication; see [CI and badge reporting](tools/ci/README.md).

## Products

Each product owns its application, packaging, and acceptance tests. Blender
extensions bundle private dependencies and have independent lifecycles.

| Product | Description |
| --- | --- |
| [Perceptual Grade](products/perceptual-grade-blender/README.md) | Preserved Blender grading, analytic baking, and scopes |
| [Perceptual Grade Next](products/perceptual-grade-next-blender/README.md) | New Blender grading implementation; delivery and acceptance remain incomplete |
| [HDR Color Picker for Blender](products/hdr-color-picker-blender/README.md) | HDR color authoring for Grease Pencil |
| [HDR Color Picker for the web](products/hdr-color-picker-web/README.md) | Browser picker and image processing with WebGPU/Wasm |
| [Perceptual Grade DCTL](products/perceptual-grade-dctl/README.md) | Single-node A02 grading for DaVinci Resolve |
| [Perceptual Grade handbook](products/perceptual-grade-book/README.md) | Maintained English/Chinese handbook for the latest reference model, with identified historical and lagging material; HTML, PDF, and EPUB |

The preserved Grade product and the rebuilt Blender product have separate
contracts and evidence. The rebuilt product owns its state-machine policies,
requirements, proofs, and installed acceptance tests. Consult their READMEs for
current status, build commands, and installation.

## Libraries

Libraries own reusable implementation and component tests. Product-specific
behavior and installed acceptance remain with the products.

| Library | Responsibility |
| --- | --- |
| [Invariant](libraries/invariant/README.md) | Typed Machines, actor-owned Stores, source-bound verification, and runtime contracts |
| [Blender runtime](libraries/blender-runtime/README.md) | App lifecycles, execution helpers, native ownership, and registration |
| [Color core](libraries/color-core/README.md) | Shared Python color mathematics, ACES 2, and Grade modCAM16 |
| [Color DCTL](libraries/color-dctl/README.md) | Reusable DCTL matrix, chromaticity, and transfer helpers |
| [Perceptual Grade core](libraries/perceptual-grade-core/README.md) | Preserved grading mathematics, scopes, catalogs, and policies |
| [Perceptual Grade kernel](products/perceptual-grade-next-blender/docs/kernel/README.md) | Native Linear/Tone/Color graphs and guarded export, owned by the rebuilt Blender product |
| [Perceptual Grade reference](libraries/perceptual-grade-reference/README.md) | Reference algorithms and numerical investigation |
| [Grading image study](libraries/grading-image-study/README.md) | Study image changes across a series of grading control values |
| [HDR Color Picker core](libraries/hdr-color-picker-core/README.md) | Picker coordinates, controls, and authoring rules |
| [modCAM16 color core](libraries/modcam16-color-core/README.md) | Rust picker appearance model, ACES kernels, and reference fixtures |
| [modCAM16 decomposition](libraries/modcam16-decomposition/README.md) | Rust image decoding, camera/ICC interpretation, and decomposition |

## Build entry points

Linux x86_64 builds use pinned Buck2 with remote execution. NativeLink is the
service currently configured for this checkout; it is one compatible backend,
not a project requirement. Install Buck2 with the
[CI tooling instructions](tools/ci/README.md). Contributors need access to a
compatible remote execution service and a Linux x86-64 worker with the tools
required by the targets they build. If no shared service is available,
contributors may need to deploy their own remote execution platform.

Configure Buck2's execution, action-cache, and content-addressable storage
endpoints, TLS, and instance in the `[buck2_re_client]` section of
[.buckconfig](.buckconfig). Set `[remote_execution].worker_image` to the worker's
immutable SHA-256 image identity. The checked-in settings identify the
maintainer's current service. The execution platform in
[toolchains/remote_execution.bzl](toolchains/remote_execution.bzl) requests
`OSFamily`, `ISA`, and `worker-image` properties; configure the service to match
them or adapt that mapping for the chosen backend. Update the worker identity
when its tools or system dependencies change.

Run builds from the repository root with `--remote-only`:

```sh
buck2 build //:hdr_color_picker_web --remote-only --show-output
```

The example builds the web app's deployable ZIP. Other product commands are in
the linked READMEs above. Development builds and validation require remote
execution; CI uses its own disposable runtime as described in the CI guide.

Handwritten Python defines policy behavior; Invariant checks source-bound
requirements with Z3, and Lean verifies color mathematics. Native behavior and
physical-device acceptance require separate evidence. See the
[verification guide](tools/verification/README.md) for targets and limits.

### Perceptual Grade release attachments

Build from a clean working copy whose revision matches `remote/main`. The
committer timestamp for that exact revision is used for the attachment files and
their ZIP members. Set the exported ZIP file mtimes after Buck copies them out.

```bash
(
  set -eu
  status=$(sl status)
  test -z "$status"
  source_commit=$(sl log -r remote/main -T '{node} {get(extras, "committer_date")}\n')
  IFS=' ' read -r source_revision source_epoch _ <<< "$source_commit"
  test "$(sl log -r . -T '{node}')" = "$source_revision"
  release_dir="buck-out/releases"

  buck2 build --remote-only //:perceptual_grade_release \
    -c "perceptual_grade_release.source_epoch=$source_epoch" \
    --out "$release_dir"
  for attachment in "$release_dir"/*.zip; do
    touch -cm -d "@$source_epoch" "$attachment"
    test "$(stat -c %Y "$attachment")" = "$source_epoch"
  done
)
```

The version comes from `products/versions.toml`. Both product archives use the
same `v<version>-alpha` release tag in their filenames. The directory contains
`perceptual_grade-<tag>.zip` for Blender and
`perceptual_grade_dctl-<tag>.zip` for DaVinci Resolve. The DCTL archive contains
`en/Perceptual-Grade.dctl` and `zh-Hans/Perceptual-Grade-zh-HANS.dctl`, with both
license files at the root. Install one language edition. Each archive member uses the commit's UTC calendar
time in its DOS timestamp. The timestamp has no timezone field, and odd seconds
round down to the previous even second. The tag labels the attachments, and
both product metadata versions come from the shared registry.

## Development documentation

| Guide | Contents |
| --- | --- |
| [Component packaging](build_defs/README.md) | Source ownership, Buck Python dependencies, and private extension packages |
| [CI and formatting](tools/ci/README.md) | Workflow triggers, local checks, and badge publishing |
| [Verification](tools/verification/README.md) | Proofs, archive integrity, integration tests, and evidence boundaries |
| [Rust dependencies](third_party/rust/README.md) | Central dependency lock, Reindeer targets, and crate fixups |
| [Web dependencies](third_party/web/README.md) | Pinned npm archives, Node, and browser tooling |

## License

Original source code in this monorepo, including the Blender products, shared
libraries, and DCTL, is licensed under either the [MIT License](LICENSE-MIT) or
the [Apache License, Version 2.0](LICENSE-APACHE), at your option
(`MIT OR Apache-2.0`). Separately identified third-party materials, assets, and
archived distributions retain their own licensing.

Each Blender extension ZIP and its Corresponding Source are additionally offered
under `GPL-3.0-or-later`. The Blender products' `LICENSE` files are packaging
inputs for that distribution grant; they do not replace the root source-code
licenses. See the handbook's [licensing explanation](products/perceptual-grade-book/docs/book/src/reference/license.md)
([简体中文](products/perceptual-grade-book/docs/book/zh-Hans/reference/license.md)),
including the procedure for publishing the exact source used to build a release.
