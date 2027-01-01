# Perceptual Grade releases

## Reproduce the reviewed ZIPs

Use a clean checkout of the Chromaticity revision that contains the
[release record](perceptual_grade.bzl) and the matching product sources.
The record can land after the product source commit. Keep the revision
containing the record with the release notes so later changes to main or
the version registry cannot affect a replay.

```sh
buck2 build --remote-only //:perceptual_grade_release --out buck-out/releases
```

This builds both attachments and checks their SHA-256 hashes before
exporting either ZIP. For a fresh build, use a new isolation directory and
disable the remote action cache.

```sh
buck2 --isolation-dir "release-$$" build --remote-only --no-remote-cache \
  //:perceptual_grade_release --out buck-out/rebuilt-release
```

The tag must match the product version in [the registry](../../products/versions.toml).
For `v0.2.0-beta`, the
[source commit](https://github.com/rei277hz/chromaticity/commit/bbe842a997825c35fbc3a8b6b5e00a8a3ea20e20)
has committer time `1798822407` (2027-01-01 16:53:27 UTC). ZIP members store
`2027-01-01 16:53:26` because DOS dates have two-second resolution and no
time zone. Extractors that assume local time can use `TZ=UTC`.

The filesystem modification times of exported ZIPs are separate from their
contents. To set them to the full recorded second on Linux, run

```sh
buck2 build --remote-only '//:perceptual_grade_release[record]' --out buck-out/release.json
epoch=$(jq -r .source_epoch buck-out/release.json)
touch -cm -d "@$epoch" buck-out/releases/*.zip
```

Blender can write different bytes for identical node graphs. Normal extension
builds still generate and validate their own library. For releases, Buck
downloads one [archived library](https://github.com/rei277hz/perceptual-grade/blob/01609a5bd0d0d00696674bf0faf0371307274c6e/kernel/node_templates.blend)
from the signed downstream sync and verifies its SHA-256. The archiver checks
the generated library against its index, substitutes the archived library
and changes only `blend_sha256` in the index. The entire resulting index must
match its reviewed digest. Changes to graph descriptors or shader hashes
stop the build. All other members come from the current packages. Use the
repository's worker image for matching ZIP compression.

## Prepare the next release

1. Select a clean product revision on main. Keep the output of its signed
   [downstream sync](../../products/perceptual-grade-blender/tools/sync_downstream.sh).
   Confirm that the downstream commit identifies that source revision.
2. Update `tag`, `source_commit`, `source_epoch` and `downstream_commit` in
   [the record](perceptual_grade.bzl). Copy the sync's SHA-256 values for
   `kernel/node_templates.blend` and `kernel/node_templates.json` into
   `template_sha256` and `index_sha256`. A later Blender build can give
   different values. The sync's development ZIP has different timestamps.
3. With those inputs in place, compute the two new attachment hashes. This
   subtarget checks the template and index and exports only a checksum file.

   ```sh
   buck2 build --remote-only '//:perceptual_grade_release[candidate_checksums]' \
     --out buck-out/SHA256SUMS
   ```

4. Review the inputs and checksums. Set `blender_sha256` and `dctl_sha256`
   in the record, then run the fresh build above. Investigate any mismatch
   before updating a reviewed hash. Commit the record and reproduce the
   release from that clean checkout before publishing.

## Product version bumps

After publishing a GitHub Release in `rei277hz/perceptual-grade`, update the
development version for the product with

```sh
python3 tools/release/bump_product_version.py perceptual_grade v0.2.0-beta
```

The command requires an exact, published GitHub Release tag matching the
product's current version in `products/versions.toml`. It increments that
product's patch version and edits only the registry. Review and commit the
change separately. Publishing a source sync does not bump product versions.
