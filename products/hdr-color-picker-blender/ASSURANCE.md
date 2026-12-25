# Picker assurance boundaries

The picker installs private copies of reusable libraries and owns its own App.
It shares color mathematics with Perceptual Grade and has an independent lifecycle. See
[the shared App runtime](../../libraries/blender-runtime/README.md).

The picker uses handwritten Python policies for attempt, GPU health, retry,
startup and ownership, plus shared lifecycle and execution coordinators.
Invariant checks the [runtime proofs](../../libraries/blender-runtime/proofs/)
against those sources with Z3. Shared
actor-owned Stores validate typed inputs and results. The Blender adapter
retains exact App/Store identities and tracks physical retirement.
Native observations remain explicit premises with separate integration checks.

Packaging checks the final ZIP inventory and exact bytes against declared source
inputs and requires proofs bound to the shipped policy sources.
Unsafe paths, destination conflicts, missing or altered source members,
and build/proof payloads reject the archive. The ZIP contains private dependency
packages and product resources. The picker has no runtime JSON resources.
Archive integrity checks establish what is shipped. Native integration tests
cover Blender behavior separately.

Picker math tests compare against the web picker's independent appearance
reference and check all five linear RGB cubes, the D65 center, and coordinate
round trips. A separate radius-fit test checks the provenance of the saturation
scale. GPU conformance and installed Blender tests exercise slice computation,
the active display conversion, brush writes, workers, and independent extension
lifecycles. Driver lifetimes, Python finalizer scheduling, and Blender internals
remain beyond those finite tests. Grade's Lean proofs apply to A02_1000. The
picker uses a separate color model.

The picker ships the Blender host's private actor runtime. Its lifecycle
coordinator runs the policy in `blender_runtime/coordinators/lifecycle.py`.
The packager checks the source-bound proof for that coordinator. The standalone
lifecycle example in the verifier library has a separate model and proof.

```sh
buck2 test --remote-only //tools/verification/tests:archive //products/hdr-color-picker-blender/tests:packaging
buck2 test --remote-only //libraries/hdr-color-picker-core/tests:math
buck2 test --remote-only //products/hdr-color-picker-blender/tests:native
buck2 test --remote-only //libraries/blender-runtime/tests:app //libraries/blender-runtime/tests:physical_ownership
```

[Display limits](DISPLAY.md) retain the physical HDR, manual painting and
macOS/Metal acceptance gates.
