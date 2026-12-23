# modCAM16 color core

Reusable Rust modCAM16-HK appearance, picker coordinates, ACES forward/inverse
transforms and ColorChecker kernels imported from the current working tree of
`modcam16-hk-ucs`. The crate remains `modcam16-color-core` with both `rlib` and
`cdylib` outputs. It is separate from the monorepo's Python `color-core`, whose
signed Grade appearance model has different numerical semantics.

`src/` owns the numerical implementation and checked-in ACES tables.
`references/colorchecker/` owns the official 24-patch source data and provenance
metadata used by Rust tests and the web product's independent OCIO oracle.
ColorChecker records keep the existing 18 chromatic patches in order. The web
picker uses absolute `J_HK` with 203-nit reference white at 100. Its centered
Cartesian channels stay inside the open unit disk and use the Blender Appearance
Distribution compressed saturation scale. The web picker selects its linear RGB
cube by view ID. The four ACES views share the Bradford-adapted AP1 cube from
0 to 1024, and the direct views use their selected display gamut and range.
Separate normalized profile APIs still use `J′` in `[0, 1]`.

```sh
buck2 build //libraries/modcam16-color-core:wasm --remote-only --show-output
buck2 test //libraries/modcam16-color-core:test --remote-only
```

The `:lib` target is a native Buck Rust library. Its external dependencies come
from the central [Rust catalogue](../../third_party/rust/README.md); the library
has no independent Cargo manifest or lockfile. The generated JavaScript/Wasm
package is consumed by the web product through
declared Buck dependencies. No Adobe application or source generator is needed
at build time. Source provenance and licensing boundaries are recorded in the
[web product](../../products/hdr-color-picker-web/ORIGIN.md).
