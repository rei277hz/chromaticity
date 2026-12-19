# Perceptual Grade reference

The source package is `color_tools.perceptual_grade_reference`. Its JSON CLI
runs with `buck2 run --remote-only //libraries/perceptual-grade-reference:evaluate`.
The [source-package README](src/README.md#settings-contract) describes the
current settings contract and stage equations.

The reference evaluates a signed Grade in Linear → Warp → Tone → Adaptance →
Appearance order. A Stack composes open Grades in either direction. Apply
forward Output once to the final result when required. It works in the
selected linear RGB gamut and has no upper brightness limit. Lean proves
the reset, black, peak and channel bounds of the real-valued map.

The package has no required Blender dependency. Its `BakeStack`
uses the current CPU `Stack` model. GPU baking reports that the current stages
have no shader until one is implemented.

The conservative rectangular Warp domain and its analytic real-arithmetic
invertibility derivation are documented with the
[`Warp6Settings` contract](src/README.md#warp-invertibility). A small Lean
file records arithmetic lemmas for the rational bounds. It is exposed through
`//products/perceptual-grade-next-blender:warp6_proof`. The wider DCTL Warp
domain uses the runtime numerical sector guard and is outside that analytic
guarantee.

Older Unified Chroma, tonal-web, and crossover material elsewhere in this
package documents superseded implementations. It does not specify the latest
model or establish implementation-correspondence evidence for its stage order.
