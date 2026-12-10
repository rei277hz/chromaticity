# Native export guards

Standalone Grade closes the appearance chart after the Appearance stage and
applies H–K repair using the signed energy of that state. Output density and
optional saturation compression run before projection at the resulting J_A
and hue. The appearance ray is centered at D65. The boundary decoder includes
Bradford adaptation to ACES white and tests the native ACEScg/AP1
`[0, 1024]³` cube.
Shader and Compositor Grades return the tested AP1 value directly in ACEScg
and convert it to other scene spaces without clipping signed RGB channels.
Grade Stack keeps its open-range forward and inverse behavior. Input RGB repair
is absent. Both guards remain separate from raw appearance handoffs and can be
exercised independently.

H–K repair retains carried energy rather than recovering it by subtracting
rounded lightness and chroma. Its requested square is rationalized on the
negative-energy branch. The reference knee, energy repair, bounded lightness
lift and hue-preserving chroma reduction are unchanged. Negative H keeps the
raw state for the boundary guard. The graph reuses known chroma and offset
sockets; static magnitude bounds permit ordinary arithmetic where squared
operands are provably representable, otherwise scaled norms and explicit
representational saturation remain active.

## Boundary geometry and native correction

The boundary is parameterized by normalized neutral response `t`, hue `h`,
and normalized radius `u`, with `C = r_white * t * (1-t) * u`. A fixed
D65/203-nit, Bradford-adapted AP1 context owns the matrices and white limit.
The CPU evaluator loads immutable geometry from the packaged
`output_boundary.npz` through `PreparedGrade.boundary`. The native templates
carry the corresponding seed in a packed float image. All supported Grade
controls and scene working spaces use the same boundary geometry.

`//products/perceptual-grade-next-blender:boundary_resource` generates the asset and
its validation report through the portable `:boundary_generator`. Code and
packaged resources are separate Buck dependencies to avoid a generator cycle.
The versioned resource retains the geometry, matrices and sampling contract
needed by the native correction. Runtime loading validates schema, arrays,
context and recorded gate metadata; it never repeats the dense root solve or
silently regenerates missing/incompatible data. Generation is a build-time cost,
while resource loading and native image packing remain runtime costs. The current
image-sized CPU fixture measures median loading at about 27 ms; see
[EVIDENCE.md](EVIDENCE.md) for exact producer identities, costs and timing limits.

The retained seed is a sampled representation of fixed cube geometry. This
change does not replace it with the compact fitted coefficients in the old
`d65_boundary.npz`; that alternative requires its own native implementation,
accuracy, storage and node-count comparison.

The packed float32 image has **513 hue columns × 321 response rows** and uses
bilinear Non-Color/channel-packed sampling. Three channels store separate
RGB-face tangent root estimates. The rows allocate 128 cells to `t=0…0.9`
and 192 to `t=0.9…1`; the final hue column closes the periodic seam. Storage
is **2,634,768 bytes (2.51 MiB)**. These are geometric root seeds, not RGB
colour-grading samples.

Shader sampling interpolates four nearest texels explicitly at level zero.
Implicit screen-space mip filtering would mix unrelated geometric coordinates;
the Compositor uses its native bilinear Map UV operation.

The guard returns a legal direct AP1 decode at its requested chroma. For an
illegal decode it searches the ray from neutral at the same achromatic
energy and hue. The requested chroma and the extrema of the cube's three
cone responses bound the search. The guard tests the smallest sampled
face-radius estimate and the upper bound, then bisects the bracket. The
native graphs use 24 iterations for float32, and the float64 CPU evaluator
uses up to 53, stopping when no intermediate radius is representable.
Each candidate passes through the inverse response function and the AP1
matrix. The guard saves the decoded RGB of the largest tested radius whose
three channels are finite and inside `[0, 1024]`.

A compensated white-energy difference and fifth-order expansion preserve the
distance to white through a normalized energy deficit of `0.1`. The same stable
deficit supplies the neutral response and the physical chroma radius.
The initial legal radius is zero, yielding the neutral at the requested
energy. At or below black the guard returns black, and at or above the white
energy limit it returns AP1 white. Radius and pole-margin diagnostics describe
the returned value. Scene-space conversion uses that native AP1 value and can
produce negative Rec.709 channels.

## Independent acceptance

The boundary accuracy limit is **`0.001` absolute error in a limiting native
AP1 channel**, in linear units on the `[0, 1024]` cube. The independent
float64 oracle identifies interior-energy rays that it projected and selects
the channel closest to either face of the cube, including exact ties. Direct
decodes close to a face keep the ordinary Grade RGB tolerance. Black and
white endpoints have explicit checks.

All scene spaces use the same face test. The assessment converts the measured
scene RGB error to AP1 and scores its limiting channels. The isolated guard
fixtures also record the remaining scene RGB error as a diagnostic. In the
complete Grade assessment, that remaining error must meet
`max(1e-4, 0.05 * abs(reference))` in every scene channel.
The native guard socket must produce finite, valid RGB inside `[0, 1024]`.

The build-time generator records seed and corrected-radius errors against an
independent bracketed float64 solve. Its 183,680 deterministic float32 probes
include all 163,840 cell centers, random positions, both tips and float32
neighbors of selector boundaries. The generator runs these probes at build
time. The packager checks the canonical resource layout and finite, nonnegative
error measurements. The loader validates the packed arrays, recorded errors
and probe count. Radius magnitudes are diagnostic.

The historical `tests:guards` fixture rendered native Shader and Compositor
probes with matching float32 carried-energy inputs. It covered the
worst measured cell centers, previously difficult face changes, near-white
values and subnormal energy, as well as random interior/exterior samples.
The reference adapter bypasses only the optional capacity seed and retains the
reference decoder and 56-step boundary solve.

The historical GPU report also ran the `gpu_guards` fixture on Eevee and
Compositor GPU. It shared the independently defined float32 probe corpus
with the CPU tests and wrote `guard-internal.json` with the worst face
sample, channel, actual and reference AP1 values, and radius diagnostics.

The table below contains historical measurements. Its corrected-radius limit
is diagnostic, not a current acceptance threshold; the active accuracy gate is
the limiting-channel absolute AP1 error described above.

The following Blender 5.2.2 measurements belong to the historical 2D-enabled
delivery. Current asset-bound receipts are listed in [EVIDENCE.md](EVIDENCE.md):

| Internal or isolated check | Historical gate | CPU maximum | Available GPU maximum |
| --- | ---: | ---: | ---: |
| H–K coordinates, robust and bounded paths | `1e-5` | `2.02935e-7` | `3.53562e-7` |
| H–K carried energy | `1e-5` | `2.44019e-6` | `2.44019e-6` |
| Returned projected radius diagnostic, including inward rounding | `2e-5` | `1.57196e-5` | `1.62929e-5` |
| Isolated guarded scene RGB, three spaces/two contexts | `1e-4` | `2.44202e-5` | `2.48430e-5` |

Every tested native AP1 channel is exactly within `[0, 1024]`; all decoded
validity outputs are true. The historical radius measurements cover projected
interior-energy rays; preserved direct values, endpoint policies and forced
neutral fallback have separate assertions. The H–K fixtures exercise both the general and
statically bounded implementations. GPU coverage is Linux software OpenGL
llvmpipe, not physical GPU or Metal acceptance.

All five CPU guard tests passed in the historical acceptance batch, recorded in
`buck-out/nodes-stage3-final/acceptance-tests.log`. The permanent GPU fixture
passed all 14 cases of 256 samples; its source-bound results are included in
that historical GPU report. These receipts do not certify the current generated
asset and loader; current build identities belong to [EVIDENCE.md](EVIDENCE.md).

An earlier development run of geometry generation and its complete finite gate
took **10.57 seconds**. A later pre-packaging breakdown measured about 5.99 seconds
for the same fixed work. These historical timings are generation costs, not
current runtime loading latency. Current asset generation/loading, native
evaluation and complete graph counts belong to the handoff reports linked from
[EVIDENCE.md](EVIDENCE.md).
