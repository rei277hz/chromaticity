# Horizontal working-space gamut limiter

Grade closes the appearance chart after Appearance. **Limit to Gamut** reduces
chroma at fixed `J_A` and hue to fit the scene working space's `[0, 1024]³`
RGB cube. The target follows Linear Rec.709, Linear Rec.2020 or ACEScg.
The limiter maps lightness at or below black to black and lightness at or
above the white endpoint to white. Disabling it retains signed and over-range
RGB. Grade Stack keeps its entries open-range and applies the optional limit
once, after LUT interpolation and conversion to the working space.

## Capacity resource

The `//products/perceptual-grade-next-blender:boundary_resource` target builds
`output_boundary.npz` (schema 4). It stores one table per working space in
the order Linear Rec.709, Linear Rec.2020, ACEScg. Each table samples 1,024
lightness rows centered between black and the white endpoint, and 256 evenly
spaced hue columns around the full turn. For each sample the build brackets
the RGB cube intersection and performs 48 bisection steps along the chroma
ray. A uint16 code stores `log₂(C_max / |J_A|)` over the range −16 to 16.

The loader checks the schema, viewing conditions, white endpoint, dimensions
and data type. Runtime never regenerates a missing or invalid table. Native
graphs use a single immutable 256 × 3,072 RGBA32F atlas with the three
tables stacked vertically. The red channel holds the log saturation.

## Horizontal limit

The atlas supplies local chroma capacity `B` at the pixel's lightness and
hue. Interpolate log saturation across lightness and wrapped hue, subtract
two quantization codes and convert back to saturation. Where adjacent hue
samples form a local minimum, smooth the crease between nearby cube faces.
Multiply the resulting saturation by `|J_A|` to get `B`.

Decode the point at chroma `B` in the working space. Its red, green and blue
deficits from the brightest channel give the contributions of cyan, magenta
and yellow, respectively. Divide each deficit by the largest deficit, raise
it to the fourth power and normalize the three weights to sum to one. Tied
deficits receive equal weight. If all deficits vanish, use thirds. The
weights blend the three Threshold values into `T` and the three Limit values
into `L`. This convex blend keeps both controls within their authored ranges
as the working space, hue and lightness change.

The limiter maps the input ratio `x = C / B` directly to an output ratio
`y`. At the defaults of Threshold 0.8, Limit 1 and Roll-off 1.2, the mapping
is hard clipping, `y = min(x, 1)`. That rule applies whenever `L = 1` or
`T = 1`. For `L > 1` and `T < 1`, the mapping leaves ratios through `T`
unchanged and maps ratios at or above `L` to 1. Between those points it
uses the ACES parametric shoulder with shared Roll-off `p`.

```text
k = 1 − ((1 − T) / (L − T))^p
y = T + (x − T) / (1 + k × ((x − T) / (1 − T))^p)^(1/p)
```

[ACES 1.3 Reference Gamut Compression](https://docs.acescentral.com/rgc/specification/)
applies the shoulder to each channel's normalized distance from the brightest
RGB channel. Here it acts once on the J–C radius. A pixel whose weakest RGB
channel is near zero can already be above the ACES threshold while its J–C
radius is still below the local threshold. In that case ACES changes the
pixel and this limiter leaves it alone.

Decode the trial color at chroma `B × y`. If it falls outside the cube,
take one secant step toward the neutral at the same lightness. The first
limiting RGB face determines the scale applied to both opponent coordinates.
The target sits 0.001 linear units inside that face. A final channel clamp
handles outward rounding. An otherwise neutral Grade preserves legal source
RGB exactly unless the soft shoulder applies to that pixel.

## Affected Only inspection

The Output page plots the scene working space's primaries and white point
over a CIE 1931 xy diagram. The colored density uses the final pixel
chromaticities in that space, weighted by alpha. Black has undefined xy
and contributes no density.

**Affected Only** compares open-range and limited RGB to isolate every pixel
changed by compression or clipping. This includes colors already inside the
working gamut. The mask applies to the diagram and the selected node's
result preview. With **Limit to Gamut** off, these pixels show their
original open-range colors. With it on, they show the limited colors.
Other pixels appear black in the preview. The original alpha is preserved
throughout.

## Historical sampled-boundary and H–K export implementation

The material below records an earlier implementation. Its sampled AP1
geometry, H–K export repair, root searches, and acceptance receipts are
historical and do not describe the current capacity tables or Grade output.

### Historical boundary geometry and native correction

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

### Historical independent acceptance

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
