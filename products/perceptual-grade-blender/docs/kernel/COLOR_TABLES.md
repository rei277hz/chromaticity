# A02_1000 Grade parameters

Each of the two Grade banks contains one 512 × 1 RGBA32F image of
8,192 bytes. Schema 26 packs an exact Tone spline and the parameters
for every open stage. The consuming node supplies [Output](OUTPUT.md)
through private inputs.

## Parameter slots

| Slots | Contents |
| --- | --- |
| 0–2 | Linear-to-cone matrix red column, blue column and neutral row sums |
| 3 | Black Level, Color Follows Contrast, Tone Tangent stops and Shadow Contrast |
| 4 | Four positive Tone source landmarks in H–K brightness units |
| 5–8 | Four Tone segments, each with a secant and its two endpoint tangents |
| 9–12 | Source start, destination start and both widths per segment |
| 13–15 | Decode matrix rows with neutral gains in alpha |
| 16 | Tone active, Warp rotates, Grade identity and Warp scales flags |
| 17–22 | Toning origin and five targets in raw opponents, with lightness and reciprocal outgoing interval width |
| 23 | Saturation Contrast, linear saturation gain, decoded pivot and square root of compression strength |
| 24 | Warp Neutral Protection, decoded Saturation Knee, Compression Density and constant 1 |
| 25–42 | Six Warp sectors with three texels each |
| 43–54 | Twelve forward half-sectors with angular offset, arc width, normalized left tangent and curvature |
| 55–66 | Density at each half-sector start and the change to its end |
| 67–72 | Exposure at each primary and the change to the next one |
| 73–511 | Reserved |

Reserved slots contain zero in RGB and one in alpha. The slot constants and
packing checks live in [grade_parameters.py](../../src/kernel/grade_parameters.py).

## Warp

The inverse uses three texels per destination sector. The first contains the hue offset, destination
gap, midpoint fraction and starting Exposure. The second contains the left,
middle and right hue tangents and ending Exposure. The third contains the
three density gains and a reserved one. [Warp preparation](../../src/kernel/warp6.py)
requires six positive gaps winding exactly once. The two half-sectors
interpolate hue with rational quadratics and density with linear gain.

The forward graph indexes equal 30° half-sectors directly. The first
coefficient pair is in radians. Dividing both tangents by the secant gives
a normalized left tangent L and right tangent R. With local position t,
the arc fraction is `t × (L × (1 − t) + t) / (1 + (L + R − 2) × t × (1 − t))`.
The curvature slot holds `L + R − 2`. These are exact segment coefficients.
There is no color grid or sampled hue approximation.

Exposure uses the final hue to interpolate the six stops linearly. For
chroma `C`, lightness `J_A` and Neutral Protection `h`, the effective stops
are `exposure × C² / (C² + (h × J_A)²)`. Neutral colors, including black,
receive zero stops. At saturation `C / |J_A| = h`, half the exposure applies.
The gain scales all three chart coordinates.

## Appearance

The compressed saturation pivot is fixed at 0.5. The compressed Saturation
Knee ranges from 0 to 0.95 and defaults to 0.65. Preparation decodes both
with `k(u) = (34.09902169100728 / 75) u / sqrt(1 − u²)`. The magnitude of
Compression Density (`compression_slope`) times the decoded knee must be at most 0.90. Compression
uses a reciprocal shadow axis below `|J_A| = 80` and a straight line above it.
Stack inversion expands the shoulder before undoing Saturation and Contrast.
A point beyond the inverse shoulder has no open preimage.

## Stack Output

Grade Stack uses composition schema 18 and inverse schema 14. Its single
RGBA32F configuration texel holds the LUT size, its square and cube, and
the reciprocal atlas height. See [stack_config_pixels](../../src/kernel/lut.py).
The packed LUT stores the base and three edge vectors for interpolation.
The consuming node applies [Output](OUTPUT.md) after returning to working RGB.
