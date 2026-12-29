# PG 0.1 Grade parameters

Each of the two Grade banks contains one 512 × 1 RGBA32F image of
8,192 bytes. Schema 28 packs an exact Tone spline and the parameters
for every open stage. The consuming node supplies [Output](OUTPUT.md)
through private inputs.

## Parameter slots

| Slots | Contents |
| --- | --- |
| 0–2 | Linear-to-cone matrix red column, blue column and neutral row sums |
| 3 | Black Level, Shadow, Midtone and White Contrast |
| 4 | Four positive Tone source landmarks in H–K brightness units |
| 5–8 | Four Tone segments, each with a secant and its two endpoint tangents |
| 9–12 | Source start, destination start and both widths per segment |
| 13–15 | Decode matrix rows with neutral gains in alpha |
| 16 | Tone active, Warp rotates, Grade identity and Warp scales flags |
| 17–22 | Toning origin and five targets in raw opponents, with lightness and reciprocal outgoing interval width |
| 23 | Saturation Contrast, linear saturation gain, raw saturation pivot and padding |
| 24 | Warp Neutral Protection, shadow and highlight saturation in stops and constant 1 |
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

## Appearance and Output

Regional saturation preserves H–K magnitude. At full weight, one stop
doubles `C / |J_A|`. The global pivot uses the same raw units.
The node owns three [Output](OUTPUT.md) controls and a Clip Negative
switch. A separate 103 × 33 immutable scene image holds the cone samples
and scene matrices. Stack LUTs contain only the open composition.
