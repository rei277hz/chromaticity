# PG 0.1.3 Grade parameters

Each of the two Grade banks contains one 512 × 1 RGBA32F image of
8,192 bytes. Schema 31 packs an exact Tone spline and the parameters
for every open stage. The consuming node supplies [Output](OUTPUT.md)
through private inputs.

## Parameter slots

| Slots | Contents |
| --- | --- |
| 0–2 | Linear-to-cone matrix red column, blue column and neutral row sums |
| 3 | Black Level, moving fade endpoint, initial Tone slope and a reserved one |
| 4 | Four positive Tone source landmarks in J |
| 5–8 | Four Tone segments, each with a secant and its two endpoint tangents |
| 9–12 | Source start, destination start and both widths per segment |
| 13–15 | Decode matrix rows with neutral gains in alpha |
| 16 | Tone active, Warp rotates, Grade identity and Warp scales flags |
| 17–22 | Toning origin and five targets in native M opponents, with lightness and reciprocal outgoing interval width |
| 23 | Saturation Contrast, linear saturation gain, raw saturation pivot and Warp Exposure protection threshold |
| 24–41 | Six Warp sectors with three texels each |
| 42–53 | Twelve forward half-sectors with angular offset, arc width, normalized left tangent and curvature |
| 54–59 | Exposure at each primary and the change to the next one |
| 60–443 | Regional saturation gain as four local cubic coefficients for each of 384 intervals |
| 444–511 | Reserved |

Reserved slots contain zero in RGB and one in alpha. The slot constants and
packing checks live in [grade_parameters.py](../../src/kernel/grade_parameters.py).

## Warp

The inverse uses three texels per destination sector. The first contains the hue offset, destination
gap, midpoint fraction and starting Exposure. The second contains the left,
middle and right hue tangents and ending Exposure. The third contains the
three density gains and a reserved one. [Warp preparation](../../src/kernel/warp6.py)
requires six positive gaps winding exactly once. The two half-sectors
interpolate hue with rational quadratics and density with linear gain.
Both directions use the same three density values per sector. For
fraction t and gains a, b and c, set x = 2t − 1 and use
`b + max(−x,0) × (a−b) + max(x,0) × (c−b)`.

The forward graph indexes equal 30° half-sectors directly. The first
coefficient pair is in radians. Dividing both tangents by the secant gives
a normalized left tangent L and right tangent R. With local position t,
the arc fraction is `t × (L × (1 − t) + t) / (1 + (L + R − 2) × t × (1 − t))`.
The curvature slot holds `L + R − 2`. These are exact segment coefficients.
There is no color grid or sampled hue approximation.

Exposure uses the final hue to interpolate the six stops linearly. For
colorfulness `M`, lightness `J` and **Exposure · Protect Gray** threshold `h`, the effective stops
are `exposure × M² / (M² + (h × J)²)`. Neutral colors, including black,
receive zero stops. At saturation `M / |J| = h`, half the exposure applies.
The gain scales all three chart coordinates.

## Appearance and Output

Regional saturation preserves J. At full weight, one stop doubles M,
including for chromatic inputs at J = 0. The global contrast pivot
is `M / |J| = 0.54`.
For native evaluation, preparation samples the gain at four equally
spaced points per interval in absolute J, from zero to the 1,000-nit
landmark. A single nearest texel read and three multiply-adds approximate
the gain at the pixel. The final value extends above the landmark.
The inverse uses the reciprocal of the same gain.

The node owns three [Output](OUTPUT.md) controls and a Clip Negative
switch. A separate 103 × 33 immutable scene image holds the cone samples
and scene matrices. Stack LUTs contain only the open composition.
