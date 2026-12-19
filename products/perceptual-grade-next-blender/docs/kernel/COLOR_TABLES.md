# Six-stage Grade parameters

## Current parameter contract

Next uses parameter schema 23. Processing follows Linear → Warp → Tone →
Adaptance → Appearance → Output. Each of the two Grade banks contains one
512 × 1 RGBA32F parameter image. It packs the Tone table, Linear and decode
matrices, stage flags, Adaptance targets, Appearance controls, and
six Warp anchor records. Each image is 8,192 bytes.

The Tone stage includes Black Compression up to 10 nits. Appearance stores
Saturation Contrast, Saturation Pivot, Shadow and Highlight Chroma,
Tone Crossover, its 0.25×–2× width, and five chroma compression controls.
Private inputs on each consuming node carry the Output controls.

Each Warp anchor uses two texels. The first holds exposure stops and the
radial hue offset used to find inverse sectors. The second stores the 2 × 2
anchor matrix in row-major order. Native and compute paths interpolate
the same coefficients. The matrix is calculated once per preparation.
The red channel of `WARP_SCALARS_SLOT` holds Warp's shared Half-Influence
Saturation. The reference model certifies every active Warp before evaluation.

### Parameter slots

| Slots | Contents |
| --- | --- |
| 0–256 | 257 Tone jets |
| 257–259 | Linear-to-cone matrix red column, blue column, and neutral row sums |
| 260–261 | Tone scalars and four Tone domain targets |
| 262–264 | Three decode matrix rows, with neutral gains in alpha |
| 265 | Grade flags |
| 266–270 | Adaptance scalars and four target texels |
| 271 | Saturation Contrast, Saturation Pivot, Tone Crossover and Chroma Compression Strength |
| 272 | Shadow Chroma, Highlight Chroma, Tone Crossover Width and Appearance active flag |
| 273 | Warp Half-Influence Saturation |
| 274–285 | Six Warp records, two texels each |
| 286 | Decoded Saturation Knee, Compression Slope, Shadow Slope Transition and Highlight Slope Transition |
| 287–511 | Reserved |

Every bank uses the same fixed layout. Texels in reserved slots have zero in
RGB and one in alpha. The slot constants and packing checks live in
[`src/kernel/grade_parameters.py`](../../src/kernel/grade_parameters.py).

### Warp exposure

Warp interpolates exposure stops between adjacent input hues. For input
chroma `C`, lightness `J_A` and shared Half-Influence Saturation `h`, the
effective exposure in stops is `exposure × C² / (C² + (h × J_A)²)`.
Neutral colors, including black, always receive zero stops. At modCAM16
saturation `C / |J_A| = h`, half the interpolated exposure applies. The gain
approaches full strength at high saturation and scales both lightness and
the transformed opponent coordinates.

### Appearance shoulder

The Grade stores the compressed Saturation Knee `u` in [0, 0.95], default
0.65. Preparation decodes it to `k = (34.09902169100728 / 75) u / sqrt(1 − u²)`
for slot 286. The absolute slope times `k` must be at most 0.90 and the
shadow transition must precede the highlight transition. Positive strength
activates Appearance even when all earlier chroma adjustments are neutral.
The shoulder acts last in Appearance. Stack inversion expands it before
solving the earlier radial mapping.

### Stack Output

Grade Stack uses composition schema 14 and inverse schema 10. Its single
RGBA32F configuration texel holds the LUT size, its square and cube, and
the reciprocal atlas height. See [stack_config_pixels](../../src/kernel/lut.py).
The packed LUT stores the base and three edge vectors for interpolation.
The consuming node applies [Output](OUTPUT.md) after returning to working RGB.
