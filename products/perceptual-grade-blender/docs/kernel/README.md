# PG 0.1.1 native Grade

The [lut-fit reference](../../../../libraries/perceptual-grade-lut-fit/src/pg011_reference.py)
defines the PG 0.1.1 transform. Buck packages its [control specification](../../../../libraries/perceptual-grade-lut-fit/src/pg011_spec.py)
with the extension. [Grade settings](../../src/kernel/settings.py) remain
authoritative for each edit. Convert a full slider record with `from_pg011`
and export a snapshot with `Settings.pg011_controls(output)`.

## Open processing order

1. Apply the Linear matrix and enter signed JMh as `(J, M cos h, M sin h)`.
   The Linear basis uses D65 and the red and blue rays of Rec.709 color
   bars, all normalized to unit XYZ luminance Y. These CR and YB references
   stay fixed across working spaces. Spread and Heading scale and rotate
   the two linear Cb/Cr offsets at fixed Y. Balance then scales each
   resulting XYZ reference by `2^(−balance)`. The Gizmo uses the 75% bar
   amplitude only to place its encoded signal targets.
2. Apply Warp Hue and Density on the input hue sectors at fixed J.
   Both linear halves of the density interpolation use a single
   midpoint, avoiding inconsistent half-sector rounding.
3. Map `|J|` with a monotone rational quadratic spline. Scale J and M
   by the ratio of mapped to input lightness. At J = 0 use the initial
   slope, with its reciprocal for the inverse. Toe Lift shifts the
   first positive input in negative EV and sets its tangent automatically.
   The Midtones tangent depends on the neutral Toe proportion, so a
   Toe edit leaves it fixed. Midtone and White Contrast multiply the
   respective tangents in stops.
4. Multiply M by `2^(regional stops × fade)` at fixed hue and J,
   including the full shadow gain at J = 0. The inverse negates the stops.
   Black Level then maps signed J with a moving fade endpoint
   `E = 36 + 9 × lift / max_lift`, where `max_lift = 45 × (1 − √0.1)`.
5. Select Toning offsets by post-lift `|J|`. Smoothstep from zero to
   Shadows, interpolate linearly through Low Midtones, Midtones, White
   and Highlights, then continue the final line. Add the interpolated
   offset to the native M opponents. The inverse subtracts it.
6. Apply Saturation Contrast about the raw pivot `M / |J| = 0.59`, then
   multiply chroma by the global Saturation gain. Only Gizmo drawing
   and pointer handling convert saturation to a screen position.
7. Apply Warp Exposure on the final hue and decode back to working RGB.

The chart uses the ACES 2 JMh cone basis. For
`t = (FL × |cone|)^0.42 / 27.13`, response magnitude is `t/(1+t)`
through t = 1 and `(1+t)/4` above it. The decoder therefore recovers
t as `4r−1` for response magnitudes r above 0.5. Both directions
restore the original sign. Reference white at 203 nits maps to J = 100.

Stack entries exchange open color in either direction. An inverse entry
undoes the operations in reverse order. The consuming node applies
[RGB Output](OUTPUT.md) once, after interpolation for a Stack.

## Prepared data and publication

The portable [preparer](../../src/kernel/prepare.py) derives immutable
parameters from a Grade snapshot. The [parameter bank](COLOR_TABLES.md)
holds spline coefficients, conversion matrices and Grade controls. Two
banks allow publication to validate the inactive image before switching
readers. The selected bank and kernel are checked on file load and before
rendering.

The Buck generator builds Shader and Compositor templates in advance.
[Runtime binding](../../src/kernel/node_templates.py) validates the manifest,
topology and owned resources. Preparation schema 10, manifest schema 22,
marker v26, kernel schema 34 and parameter schema 29 identify the current
model and graphs. Private Output inputs
carry node settings across both live and Bake wrapper groups. Stack composition
schema 23, inverse schema 18 and Bake fingerprint schema 15 invalidate
LUTs and images prepared under the previous model.

## Verification

From the repository root, use the product's Buck targets.

```sh
buck2 build --remote-only //products/perceptual-grade-blender:{pg01_proof,verify_policies,extension}
buck2 test --remote-only --keep-going \
  //products/perceptual-grade-blender/tests:{preparation,warp6,output,dctl_pg01_parity} \
  //products/perceptual-grade-blender/tests:{stack_cpu,stack_gpu,stack_shader,lut} \
  //products/perceptual-grade-blender/tests:{node_templates,template_receipts,compositor_validity,persistent} \
  //products/perceptual-grade-blender/tests:template_parity_{shader,compositor}_{grade,stack}
```

The [Lean proofs](../../../../libraries/perceptual-grade-lut-fit/proofs/PerceptualGrade/Grade.lean)
model each stage as a partial relation over real triples. With nonsingular
matrices, certified monotone splines, consistent hue representatives and the
stated physical parameter bounds, reversing the order and direction recovers
each reachable open Grade or Stack input uniquely. Targets outside the image
have no inverse. [Output](../../../../libraries/perceptual-grade-lut-fit/proofs/PerceptualGrade/Output.lean)
proves that relative chroma decreases or stays fixed as Strength increases,
full Strength bounds it by the sampled capacity, and clipping is idempotent.
Clipping loses information, so Output is excluded from this inverse claim.

The [Warp and Tone](../../../../libraries/perceptual-grade-lut-fit/proofs/PerceptualGrade/Ray.lean)
proofs include positive centered gains and Tone's limiting gain at J = 0.
[Regional saturation](../../../../libraries/perceptual-grade-lut-fit/proofs/PerceptualGrade/Regional.lean)
retains the shadow gain on that plane. The proofs concern real arithmetic.
Stored FP32 colors near a zero cone response can still have substantial
inverse error, especially for extreme signed colors. Numerical tests check the
finite-precision implementations, control preparation and sampling. The
analytic inverse uses no numerical root search. The Stack still approximates
the composed mapping by tetrahedral interpolation.

See the [Gizmo checklist](../../CHECKLIST.md) for installed tests and the
[Grade tree benchmark](../performance/grade-tree.md) for node counts,
image sizes and edit timings. The preparation tests compare the native numerical
path with lut-fit fixtures. Template parity compares the generated assets
with the emitter. Both checks cover finite samples.
