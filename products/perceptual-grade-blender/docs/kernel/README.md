# PG 0.1 native Grade

The [lut-fit reference](../../../../libraries/perceptual-grade-lut-fit/src/pg01_reference.py)
defines the PG 0.1 transform. Buck packages its [control specification](../../../../libraries/perceptual-grade-lut-fit/src/pg01_spec.py)
with the extension. [Grade settings](../../src/kernel/settings.py) remain
authoritative for each edit. Convert a full slider record with `from_pg01`
and export a snapshot with `Settings.pg01_controls(output)`.

## Open processing order

1. Apply the Linear matrix and enter the signed modCAM16 chart `(J_A, a, b)`.
2. Apply Warp Hue and Density on the input hue sectors. Density restores
   H–K brightness after changing chroma.
3. Map H–K brightness with a rational quadratic spline. Shadow and
   Midtone Contrast scale the first two shape-preserving tangents. White
   Contrast scales the geometric mean of adjacent secants at white.
4. Apply regional saturation at fixed H–K brightness in coordinates shaped
   by global contrast and gain. Recover the input using a quadratic in
   saturation odds. Lift black with the signed curve up to 55 J_A.
5. Select Toning offsets by post-lift `|J_A|`. Convert the five a/b targets to
   raw opponents. Smoothstep from zero to Shadows, interpolate linearly
   through Low Midtones, Midtones, White and Highlights, then continue the
   final line. Add the offset in raw opponent coordinates and restore the
   eccentricity correction. The inverse subtracts the same offset.
6. Apply Saturation Contrast and Saturation.
7. Apply Warp Exposure on the final hue and decode back to working RGB.

The chart opens cone response magnitudes above 200. For an opened magnitude
`r > 200`, the decoder recovers cone power as `27.13 × (0.01 r − 1)`.
This avoids subtracting a nearly saturated response from 400.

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
topology and owned resources. Manifest schema 21, marker v23, kernel schema 29
and parameter schema 27 identify the current graphs. Private Output inputs
carry node settings across both live and Bake wrapper groups.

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
bounds the retained chroma excess and proves clipping idempotent. Clipping loses
information, so Output is excluded from this inverse claim.

The proof concerns the equations. Numerical tests separately check the
finite-precision implementations, control preparation and sampling. The
analytic inverse uses no numerical root search. The Stack still approximates
the composed mapping by tetrahedral interpolation.

See the [Gizmo checklist](../../CHECKLIST.md) for installed tests and the
[Grade tree benchmark](../performance/grade-tree.md) for node counts,
image sizes and edit timings. The preparation tests compare the native numerical
path with lut-fit fixtures. Template parity compares the generated assets
with the emitter. Both checks cover finite samples.
