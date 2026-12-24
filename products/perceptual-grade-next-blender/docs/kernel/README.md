# A02_1000 native Grade

The [lut-fit reference](../../../../libraries/perceptual-grade-lut-fit/src/a02_reference.py)
defines the A02_1000 transform. Buck packages its [control specification](../../../../libraries/perceptual-grade-lut-fit/src/a02_spec.py)
with the extension. [Grade settings](../../src/kernel/settings.py) remain
authoritative for each edit. Convert a full slider record with `from_a02`
and export a snapshot with `Settings.a02_controls(output)`.

## Open processing order

1. Apply the Linear matrix and enter the signed modCAM16 chart `(J_A, a, b)`.
2. Apply Warp Hue and Density on the input hue sectors. Density restores
   H–K brightness after changing chroma.
3. Map H–K brightness with the exact Tone spline and apply Color Follows
   Contrast. The three EV offsets move the sources relative to their
   destinations at 203/1024, 50.75 and 1,000 nits. White stays at 203 nits.
   The spline has a direct quadratic inverse and a linear highlight extension.
4. Apply Black Level to signed `J_A`. The positive rational branch and
   negative cubic branch join at zero. Beyond the Midtones magnitude the
   mapping is the identity.
5. Select Toning offsets by post-lift `|J_A|`. Convert the five a/b targets to
   raw opponents. Smoothstep from zero to Shadows, interpolate linearly
   through Low Midtones, Midtones, White and Highlights, then continue the
   final line. Add the offset in raw opponent coordinates and restore the
   eccentricity correction. The inverse subtracts the same offset.
6. Apply Saturation Contrast, Saturation and Chroma Compression.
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
topology and owned resources. Manifest schema 20, marker v22, kernel schema 28
and parameter schema 26 identify the current graphs. Private Output inputs
carry node settings across both live and Bake wrapper groups.

## Verification

From the repository root, use the product's Buck targets.

```sh
buck2 build --remote-only //products/perceptual-grade-next-blender:{a02_proof,verify_policies,extension}
buck2 test --remote-only --keep-going \
  //products/perceptual-grade-next-blender/tests:{preparation,warp6,output,dctl_a02_parity} \
  //products/perceptual-grade-next-blender/tests:{stack_cpu,stack_gpu,stack_shader,lut} \
  //products/perceptual-grade-next-blender/tests:{node_templates,template_receipts,compositor_validity,persistent} \
  //products/perceptual-grade-next-blender/tests:template_parity_{shader,compositor}_{grade,stack}
```

The [Lean proofs](../../../../libraries/perceptual-grade-lut-fit/proofs/PerceptualGrade/Grade.lean)
model each stage as a partial relation over real triples. With nonsingular
matrices, certified monotone splines, consistent hue representatives and the
stated physical parameter bounds, reversing the order and direction recovers
each reachable open Grade or Stack input uniquely. Targets outside the image
have no inverse. [Output](../../../../libraries/perceptual-grade-lut-fit/proofs/PerceptualGrade/Output.lean)
preserves the positive peak and bounds each channel. Hard clipping loses
information, so Output is excluded from this inverse claim.

The proof concerns the equations. Numerical tests separately check the
finite-precision implementations, control preparation and sampling. The
[frozen fit replay](../../../../libraries/perceptual-grade-lut-fit/README.md)
includes one uniform Fuji open fit above the round-trip tolerance.

See the [Gizmo checklist](../../CHECKLIST.md) for installed tests and the
[Grade tree benchmark](../performance/grade-tree.md) for node counts,
image sizes and edit timings. The preparation tests compare the native numerical
path with lut-fit fixtures. Template parity compares the generated assets
with the emitter. Both checks cover finite samples.
