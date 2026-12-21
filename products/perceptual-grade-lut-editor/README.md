# Perceptual Grade LUT Editor

Open the editor from a static site and load a 33³ `.cube` file. The file stays in the browser. Set the input and output gamut and transfer, choose the fit mode, and run **Fit controls**. Adjust the fitted values using the stage diagrams or numeric sliders. **Export repaired cube** evaluates the current Grade in full precision on the uploaded lattice.

## Color and file conventions

- The editor reads red-fastest 3D lattices and retains finite signed values. A declared `LUT_3D_INPUT_RANGE` sets the encoded input lattice domain and is retained on export. An omitted range means 0 to 1.
- Rec.709/Cineon input and Rec.709/Gamma 2.4 output are the initial selections. Set them to match the file's actual encoding. Sony S-Gamut3 and Sony S-Gamut3.Cine are separate gamut options.
- Open mode fits the scene-referred result. Display mode applies the Grade's AP1 Output controls and the ACES 2.0 100-nit Rec.709 BT.1886 view. The selected output encoding applies to the result of that view. Mode changes preserve the controls for each mode separately.
- The Grade reference is `alt_model.BASELINE` and its parent `control_hue.BASELINE` in [the fitting library](../../libraries/perceptual-grade-lut-fit/README.md). The editor weights every uploaded vertex equally in both modes. The study's photo weights and Display target masks are outside this fit, and DCTL and Blender clipboard handoff are deferred.
- The preview shows RGB code values from the imported LUT and the current Grade. Use the blue input slider to move through the lattice. The Tone diagram shows the input landmarks and the Toning control profile.

## Fitting and rendering

The worker uses bounded L-BFGS with finite differences, eight starts, and up to 250 accepted steps per start. Each candidate is evaluated across the full lattice, so complex fits can take time. You can cancel a fit and keep the previous settings.

WebGPU accelerates the objective, Grade preview, and slice sampling when available. The worker checks WebGPU output against its Rust reference and can recover with WASM and CPU rendering. The preview and export report an error when the current Grade cannot be rendered.

## Build and checks

Build the deployable archive with the repository's remote Buck2 toolchain. Extract the archive and serve the contents over HTTPS or localhost for WebGPU support. The static assets use relative paths, so the extracted site can live under a URL prefix.

```sh
buck2 build --remote-only //products/perceptual-grade-lut-editor:site --show-output
```

The build stages the pinned Node, Vite, TypeScript, and wasm-bindgen tooling from the existing Buck download rules. It does not need npm or network access on the worker.

Product checks are available as explicit Buck targets and are outside the repository CI selection.

```sh
buck2 test --remote-only \
  //products/perceptual-grade-lut-editor:test \
  //products/perceptual-grade-lut-editor:browser \
  //products/perceptual-grade-lut-editor:browser_gpu
```

The GPU browser check runs Chromium with SwiftShader and compares the Open and Display previews with the WASM fallback.
