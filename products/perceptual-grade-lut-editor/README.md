# Perceptual Grade LUT Editor

In **Setup**, load a `.cube` file, choose Open or Display mode, and set the input and output gamut and transfer. The editor accepts 17³, 33³, and 65³ 3D lattices, 1D LUTs, and combined 1D-plus-3D LUTs. The file stays in the browser. The working grid controls fitting and preview. It defaults to the uploaded 3D size, or 33³ for 1D-only input. Use **Fit controls** on the **Export** page, then open **Grade** to adjust the fitted values. Choose an independent output grid on **Export**. **Export repaired cube** evaluates the current Grade on that grid and writes a flattened 3D LUT.

The Before and After LUT slices and the selected stage diagram stay visible on every page. In **Grade**, select a stage and use **Previous** and **Next** to step through its sliders. Tap a diagram handle to reach its slider directly, or drag it to edit the Grade. On phones, the page navigator sits at the bottom of the screen.

## Color and file conventions

- The editor reads red-fastest 3D lattices and retains finite signed values. It composes a 1D shaper before a 3D lattice, or expands a 1D-only LUT to a neutral 3D target. Resampling uses linear interpolation for 1D tables and trilinear interpolation for 3D tables, with endpoint clamping. The outer input range is retained on export. An omitted outer range means 0 to 1.
- Changing working resolution resamples the composed input LUT, updates the preview, and clears the fit score while retaining Grade settings. Changing output resolution leaves fitting and preview unchanged. A 1D-only input defaults to 33³ for both working and output grids.
- Rec.709/Cineon input and Rec.709/Gamma 2.4 output are the initial selections. Set them to match the file's actual encoding. Sony S-Gamut3 and Sony S-Gamut3.Cine are separate gamut options.
- Open mode fits the scene-referred result. Display mode applies the Grade's AP1 Output controls and the ACES 2.0 100-nit Rec.709 BT.1886 view. The selected output encoding applies to the result of that view. Mode changes preserve the controls for each mode separately.
- The Grade reference is `alt_model.BASELINE` and its parent `control_hue.BASELINE` in [the fitting library](../../libraries/perceptual-grade-lut-fit/README.md). The editor weights every working-grid vertex equally in both modes. The study's photo weights and Display target masks are outside this fit, and DCTL and Blender clipboard handoff are deferred.
- The preview shows RGB code values from the imported LUT and the current Grade. Use the blue input slider to move through the lattice. The Tone diagram shows the input landmarks and the Toning control profile.

## Fitting and rendering

The worker uses bounded L-BFGS with finite differences, eight starts, and up to 250 accepted steps per start. Each candidate is evaluated across the full working lattice, so 65³ fits can take longer than smaller grids. You can cancel a fit and keep the previous settings.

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

The GPU browser check runs Chromium with SwiftShader and compares the Open and Display previews with the WASM fallback. The CPU browser check also covers 1D and combined LUT flattening, 17³/33³/65³ grids, independent working and output resolutions, fixed-height navigation, generic-type `.cube` uploads, and touch diagram gestures in phone-sized viewports.

## Commit this product

Use the external Sapling commit script from the workspace parent for the current reviewed changes. It groups the independent grading chart, shared website publishing, and LUT editor work, while leaving changes under `libraries/perceptual-grade-lut-fit/` out. Run it from an interactive terminal for GPG pinentry.

## Publish to the local website checkout

From the repository root, publish the completed ZIP into
`~/workspace/rei277hz.github.io/lut-editor/`:

```sh
buck2 run --remote-only //products/perceptual-grade-lut-editor:publish
```

The publisher verifies the archive and manifest before replacing the contents
of that site directory. To use another website checkout, append
`-- --destination /path/to/website/lut-editor`. The destination must be a
direct child of a Git worktree. This updates the local website source. Committing
and pushing that checkout are separate steps.

```sh
buck2 test --remote-only //products/perceptual-grade-lut-editor:publish_test
```
