# Perceptual Grade LUT Editor

The editor starts with an identity LUT, so you can preview, grade, and export before uploading a source. Fitting is available after loading a `.cube` file. In **Setup**, choose Open or Display mode and set the input and output gamut and transfer. The parser accepts 1D tables from 2 through 65,536 rows, 3D lattices from 2³ through 256³, and combined 1D-plus-3D LUTs. Source grids outside the editor presets are resampled to 33³. The working and output grids can be set to 17³, 33³, or 65³. The file stays in the browser. Use **Fit controls** on the **Export** page, then open **Grade** to adjust the fitted values. Choose an independent output grid on **Export**. **Export repaired cube** evaluates the current Grade on that grid and writes a flattened 3D LUT.

An interactive modCAM16-UCS 3D viewport stays visible on every page beside the Before and After slices and selected stage diagram. Drag to orbit the turntable, use the wheel or a two-finger pinch to zoom, and choose **Reset view** to restore the initial angle. The viewport uses a fixed hue-even cylindrical sample grid independent of LUT resolution, with more nested hue samples at larger radii. Rings are clipped by the selected input gamut, and extra points mark gamut boundaries. Hollow markers show source positions and filled markers show destinations. The vector field can be hidden with its checkbox. In **Grade**, select a stage and use **Previous** and **Next** to step through its sliders. Tap a diagram handle to reach its slider directly, or drag it to edit the Grade. On phones, the page navigator sits at the bottom of the screen.

## Color and file conventions

- The editor reads red-fastest 3D lattices and retains finite signed values. It supports Adobe/Iridas vector `DOMAIN_MIN` and `DOMAIN_MAX`, plus Resolve scalar `LUT_1D_INPUT_RANGE` and `LUT_3D_INPUT_RANGE`. Independent channel domains are applied per axis and retained in the repaired export. It composes a 1D shaper before a 3D lattice, or expands a 1D-only LUT to a neutral 3D target. Resampling uses trilinear interpolation for its working lattice. The UCS viewport samples the original uploaded LUT with tetrahedral interpolation. An omitted outer range means 0 to 1.
- Resolve `LUT_IN_VIDEO_RANGE` and `LUT_OUT_VIDEO_RANGE` flags are retained in repaired exports and shown in Setup. Their numerical conversion is not applied by the editor.
- Changing working resolution resamples the composed input LUT, updates the preview, and clears the fit score while retaining Grade settings. Changing output resolution leaves fitting and preview unchanged. A 1D-only input defaults to 33³ for both working and output grids.
- Rec.709/Cineon input and Rec.709/Gamma 2.4 output are the initial selections. Set them to match the file's actual encoding. Sony S-Gamut3 and Sony S-Gamut3.Cine are separate gamut options.
- Open mode fits the scene-referred result. Display mode applies the Grade's AP1 Output controls and the ACES 2.0 100-nit Rec.709 BT.1886 view. The selected output encoding applies to the result of that view. Mode changes preserve the controls for each mode separately.
- The Grade model is F9-044 from [the fitting study](../../libraries/perceptual-grade-lut-fit/README.md). It uses the study's X Warp, Tone, Black Level, Toning, Saturation, Compression, and late Warp Exposure sequence, with Warp choice 44. Display mode adds the shared AP1 Output limiter and ACES 2.0 SDR view. Editor fitting weights every working-grid vertex equally in both modes. The study's photo weights and Display target masks are not used here, so editor fit results do not claim optimizer-result parity with the study. The editor's CPU and WebGPU paths implement the same scoring model and are checked against each other. DCTL and Blender clipboard handoff are deferred.
- The preview is a 16 bit RGB PNG in Rec.2020 with ST 2084 PQ encoding. It decodes each interpolated LUT sample with the selected output codec, converts XYZ-D65 to linear Rec.2020, and applies the HDR color picker PNG contract. The encoded After values remain available to the stage diagrams. Use the blue input slider to move through the lattice. The Tone diagram shows the input landmarks and the Toning control profile.

## Fitting and rendering

Every fit starts once from the reset Grade, even when the controls have been edited. The worker uses bounded L-BFGS with finite differences and accepts up to 250 steps. Each candidate is evaluated across the full working lattice, so 65³ fits can take longer than smaller grids.

The percentage tracks the current phase, including grid preparation, reset scoring, each gradient, line search, and GPU verification. The step counter advances after the optimizer accepts a step. The worker yields between batches. Cancelling keeps the previous settings, including any edits made before the fit.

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

The GPU browser check runs Chromium with SwiftShader and compares the Open and Display previews with the WASM fallback. The CPU browser check also covers vector and scalar input domains, header-first combined LUTs, non-preset source sizes, video-flag preservation, 1D flattening, 17³/33³/65³ working and output grids, fixed-height navigation, generic-type `.cube` uploads, touch diagram gestures, and double-tap zoom prevention in phone-sized viewports.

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
