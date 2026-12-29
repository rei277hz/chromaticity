# Perceptual Grade LUT Editor

The editor starts with an identity LUT, so you can preview, grade, and export before uploading a source. Fitting is available after loading a `.cube` file. **Setup** contains file, input codec, and output codec settings. The parser accepts 1D tables from 2 through 65,536 rows, 3D lattices from 2³ through 256³, and combined 1D-plus-3D LUTs. Source grids outside the editor presets are resampled to 33³. The working and output grids can be set to 17³, 33³, or 65³. The file stays in the browser. Use **Fit controls** on **Export**, then adjust the fitted values on **Grade**. **Export repaired cube** evaluates the current Grade on the selected output grid and writes a flattened 3D LUT.

The interactive modCAM16-UCS viewport remains visible on every page. It compares the uploaded LUT output and the Grade output at the same input color. Hollow markers show LUT output. Filled markers show Grade output. The viewport samples a fixed hue-even cylindrical input grid independent of LUT resolution, with additional gamut-boundary points. Drag to orbit, use the wheel or a two-finger pinch to zoom, and choose **Reset view** to restore the camera. The vector field can be hidden with its checkbox. The viewport occupies the upper half of the workbench, and the active editor page occupies the lower half. The Grade panel scrolls independently when its content needs more room.

On **Grade**, select a stage and edit its sliders. The Linear, Warp, Tone, Black Level, and Toning stages also have interactive diagrams. Tap a diagram handle to move focus to its slider, or drag the handle to edit the Grade. Appearance controls are available as sliders.

## Color and file conventions

- The editor reads red-fastest 3D lattices and retains finite signed values. It supports Adobe/Iridas vector `DOMAIN_MIN` and `DOMAIN_MAX`, plus Resolve scalar `LUT_1D_INPUT_RANGE` and `LUT_3D_INPUT_RANGE`. Independent channel domains are applied per axis and retained in the repaired export. It composes a 1D shaper before a 3D lattice, or expands a 1D-only LUT to a neutral 3D target. Resampling uses trilinear interpolation for its working lattice. The UCS viewport samples the original uploaded LUT with tetrahedral interpolation. An omitted outer range means 0 to 1.
- Resolve `LUT_IN_VIDEO_RANGE` and `LUT_OUT_VIDEO_RANGE` flags are retained in repaired exports and shown in Setup. Their numerical conversion is not applied by the editor.
- Changing working resolution resamples the composed input LUT, updates the viewport, and clears the fit score while retaining Grade settings. Changing output resolution leaves fitting and the viewport unchanged. A 1D-only input defaults to 33³ for both working and output grids.
- Rec.709/Cineon input and Rec.709/Gamma 2.4 output are the initial selections. Set them to match the file's actual encoding. Sony S-Gamut3 and Sony S-Gamut3.Cine are separate gamut options. ACES AP1 and ACEScct are available as ordinary codec choices.
- Grade uses **LUT Editor Open Forward** from [the fitting library](../../libraries/perceptual-grade-lut-fit/README.md). Its 62 controls operate on scene-linear XYZ D65 with white at 203 nits. The stage order is Linear, Warp hue and density, H–K Tone and Color Follows Contrast, Black Level, Toning, Saturation, Compression, then Warp Exposure. The editor leaves the result open, with no Output gamut compression or ACES display transform.
- Shadows, Midtones and Highlights input EV are offsets relative to their respective Tone destinations at 203/1024, 50.75 and 1,000 nits. Each starts at zero. A +1 EV offset maps twice the source luminance to the same destination. The diagram shows positions relative to white. Tone Tangent covers ±4 stops and Warp Exposure covers ±1 EV per hue. Midpoint hue moves by a percentage of half the gap between the two destination hues.
- Black Level uses the signed curve with a rational positive branch and fades out at the Midtones landmark. Toning uses five a/b pairs, a smooth fade from black and linear highlight continuation. The compression slope range depends on the decoded saturation knee.
- Editor fitting gives each working-grid vertex equal weight. The fitting study uses image weights, so the two optimizers can produce different settings. DCTL and Blender clipboard handoff are deferred.
- The viewport shows LUT and Grade positions in modCAM16-UCS. The selected output codec is applied to LUT results. Grade values remain scene-referred XYZ before output encoding.

## Fitting and rendering

Every fit starts once from the reset Grade, even when the controls have been edited. The worker uses bounded L-BFGS with finite differences and accepts up to 250 steps. Each candidate is evaluated across the full working lattice, so 65³ fits can take longer than smaller grids.

The percentage tracks the current phase, including grid preparation, reset scoring, each gradient, line search, and GPU verification. The step counter advances after the optimizer accepts a step. The worker yields between batches. Cancelling keeps the previous settings, including any edits made before the fit.

WebGPU accelerates fitting when available. The worker checks WebGPU output against its Rust reference and can recover with WASM and CPU scoring. The viewport preview and export report an error when the current Grade cannot be rendered.

## Build and checks

Build the deployable archive with the repository's remote Buck2 toolchain. Extract the archive and serve the contents over HTTPS or localhost for WebGPU support. The static assets use relative paths, so the extracted site can live under a URL prefix.

```sh
buck2 build --remote-only //products/perceptual-grade-lut-editor:site --show-output
```

Buck generates Rust controls and constants, TypeScript diagram landmarks and WebGPU viewing constants from the shared LUT Editor specification. The site contains the compiled Rust/WASM grade and the WebGPU shader. Python, JAX, fitting datasets and reference fixtures stay outside the site.

The build stages the pinned Node, Vite, TypeScript, and wasm-bindgen tooling from the existing Buck download rules. It does not need npm or network access on the worker.

Product checks are available as explicit Buck targets and are outside the repository CI selection.

```sh
buck2 test --remote-only \
  //products/perceptual-grade-lut-editor:test \
  //products/perceptual-grade-lut-editor:browser \
  //products/perceptual-grade-lut-editor:browser_gpu
```

The Rust and WebGPU checks replay the same synthetic Open Forward probes generated by the fitter’s float64 evaluator. They compare each output against the expected XYZ directly, including signed inputs, HDR, hue seams and tonal landmarks. The browser also compares WebGPU fitting scores with the Rust implementation.

Browser coverage includes phone and desktop layouts, separate lower-panel scrolling, touch gestures, all Grade controls, codec settings, viewport comparisons, fitting, vector and scalar input domains, header-first combined LUTs, non-preset source sizes, video-flag preservation, 1D flattening, and 17³/33³/65³ working and output grids.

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
