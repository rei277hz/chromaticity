# Perceptual Grade LUT fit

Fit Grade controls to the private 140lab repair of the Kodak 2383 print-look LUT. Each benchmark compares all 35,937 stored vertices of its red-fastest 33³ lattice with equal weight. The experiment assigns Rec.709 primaries at D65 to the Cineon input. [140lab](https://140lab.top)

## Run

Place `Rec709_Kodak_2383_D65_repaired.cube` in this directory. The fit action sends the ignored file to the configured Linux x86-64 remote executor and records its SHA-256. Synthetic tests use generated data.

```sh
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:tests
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-full --show-output
```

`:fit-full` fits the 66 full-model sliders with saturation compression enabled. The two smaller benchmarks are `:fit` for Linear and `:fit-linear-tone` for Linear and Tone with H–K and AP1 guards. The compression-on warm start applies the full benchmark's output policy to the previous 15-slider winner at zero subtractive density.

| Kodak 2383 fit | Mean squared ΔE | Mean ΔE | 95th percentile ΔE | Maximum ΔE |
|---|---:|---:|---:|---:|
| Recorded Linear fit | 282.849174 | 14.9451 | 30.0951 | 40.0283 |
| Linear + Tone with both guards | 242.832516 | 13.7056 | 27.0090 | 38.3205 |
| Linear + Tone winner with compression enabled | 236.599363 | 13.6271 | 26.4662 | 38.3205 |
| Full fit, 16 workers | 85.627517 | 8.1314 | 16.5319 | 34.6119 |
| Full fit, 127 workers | 86.409492 | 8.3146 | 15.6797 | 34.6119 |
| Retired Hue Tilt experiment, 32 starts | 80.081705 | 7.9699 | 14.8236 | 35.2315 |

All 32 Linear + Tone starts converged. The best used the lower limit of Input Shadows and the upper limits of Input White, Input Highlights and Black Compression. Its continuous Remap Fit was −0.078674.

Both full-fit winners reached the 1,500-iteration cap. Different CPU layouts change floating-point reductions, which can lead the line search along different paths even with the same starts. These are independent replay scores for the best observed settings in each run.

Each target writes three private files.

- `report.json` contains the reset and fitted loss, native slider settings and gradients, solver termination for every start, independent replay scores, ΔE statistics and transform provenance.
- `full.cube`, `linear-tone.cube`, or `linear.cube` contains the fitted Cineon/Rec.709 to display-encoded Rec.709 gamma 2.4 transform from independent replay.
- `residuals.npy` contains 35,937 float64 triples, candidate minus target in J′, a′, b′ in cube row order. The squared row norms average to the reported loss.

## Controls

The first 15 scalars control Linear and Tone in both guarded fits. Peak Anchor Nits is fixed at 1000, reference white at 203 nits and direction at Forward. Source White uses Custom. The four input landmarks must increase strictly. Remap Fit varies continuously through the published width equation `0.05 × 2^(−fit)`. Fractional values describe this benchmark extension. The current DCTL accepts integer Fit values.

| Fitted DCTL slider | Count | Range | Reset | DCTL step |
|---|---:|---|---|---|
| Global Exposure | 1 | −6 to +6 stops | 0 | 0.01 |
| Source White x, y | 2 | 0–0.9 | 0.3127, 0.3290 | 0.0001 |
| Cyan-Red and Yellow-Blue Balance | 2 | −2 to +2 stops | 0 | 0.01 |
| Cyan-Red and Yellow-Blue Spread | 2 | −100% to +150% | 0% | 0.1% |
| Cyan-Red and Yellow-Blue Heading | 2 | −180° to +180° | 0° | 0.1° |
| Input Shadows Nits | 1 | 0.01–50 | 3.148082606120999 | 0.01 |
| Input Midtones Nits | 1 | 0.1–250 | 36.54 | 0.1 |
| Input White Nits | 1 | 10–1000 | 203 | 0.1 |
| Input Highlights Nits | 1 | 100–10000 | 1000 | 0.1 |
| Black Compression Nits | 1 | 0–10 | 0 | 0.001 |
| Remap Fit | 1 | −2 to +2 | 0 | 1 |

The full fit adds the following 51 continuous DCTL sliders. Each of the five Warp families has an independent slider at each of 30°, 90°, 150°, 210°, 270° and 330°. Adaptance offers two axes for each of Shadows, Midtones, White and Highlights. [DCTL specification](../../products/perceptual-grade-dctl/src/ui-spec.json) · [Generated Warp controls](../../products/perceptual-grade-dctl/tools/generate_dctl.py)

| Stage and slider | Count | Range | Reset | DCTL step |
|---|---:|---|---|---|
| Warp Exposure | 6 | −0.5 to +0.5 stops | 0 | 0.01 |
| Warp Radial Spread | 6 | −100% to +200% | 0% | 0.1% |
| Warp Radial Hue Offset | 6 | −180° to +180° | 0° | 0.1° |
| Warp Perpendicular Spread | 6 | −95% to +95% | 0% | 0.1% |
| Warp Perpendicular Hue Offset | 6 | −90° to +90° | 0° | 0.1° |
| Warp Half-Influence Saturation | 1 | 0.05–1 | 0.25 | 0.01 |
| Adaptance a, b | 8 | −100 to +100 | 0 | 0.1 |
| Adaptance Half-Influence Saturation | 1 | 0.05–1 | 0.25 | 0.01 |
| Appearance Saturation Gain, Contrast | 2 | 0.1–4 | 1 | 0.01 |
| Appearance Saturation Pivot | 1 | 0.01–0.99 | 0.5 | 0.01 |
| Appearance Shadow Chroma, Highlight Chroma | 2 | −4 to +4 stops | 0 | 0.01 |
| Appearance Tone Crossover | 1 | 0.1–1.4 | 0.45 | 0.001 |
| Appearance Tone Crossover Width | 1 | 0.25–2 | 1 | 0.01 |
| XYZ Output Subtractive Density | 1 | 0–0.6 | 0.05 | 0.01 |
| XYZ Output Density Pivot | 1 | 0.05–2 | 0.7 | 0.01 |
| XYZ Output Saturation Knee, Ceiling | 2 | 0–2 | 0.7, 0.9 | 0.01 |

## Signal path and loss

For each input triple `(r,g,b)/32`, decode standard Kodak Cineon (95 black, 685 reference white, 300 ten-bit codes per decade) to scene-linear Rec.709, including signed sub-black and above-white samples. Convert through XYZ D65 with Bradford adaptation to ACEScg at the ACES white. The stored LUT row supplies the target display code.

Apply Grade's Linear matrix in XYZ D65, with unit scene white at 203 cd/m². In the full fit, Warp deforms the opened chart and applies saturation-weighted exposure by hue. Tone applies near-black compression and the four-landmark remap, scaling achromatic lightness and opponent chroma together. Adaptance interpolates a/b destinations at the four **output** tonal landmarks. Appearance shapes saturation contrast, gain and tonal chroma.

Close the chart, apply H–K repair at the final physical energy, then apply subtractive density. The saturation shoulder uses the resulting lightness and preserves hue, with `0 ≤ knee < ceiling ≤ 2`. Both Knee and Ceiling are fitted. The Linear + Tone benchmark used zero density and disabled saturation compression.

Both guarded fits then project into the native AP1 cube. Legal colors pass through. For an out-of-range color at interior lightness the guard reduces chroma along its hue ray until decoded ACEScg reaches a face of `[0,1024]³`. The black and white energy endpoints return neutral 0 and 1024. The current Resolve DCTL omits this cube projection. [Tone](../../products/perceptual-grade-book/docs/book/src/theory/tone.md) · [Export repair](../../products/perceptual-grade-book/docs/book/src/theory/hk-guard.md) · [Reference cube guard](../perceptual-grade-reference/src/cube_guard.py)

Each benchmark applies ACES 2.0 SDR 100-nit Rec.709 rendering and the BT.1886 display. The differentiable view uses the repository's OCIO-derived parameters and tables. Independent replay uses NumPy reference Grade math, the pinned OCIO 2.5 ACEScg display processor and Colour's Hellwig model. Re-reading the exported LUT verifies its lattice loss.

Decode display codes with gamma 2.4. Use adopted white D65 at Y=100, adapting luminance 20.3 cd/m², background Y=10, Dark surround and full adaptation. Normalized display white has J=100. Use the revised relative coordinates `J′ = 1.7 J/(1 + 0.007 J)` and `C′ = 2.4 log1p(0.098 C)/0.098`, with a′ and b′ given by the cosine and sine of hue times C′. Loss is the mean per-vertex squared Euclidean distance. Mean, p95 and maximum ΔE use unsquared distances. [Hellwig and Fairchild, Revising CAM16-UCS](https://doi.org/10.2352/CIC.2022.30.1.48)

## Optimization and derivatives

`color_tools.perceptual_grade_lut_fit.objective.shape(theta, scene_ap1)` returns display-linear Rec.709. `slider_gradients(theta, scene_ap1, target_ucs)` returns the loss and its native slider derivatives. The native parameter orders are `linear.NAMES` (9), `joint.NAMES` (15), and `full.NAMES` (66).

JAX compiles one float64 full-lattice loss and reverse-mode gradient per worker. The full search uses **128 deterministic starts** on CPU-pinned processes with a shared JAX compilation cache. Starts include reset, the recorded Linear + Tone winner, 62 Sobol perturbations of these two settings and 64 broader Sobol points. Wide starts include coherent rotations outside the analytically certified box. Every trial must pass the reference Warp sector and winding certificate before evaluating the lattice. The projected limited-memory BFGS solver backtracks failed proposals and records certificate rejections, iteration counts and termination reasons. Each worker replays its best eligible settings independently for every start. The lowest replay loss determines the exported cube.

The smaller benchmarks used 32 starts of bounded L-BFGS-B. All reported minima are observed on this particular lattice and target.

### CPU scheduling

The full fit dispatches one start at a time to the next available process. The scheduler sizes the process pool for approximately two logical CPUs per process, limited by the number of starts, process affinity, cgroup quota and available memory. It divides the available CPUs among those processes and groups SMT siblings on their NUMA node. On this 254-vCPU machine the 128-start fit used 127 processes. Each process reuses its compiled gradient. The report records aggregate process CPU time, elapsed search time and the fraction of assigned CPU capacity consumed, including startup and the period when the last starts finish.

The private target `:cpu-timing` measures the same eight starts for 20 optimizer iterations on 16 logical CPUs after JAX warmup. On this server the measured tradeoff was:

| Workers × logical CPUs | Gradient evaluations/s | Capacity used over the batch | Capacity used while workers were solving |
|---|---:|---:|---:|
| 1 × 16 | 10.3 | 26.3% | 26.3% |
| 4 × 4 | 24.0 | 53.9% | 62.0% |
| 8 × 2 | 19.1 | 75.2% | 96.9% |

The batch figure divides process CPU time by all 16 CPUs times elapsed wall time. The active-worker figure uses each worker's own solve duration. Individual starts take different amounts of time. The default uses the two-CPU layout for high utilization; the CLI's `--workers` option can select a different concurrency.

The 127-process fit used 73.3% of allocated CPU capacity over its 37.2-minute search, including startup and the tail of the last few starts. A five-second sample during the main search measured 92% CPU utilization from the fit processes. The 16-process build took 47.7 minutes and overlapped part of the high-utilization run.

The solver parameterizes the admissible source-white polygon, positive ordered Tone landmarks and the neutral-J black threshold. Its black-threshold derivative stays finite at reset. At exactly zero Black Compression Nits, a finite native-nit derivative is generally undefined and the report records `null`. On a smooth projected AP1 face, implicit differentiation follows the face equation. At a tie between limiting faces, use the selected face in low-RGB then high-RGB order. The metric uses a hue-zero limiting tangent at exact neutrals and the black plateau has zero sensitivity.

## Retired Hue Tilt experiment

The experiment added one ±15° slider at each of the six Warp hue anchors. After Tone and before Adaptance, each slider rotated shadows and reference white in opposite directions at fixed chart lightness and chroma. Quintic interpolation blended adjacent hues and faded the rotation to zero at black, the midtone landmark, and the 1000-nit peak. The rotation also attenuated near neutral.

The 72-slider fit used the same target lattice, loss, and output transforms as the full fit, including saturation compression. Its 32 starts included reset, the two previous 66-slider winners with zero Tilt, 14 local Sobol perturbations, and 15 broad Sobol points. The historical 66-slider fits used 128 starts and different start layouts. The Tilt winner reached the 1,500-iteration limit, and its 270° slider reached −15°.

| Replay metric | Best recorded 66-slider fit | 72-slider fit | 72-slider winner with Tilt reset |
|---|---:|---:|---:|
| Mean squared ΔE | 85.6275 | 80.0817 | 90.3380 |
| Upper-mid blue P95 ΔE | 23.40 | 18.02 | 22.72 |
| Upper-mid cyan P95 ΔE | 20.96 | 19.61 | 18.66 |
| Dark saturated P95 ΔE | 32.29 | 32.36 | 32.36 |
| Maximum ΔE | 34.61 | 35.23 | 35.22 |

The reset replay held the other 66 fitted values fixed. Hue Tilt lowered mean squared error by 6.5% relative to the best recorded 66-slider fit. Its clearest gain was in upper-mid blue, with a cyan tradeoff at the winning settings. The blue hue error still changed sign with lightness. For target hue 210°–240° and C′ 25–35, the mean signed hue error was −6.21° at J′ 60–80 and +12.08° at J′ 80–100. The darkest saturated tail barely changed and the maximum error rose. The study retired the six sliders after this run.
