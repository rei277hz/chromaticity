# Perceptual Grade LUT fit

Fit Grade controls to the private 140lab repair of the Kodak 2383 print-look LUT. The default fit weights the 35,937 vertices of its Cineon/Rec.709-D65 input lattice by their use in real photographs. The tracked `photo_weights.npz` supplies these weights to every fit variant. [140lab](https://140lab.top)

## Run

Place `Rec709_Kodak_2383_D65_repaired.cube` in this directory. The fit action sends the ignored file to the configured Linux x86-64 remote executor and records its SHA-256. Synthetic tests use generated data.

```sh
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:tests
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:output-comparison-64 --show-output
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-full-slope-chroma-rational-rec709-64 --show-output
```

The comparison runs five Output variants with **Limit to Gamut off, ACEScg AP1, Rec.2020 and Rec.709**. With limiting off, neither the target selector nor Gamut Softness affects the result. Each Output therefore needs just one off run. All 20 fits use the same photo weights and the same ACEScg to ACES 2.0 SDR Rec.709 display transform. The selected gamut controls only the Output boundary.

Build a single fit with `:fit-full-<family>-<mode>-64`. The families are `density-rational`, `density-exponential`, `slope-rational`, `slope-exponential` and `slope-chroma-rational`. Modes are `off`, `ap1`, `rec2020` and `rec709`. The aggregate target schedules one fit at a time on the shared executor and collects the 20 private fit directories, `comparison.json` and `results.md`. Use `[report]` or `[results]` for just the corresponding comparison file. A separate `:search-full-<family>-<mode>-64[fits]` action caches all starts for each fit.

The earlier AP1 density benchmarks use a different set of starts and remain available separately.

```sh
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:fit-full-appearance-rational-32[report]' --show-output
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:fit-full-appearance-exponential-32[report]' --show-output
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:fit-full-appearance-rational-64[report]' --show-output
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:fit-full-appearance-exponential-64[report]' --show-output
```

The earlier AP1 targets fit 64 controls with Subtractive Density coupled to Rational or Exponential saturation compression. Density ranges from −0.3 to +0.3. Saturation Compression Strength ranges from 0 to 4, Saturation Knee defaults to 0.4 with a fitted range of 0 to 2, and Gamut Softness defaults to 0 with a fitted range of 0 to 0.5. Both targets enable ACEScg AP1 mapping. Density follows only the saturation removed by the explicit shoulder, so it is inactive when compression strength is zero. The `-32` and `-64` targets use matching deterministic prefixes of 32 and 64 starts. Their reports and cubes can be compared directly. The smaller benchmarks are `:fit` for the nine Linear controls and `:fit-linear-tone` for the 14 Linear and Tone controls with native AP1 projection. The full fits start from the historical Linear + Tone winner with zero Subtractive Density and amount 2, whose Rational shoulder approaches saturation 0.9 at the default knee.

Each fit target writes three private files.

- `report.json` contains reset and fitted loss, native slider settings and gradients, fixed settings, solver termination for every start, independent replay scores, ΔE statistics and transform provenance.
- Each `full-*.cube`, `linear-tone.cube`, or `linear.cube` contains the fitted Cineon/Rec.709 to display-encoded Rec.709 gamma 2.4 transform from independent replay.
- `residuals.npy` contains 35,937 float64 triples, candidate minus target in J′, a′, b′ in cube row order. The weighted average of their squared norms gives the replay loss.

## Kodak 2383 Output comparison, 64 starts per configuration

**Slope Chroma Rational** gave the four lowest photo-weighted losses. The best continuous fit used Rec.709 limiting and scored **8.943372**. For entering settings in Resolve, the AP1 fit scored best after rounding at **9.043794**. The rounded comparison replays each configuration's continuous winner once. It does not search the discrete slider grid.

The curve choice mattered more than the limiter on this LUT. The four Slope Chroma Rational winners spanned 8.9434–9.0100. Switching from limiting off to Rec.709 lowered the best loss by 0.71% and improved 35 of 64 matched starts. The best Slope Chroma Rational result improved on the best saturation-based Slope Rational result by 9.9% and the best density result by 27.0%. All Grade controls were refitted in every run, so the scores describe complete grades.

**Uniform sampling gives a different tradeoff.** Slope Rational with Rec.709 had the lowest off-grid P95 at 27.3370 ΔE, compared with 32.7940 for the photo-weighted winner. These 32,768 samples cover the entire input cube uniformly, including colors that the 26-photo profile gives little or no weight. The photo-weighted objective uses 25,759 of 35,937 vertices. The neutral ramp P95 was 7.5569 ΔE for all 20 continuous winners.

| Rank | Output | Limit | Loss | Rounded loss | Median loss | Mean ΔE | P95 ΔE | Off-grid P95 ΔE | Start |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Slope Chroma Rational | Rec.709 | 8.943372 | 9.097984 | 14.8944 | 2.3343 | 5.8490 | 32.7940 | 15 |
| 2 | Slope Chroma Rational | AP1 | 9.002765 | 9.043794 | 11.4882 | 2.3225 | 5.9117 | 31.6418 | 11 |
| 3 | Slope Chroma Rational | Off | 9.007334 | 9.272026 | 14.8480 | 2.3473 | 5.8862 | 35.4898 | 21 |
| 4 | Slope Chroma Rational | Rec.2020 | 9.010050 | 9.151561 | 14.2849 | 2.3309 | 5.8925 | 31.6588 | 11 |
| 5 | Slope Rational | Rec.709 | 9.925120 | 10.264246 | 15.2895 | 2.5040 | 6.4808 | 27.3370 | 3 |
| 6 | Slope Rational | Rec.2020 | 10.073180 | 10.210472 | 13.5867 | 2.5066 | 6.6718 | 28.7037 | 38 |
| 7 | Slope Rational | Off | 10.090503 | 10.118534 | 15.0006 | 2.5017 | 6.0464 | 29.1319 | 16 |
| 8 | Slope Rational | AP1 | 10.098772 | 10.249097 | 14.6760 | 2.5046 | 6.0288 | 29.5775 | 16 |
| 9 | Slope Exponential | Rec.709 | 10.143764 | 10.156844 | 15.0112 | 2.5296 | 6.7195 | 29.3018 | 11 |
| 10 | Slope Exponential | Off | 10.173962 | 10.383908 | 15.4969 | 2.5242 | 6.6692 | 28.3712 | 7 |
| 11 | Slope Exponential | AP1 | 10.211842 | 10.311545 | 15.3111 | 2.5317 | 6.7201 | 27.3373 | 3 |
| 12 | Slope Exponential | Rec.2020 | 10.253428 | 10.423729 | 15.5088 | 2.5439 | 6.7953 | 27.9786 | 7 |
| 13 | Density Exponential | Rec.709 | 12.255504 | 12.455745 | 16.2363 | 2.7317 | 6.2809 | 37.4034 | 38 |
| 14 | Density Exponential | Rec.2020 | 12.372156 | 12.562744 | 16.4416 | 2.7101 | 6.1811 | 39.5131 | 38 |
| 15 | Density Rational | Rec.709 | 12.375182 | 19.310423 | 15.4281 | 2.7479 | 6.9943 | 34.2971 | 9 |
| 16 | Density Exponential | Off | 12.447300 | 12.599107 | 16.7632 | 2.7429 | 6.9746 | 40.6987 | 23 |
| 17 | Density Rational | Off | 12.467542 | 12.511384 | 16.3074 | 2.7419 | 7.1020 | 40.0904 | 23 |
| 18 | Density Rational | AP1 | 12.497774 | 12.611273 | 15.7172 | 2.7442 | 7.1796 | 40.8595 | 21 |
| 19 | Density Exponential | AP1 | 12.506066 | 12.583085 | 16.8143 | 2.7463 | 7.2006 | 40.5295 | 21 |
| 20 | Density Rational | Rec.2020 | 12.521092 | 13.438771 | 15.2981 | 2.7477 | 7.2325 | 40.0894 | 11 |

Loss is the independently replayed photo-weighted mean squared ΔE. Median loss covers all 64 starts of the same configuration. Mean and P95 are photo-weighted and refer to the continuous winner. Start numbers are zero-based. Both the Rec.709 and AP1 Slope Chroma Rational winners reached the 1,500-iteration cap. Treat these as observed minima. The Rec.709 cube readback scored 8.943371880944 and its maximum display-linear JAX versus OCIO channel difference was 0.0000152.

### Slope Chroma Rational settings

The table gives the continuous winner and the best recipe at Resolve slider precision. Both enable Limit to Gamut. Gamut Softness was below 10⁻¹⁷ for both continuous winners. Rounding the two winning recipes required multiplying Warp spreads and hue offsets by 0.999 before rounding to pass the invertibility certificate. The aggregate `results.md` lists every control for both recipes at both precisions.

| Output control | Continuous winner | Rounded winner |
|---|---:|---:|
| Output Gamut | Rec.709 | ACEScg AP1 |
| Slope | +0.39999994 | +0.40 |
| Saturation Knee | 0.05690049 | 0.07 |
| Chroma Compression Strength | 1.66504762 | 1.76 |
| Slope Softening Knee | 1.99998712 | 2.00 |
| Shadow Slope Transition | 81.78136 | 84 |
| Highlight Slope Transition | 923.94356 | 1012 |
| Gamut Softness | 1.047 × 10⁻¹⁸ | 0.00 |

Use the following upstream controls with the **rounded AP1 recipe**. Use Forward direction, Custom Source White, 203 nits Input White, 1,000 nits Peak Anchor, full H–K Influence and unity Saturation Gain.

| Stage | Controls in order | Resolve values |
|---|---|---|
| Linear | Exposure, Source White x and y | 0.51, 0.2486, 0.1383 |
| Linear | Cyan–Red and Yellow–Blue Balance | −0.14, −0.14 |
| Linear | Cyan–Red and Yellow–Blue Spread | −26.0, −19.1 |
| Linear | Cyan–Red and Yellow–Blue Heading | 29.4°, 20.7° |
| Warp | Half-Influence Saturation | 0.22 |
| Tone | Input Shadows, Midtones and Highlights in nits | 0.01, 51.8, 679.2 |
| Tone | Black Compression in nits, Remap Fit | 10, 2 |
| Adaptance | Shadows a and b, Midtones a and b | 7.8, −14.7, 28.9, −31.0 |
| Adaptance | White a and b, Highlights a and b | 56.8, −54.2, 94.9, −93.7 |
| Adaptance | Half-Influence Saturation | 1.00 |
| Appearance | Saturation Contrast and Pivot | 1.96, 0.86 |
| Appearance | Shadow and Highlight Chroma | −3.87, 0.09 |
| Appearance | Tone Crossover and Width | 0.345, 0.91 |

| Warp anchor | Exposure | Radial spread | Radial hue offset | Perpendicular spread | Perpendicular hue offset |
|---:|---:|---:|---:|---:|---:|
| 30° | 0.11 | 149.8 | −15.8° | 10.8 | −37.1° |
| 90° | 0.32 | 123.8 | −45.6° | 145.8 | −34.7° |
| 150° | 0.28 | 22.9 | −25.4° | 146.5 | −0.4° |
| 210° | 0.38 | 52.1 | 40.8° | 43.1 | 11.7° |
| 270° | 0.49 | 98.3 | −7.0° | 6.2 | 38.8° |
| 330° | 0.26 | −13.8 | −16.9° | 19.7 | −56.0° |

## Contribution of stages and control families

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:contribution-study --show-output
```

The private target produces `results.md` and `report.json`. It fits all 64 subsets of the six stages and measures each family's contribution with the other families adjustable. Every row runs the full Grade and display pipeline with unity Saturation Gain, full Tone H–K Influence, and a 203-nit Tone Input White. Locked controls take their native reference values, including D65 source white, zero density, a 0.4 saturation knee, Rational saturation compression amount 2, and Gamut Softness 0.2. A frozen recipe is replayed with the remaining sliders at the full winner. The refitted recipe measures how much of that loss the other sliders can recover.

Stage Shapley credit is the average loss reduction from making a stage adjustable across all stage orderings. Unique cost is the loss increase from locking it in the full model. The paired comparisons cover Linear Spread and Warp Radial Spread, Warp Exposure and Subtractive Density, Global Exposure and the Tone input landmarks, and Source White and Adaptance. The Tone scale comparison fixes the geometric mean of the three free landmarks at its reference while retaining two degrees of freedom for curve shape. The tied Warp comparison shares a single exposure across the six anchors. The Source White comparison also runs with Adaptance Half-Influence Saturation fixed at 0.25 or 1.

The search runs four matched starts per adjustable configuration. It interleaves reset, warm, local Sobol and broad Sobol starts across configurations in a single resource-bounded process pool. Duplicate masks share results. The all-locked configuration is scored directly. The fit sums over the 25,759 vertices with positive photo weight. The best independently replayed photo-weighted mean squared ΔE determines the winner. Rank ranges and paired marginal costs show sensitivity to omitting one start. Signed differences remain visible when a restricted fit beats an enclosing fit.

Off-grid diagnostics compare analytic Grade replay to tetrahedral interpolation of the Kodak cube in encoded RGB at 32,768 cell-interior points and on a separate 128-point input gray ramp. The report includes mean and P95 ΔE and signed candidate-minus-target J′ and C′ errors. Regional tables use target lightness boundaries of 25, 50 and 75, target chroma boundaries of 5 and 25, and six 60° hue sectors for C′ ≥ 5. Each region carries its sample count.

The report compares the full 64-control winner with the prior 67-control study and its 66-control Gain-locked fit when the LUT, photo profile, metric, OCIO, and off-grid sampling provenance match. The historical study let Tone H–K Influence and Input White vary in both fits. The comparison retains each search's observed winner and reports changes in regional off-grid P95.

## Historical all-photo fit, 32 starts

The 67-control fit reduced photo-weighted mean squared ΔE by **7.22%** against the previous 66-control fit on the same 26 photos. The photos gave positive weight to 25,759 of the 35,937 vertices. Both fits used Forward, Custom source white, 203-nit reference white, a 1000-nit peak anchor and saturation compression enabled.

| Independent replay | Weighted mean squared ΔE | Weighted mean ΔE | Weighted p95 ΔE | Maximum supported ΔE |
|---|---:|---:|---:|---:|
| Reset | 55.513396 | 6.8845 | 10.4948 | 40.7896 |
| Previous 66-control winner | 11.828813 | 2.7059 | 7.1341 | 38.1842 |
| **67-control winner** | **10.974971** | **2.5837** | **7.0566** | **38.0393** |

The search ran reset, the Linear + Tone warm start and 30 local Sobol perturbations in 784.5 seconds on 32 workers. Start 13 had the lowest replay loss and reached the 1,500-iteration cap after 1,967 evaluations. In total, 21 starts reached the cap, eight stopped when the solver could find no certified descent step and three recorded three successive relative loss reductions of at most 10⁻¹². The previous search took 382.7 seconds on 32 workers and all 32 starts reached the cap.

Independent replay scored 10.974971415366. Reading the exported cube back scored 10.974971415356. The differentiable model scored 10.974931999642, with a maximum display-linear RGB difference of 0.00001492 against OCIO replay. Cube index 26,103 (zero-based, red fastest) had the largest ΔE among positively weighted vertices. The target LUT SHA-256 was `711a29555999319c77502d6898907491bc7ed33dd5c1ae5eba3cf5226ccea7a3` and the photo profile SHA-256 was `1e47fe46178209e80f52dada3ad3421cf5f1dacf6df62d00eb197b5ba9410658`.

### Limiting sliders

| Slider | Winning value | Boundary | Allowed range |
|---|---:|---|---|
| Tone · Black Compression | 10 nits | Exact maximum | 0–10 nits |
| Warp · Exposure at 270° | −0.5 stops | Exact minimum | −0.5 to +0.5 stops |
| Appearance · Shadow Chroma | −4 stops | Exact minimum | −4 to +4 stops |
| Output · Subtractive Density | 1.0 | Exact maximum | 0–1 |
| Tone · Input Highlights | 10.0000249593 nits | Rounds to minimum at the 0.1-nit UI step | 10–10,000 nits |

All twelve Warp spread values are interior to their revised ranges.

### Winning settings

Values below are rounded for display. The historical report stores all 67 values at full precision in `best.settings`. That fitter varied Tone H–K Influence and continuous Remap Fit. The exported cube captures both fitted values.

| Linear | Value | Tone | Value |
|---|---:|---|---:|
| Global Exposure | −4.661935 stops | Input Shadows | 0.099254 nits |
| Source White x | 0.361476 | Input Midtones | 1.194953 nits |
| Source White y | 0.363956 | Input White | 2.808052 nits |
| Cyan-Red Balance | −0.117223 stops | Input Highlights | 10.000025 nits |
| Yellow-Blue Balance | −0.170986 stops | Black Compression | 10 nits |
| Cyan-Red Spread | −24.543574% | Remap Fit | 0.024229 |
| Yellow-Blue Spread | −41.518769% | Tone H–K Influence | 98.015967% |
| Cyan-Red Heading | −1.378061° |  |  |
| Yellow-Blue Heading | 10.250147° |  |  |

| Warp anchor | Exposure (stops) | Radial Spread (%) | Radial Hue Offset (°) | Perpendicular Spread (%) | Perpendicular Hue Offset (°) |
|---:|---:|---:|---:|---:|---:|
| 30° | 0.016151 | −20.551557 | 8.920140 | 31.594487 | −1.543133 |
| 90° | 0.101763 | 3.041001 | −15.961064 | −9.613120 | −28.523969 |
| 150° | −0.033569 | −48.170256 | −15.269415 | 9.020194 | 9.893091 |
| 210° | −0.488184 | 17.925988 | 8.966071 | 14.470188 | −29.548862 |
| 270° | −0.500000 | −4.044336 | −28.834827 | −7.901056 | 16.133422 |
| 330° | −0.352731 | −18.624280 | −27.046214 | 31.619844 | −13.946797 |

Warp Half-Influence Saturation was **0.056894**. Adaptance Half-Influence Saturation was **0.651041**.

| Adaptance landmark | a | b |
|---|---:|---:|
| Shadows | −0.758557 | −0.402447 |
| Midtones | 1.961989 | 3.314058 |
| White | 3.686559 | 8.977628 |
| Highlights | 2.015400 | 21.660587 |

| Appearance | Value | Output | Value |
|---|---:|---|---:|
| Saturation Gain | 1.048698 | Subtractive Density | 1 |
| Saturation Contrast | 0.561553 | Density Pivot | 0.461863 |
| Saturation Pivot | 0.298304 | Saturation Knee | 0.405927 |
| Shadow Chroma | −4 stops | Legacy Saturation Ceiling | 0.814430 |
| Highlight Chroma | 0.278844 stops |  |  |
| Tone Crossover | 0.350176 |  |  |
| Tone Crossover Width | 1.242297 |  |  |

## Historical uniform-weight fits

| Kodak 2383 fit, uniform weights | Mean squared ΔE | Mean ΔE | 95th percentile ΔE | Maximum ΔE |
|---|---:|---:|---:|---:|
| Recorded Linear fit | 282.849174 | 14.9451 | 30.0951 | 40.0283 |
| Linear + Tone with both guards | 242.832516 | 13.7056 | 27.0090 | 38.3205 |
| Linear + Tone winner with compression enabled | 236.599363 | 13.6271 | 26.4662 | 38.3205 |
| Full fit, 16 workers | 85.627517 | 8.1314 | 16.5319 | 34.6119 |
| Full fit, 127 workers | 86.409492 | 8.3146 | 15.6797 | 34.6119 |
| Retired Hue Tilt experiment, 32 starts | 80.081705 | 7.9699 | 14.8236 | 35.2315 |

All 32 Linear + Tone starts converged. The best used the lower limit of Input Shadows and the upper limits of Input White, Input Highlights and Black Compression. Its continuous Remap Fit was −0.078674.

Both full-fit winners reached the 1,500-iteration cap. Different CPU layouts change floating-point reductions, which can lead the line search along different paths even with the same starts. These are independent replay scores for the best observed settings in each run.

## Photo weights

Place scene-linear Rec.2020-D65 OpenEXRs with HALF R, G and B channels in the ignored `photos/` directory. The generator uses the RGB samples as stored and ignores alpha. It accepts signed and HDR RGB. Missing color-space tags use the declared input space. Conflicting tags or nonfinite RGB stop generation and identify the input file.

From the repository root, regenerate the tracked profile from every EXR in `photos/` with

```sh
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:weights-all-photos[profile]' \
  --out libraries/perceptual-grade-lut-fit/photo_weights.npz
```

This target sends the source photographs to the configured remote executor. A checkout with the tracked profile can run a fit without the source photographs.

Each photograph contributes equal total weight regardless of resolution. Every pixel contributes at −2, −1, 0, +1 and +2 stops with respective weights of 10%, 20%, 40%, 20% and 10%. The generator converts linear Rec.2020 to linear Rec.709, applies exposure, and clamps each channel to the linear values at Cineon codes 0 and 1 before encoding. Within a lattice cell, tetrahedral interpolation distributes the sample's mass among four vertices. Unvisited vertices retain zero weight.

The compressed NPZ stores 35,937 float32 weights in `.cube` row order (`r + 33*g + 1089*b`), plus the lattice size, order, format version, recipe version and photo count. The fitter normalizes the vector in float64. The fit and timing CLIs accept `--profile uniform` to reproduce the historical objective or `--profile PATH` to use another profile.

## Controls

The first 14 scalars control Linear and Tone in both AP1-projected fits. Peak Anchor Nits is fixed at 1000, reference white at 203 nits and direction at Forward. Source White uses Custom. Tone Input White is fixed at 203 nits and Tone H–K Influence at 1. The four input landmarks must increase strictly. Remap Fit varies continuously through the published width equation `0.05 × 2^(−fit)`. The DCTL accepts integer Fit values.

New fits use the product limits of 202.4 nits for maximum Midtones and 203.6 nits for minimum Highlights. This preserves at least 0.001 in normalized neutral lightness on each side of the fixed 203-nit White input.

| Fitted control | Count | Range | Reset | DCTL step |
|---|---:|---|---|---|
| Global Exposure | 1 | −6 to +6 stops | 0 | 0.01 |
| Source White x, y | 2 | 0–0.9 | 0.3127, 0.3290 | 0.0001 |
| Cyan-Red and Yellow-Blue Balance | 2 | −2 to +2 stops | 0 | 0.01 |
| Cyan-Red and Yellow-Blue Spread | 2 | −100% to +150% | 0% | 0.1% |
| Cyan-Red and Yellow-Blue Heading | 2 | −180° to +180° | 0° | 0.1° |
| Input Shadows Nits | 1 | 0.01–50 | 3.148082606120999 | 0.01 |
| Input Midtones Nits | 1 | 0.1 to below 203, above Input Shadows | 36.54 | 0.1 |
| Input Highlights Nits | 1 | Above 203 to 10000 | 1000 | 0.1 |
| Black Compression Nits | 1 | 0–10 | 0 | 0.001 |
| Remap Fit | 1 | −2 to +2 | 0 | 1 |

The density fit with the limiter enabled adds the following 50 continuous controls. Each of the five Warp families has an independent slider at each of 30°, 90°, 150°, 210°, 270° and 330°. Adaptance offers two axes for each of Shadows, Midtones, White and Highlights. The full fitter omits Saturation Gain and passes unity when replaying the shared reference. [DCTL specification](../../products/perceptual-grade-dctl/src/ui-spec.json) · [Generated Warp controls](../../products/perceptual-grade-dctl/tools/generate_dctl.py)

| Stage and slider | Count | Range | Reset | DCTL step |
|---|---:|---|---|---|
| Warp Exposure | 6 | −0.5 to +0.5 stops | 0 | 0.01 |
| Warp Radial Spread | 6 | −100% to +150% | 0% | 0.1% |
| Warp Radial Hue Offset | 6 | −180° to +180° | 0° | 0.1° |
| Warp Perpendicular Spread | 6 | −95% to +150% | 0% | 0.1% |
| Warp Perpendicular Hue Offset | 6 | −90° to +90° | 0° | 0.1° |
| Warp Half-Influence Saturation | 1 | 0.05–1 | 0.25 | 0.01 |
| Adaptance a, b | 8 | −100 to +100 | 0 | 0.1 |
| Adaptance Half-Influence Saturation | 1 | 0.05–1 | 0.25 | 0.01 |
| Appearance Saturation Contrast | 1 | 0.1–4 | 1 | 0.01 |
| Appearance Saturation Pivot | 1 | 0.01–0.99 | 0.5 | 0.01 |
| Appearance Shadow Chroma, Highlight Chroma | 2 | −4 to +4 stops | 0 | 0.01 |
| Appearance Tone Crossover | 1 | 0.1–1.4 | 0.45 | 0.001 |
| Appearance Tone Crossover Width | 1 | 0.25–2 | 1 | 0.01 |
| XYZ Output Subtractive Density | 1 | −0.3 to +0.3 | 0 | 0.01 |
| XYZ Output Saturation Knee | 1 | 0–2 | 0.4 | 0.01 |
| XYZ Output Saturation Compression Strength | 1 | 0–4 | 2 | 0.01 |
| XYZ Output Gamut Softness | 1 | 0–0.5 | 0 | 0.01 |

The slope variants replace Density with Slope (−0.4 to +0.4, reset 0), Slope Softening Knee (0–2, reset 1), Shadow Slope Transition (1–1093, reset 10) and Highlight Slope Transition (2–1094, reset 985). Both transitions use whole J_A units in Resolve. The fitter keeps the highlight transition at least one unit above the shadow transition. Slope and its softening knee have steps of 0.01. The chroma variant uses Chroma Compression Strength with the same range and step as Saturation Compression Strength. Benchmark strength starts at 2 even though the DCTL defaults to 0.

Every configuration fits the same first 60 controls. Density has 63 free controls with the limiter off and 64 with it enabled. Slope has 66 and 67 respectively.

## Signal path and loss

For each input triple `(r,g,b)/32`, decode standard Kodak Cineon (95 black, 685 reference white, 300 ten-bit codes per decade) to scene-linear Rec.709, including signed sub-black and above-white samples. Convert through XYZ D65 with Bradford adaptation to ACEScg at the ACES white. The stored LUT row supplies the target display code.

Apply Grade's Linear matrix in XYZ D65, with unit scene white at 203 cd/m². In the full fit, Warp deforms the opened chart and applies saturation-weighted exposure by hue. Tone applies near-black compression and the four-landmark remap, scaling achromatic lightness and opponent chroma together. Adaptance interpolates a/b destinations at the four **output** tonal landmarks. Appearance shapes saturation contrast and tonal chroma. Output applies the selected compression and optional gamut mapping. Let `s_in` be source saturation and `s_shoulder` the saturation after the explicit shoulder. The removed fraction `w = clamp(1 − s_shoulder / s_in, 0, 1)` drives density, which scales signed `J_A` and both opponent coordinates by `10^(−D × w)`. Positive density lowers lightness as saturation is removed, while negative density raises it. Gamut clipping and gamut softness do not contribute to `w`.

Tone uses the full H–K chroma coefficient of 66 when measuring Tone height and solving for the common gain. A zero-height ray receives unity gain. Physical chart closure folds cone responses back inside their response pole.

All three slope paths begin compression at C = knee × |J_A|. Slope Rational and Slope Exponential compress C / |J_A|, transporting the signed lightness along the DCTL's softened logarithmic path. Slope Chroma Rational compresses the excess C beyond the intersection of the path with the knee, using a fixed width of 100 chroma units. The fitter solves the quadratic path equation analytically and differentiates its constraint. Its independent NumPy replay solves the same equation in interval coordinates.

Every full route closes the chart without output repair. With gamut limiting enabled, Gamut Softness reserves the selected fraction of the selected cube’s lightness and chroma capacity for smooth roll-off. At zero it clips to the boundary. The Rational and Exponential curves approach the boundary as softness increases. For saturation `s`, knee `k`, amount `a`, and excess `e = max(s − k, 0)`, the Rational curve returns `k + e / (1 + a × e)`. The Exponential curve returns `k + (1 − exp(−a × e)) / a`, using its identity limit at `a = 0`. Both curves approach `k + 1/a`; amount 2 and knee 0.4 therefore match the Rational shoulder's 0.9 asymptote. The Linear + Tone benchmark uses zero density and disabled saturation compression.

The full fitter uses the DCTL's shared 1024 × 256 quantized log-saturation atlas for the selected RGB cube and applies the same face correction. The cube spans [0, 1024] on each linear channel. Limiting off preserves signed values through Output. The downstream OCIO display processor still has its own range operations.

The Linear + Tone benchmark uses geometric projection into the native AP1 cube. [Tone](../../products/perceptual-grade-book/docs/book/src/theory/tone.md) · [Reference cube projection](../perceptual-grade-reference/src/cube_guard.py)

Each benchmark applies ACES 2.0 SDR 100-nit Rec.709 rendering and the BT.1886 display. The differentiable view uses the repository's OCIO-derived parameters and tables. Independent replay uses NumPy reference Grade math, the pinned OCIO 2.5 ACEScg display processor and Colour's Hellwig model. Re-reading the exported LUT verifies its lattice loss.

Decode display codes with gamma 2.4. Use adopted white D65 at Y=100, adapting luminance 20.3 cd/m², background Y=10, Dark surround and full adaptation. Normalized display white has J=100. Use the revised relative coordinates `J′ = 1.7 J/(1 + 0.007 J)` and `C′ = 2.4 log1p(0.098 C)/0.098`, with a′ and b′ given by the cosine and sine of hue times C′. For Euclidean distance ΔE at each vertex, the loss is `Σ(w × ΔE²) / Σw`. The photo-weighted mean uses unsquared ΔE. Its p95 is the first sorted ΔE whose cumulative weight reaches 95%. The maximum and worst row index cover vertices of positive weight. The optimizer, independent replay ranking and exported-cube verification use the same profile. [Hellwig and Fairchild, Revising CAM16-UCS](https://doi.org/10.2352/CIC.2022.30.1.48)

## Optimization and derivatives

`color_tools.perceptual_grade_lut_fit.objective.shape(theta, scene_ap1)` returns display-linear Rec.709. `slider_gradients(theta, scene_ap1, target_ucs, weights=weights)` returns the loss and its native slider derivatives for the supplied rows and weights. The native parameter orders are `linear.NAMES` (9), `joint.NAMES` (14), and `full.NAMES` (64).

The new Output comparison uses `objective.shape_for(variant)` and `output_fit.MODELS[variant].NAMES`. Each configuration runs **64 matched starts** with seed 2383, comprising reset, the historical Linear + Tone warm start, 30 nearby Sobol perturbations and 32 broad Sobol points. The shared controls use the same coordinates across all configurations. Three extra Sobol dimensions cover the slope softening and lightness transitions. Warp geometry is admitted by the same invertibility certificate. Only positive-weight vertices enter the solver. Each winner is replayed on all 35,937 vertices and scored separately on 32,768 off-grid points and a 128-sample neutral ramp against the tetrahedral interpolant of the encoded LUT.

The report also rounds each winner to DCTL steps, including integer Remap Fit, and scores that recipe without further optimization. If rounding violates Tone order or the Warp certificate, it raises the midtone landmark one step above shadows or contracts the rounded Warp geometry toward neutral and records the adjustment. The rounded scores use the independent reference pipeline.

JAX compiles a float64 loss and reverse-mode gradient per worker. In the earlier AP1 benchmarks, each `-32` comparison uses the first **32 deterministic starts**, and each `-64` comparison uses the first **64 deterministic starts** from the shared sequence. Both saturation-curve comparisons receive identical starts for a given count. Every trial must pass the reference Warp sector and winding certificate before evaluating the lattice. The projected limited-memory BFGS solver backtracks failed proposals and records certificate rejections, iteration counts and termination reasons. Each worker replays its best eligible settings independently for every start. The lowest replay loss determines the exported cube.

The smaller benchmarks used 32 starts of bounded L-BFGS-B. All reported minima are observed on this particular lattice and target.

### CPU scheduling

The full fit dispatches one start at a time to the next available process. The scheduler sizes the process pool for approximately two logical CPUs per process, limited by the number of starts, process affinity, cgroup quota and available memory. It divides the available CPUs among those processes and groups SMT siblings on their NUMA node. Each process reuses its compiled gradient. The report records aggregate process CPU time, elapsed search time and the fraction of assigned CPU capacity consumed, including startup and the period when the last starts finish.

The private target `:cpu-timing` measures the same eight starts for 20 optimizer iterations on 16 logical CPUs after JAX warmup. On this server the measured tradeoff was:

| Workers × logical CPUs | Gradient evaluations/s | Capacity used over the batch | Capacity used while workers were solving |
|---|---:|---:|---:|
| 1 × 16 | 10.3 | 26.3% | 26.3% |
| 4 × 4 | 24.0 | 53.9% | 62.0% |
| 8 × 2 | 19.1 | 75.2% | 96.9% |

The batch figure divides process CPU time by all 16 CPUs times elapsed wall time. The active-worker figure uses each worker's own solve duration. Individual starts take different amounts of time. The default uses the two-CPU layout for high utilization; the CLI's `--workers` option can select a different concurrency.

Historical 128-start full fits used up to 127 processes on this 254-vCPU machine. Their recorded timing is retained as historical context for the earlier single full model.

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
