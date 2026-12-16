# Perceptual Grade LUT fit

Fit Grade controls to the private 140lab repair of the Kodak 2383 print-look LUT. The default fit weights the 35,937 vertices of its Cineon/Rec.709-D65 input lattice by their use in real photographs. The tracked `photo_weights.npz` supplies these weights to every fit variant. [140lab](https://140lab.top)

## Run

Place `Rec709_Kodak_2383_D65_repaired.cube` in this directory. The fit action sends the ignored file to the configured Linux x86-64 remote executor and records its SHA-256. Synthetic tests use generated data.

```sh
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:tests
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:output-comparison-64 --show-output
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-full-slope-chroma-rational-off-64 --show-output
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-full-focus-chroma-rational-off-64 --show-output
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-full-direct-focus-chroma-rational-off-64 --show-output
```

The comparison fits **Slope Chroma Rational**, **Focus Chroma Rational** and **Direct Focus Chroma Rational**, all with **Output Gamut set to ACEScg AP1** and **Limit to Gamut off**. Tone and Adaptation use a 1000-nit peak. Only Focus reads the AP1 unit-cube cusp. The Output computation has no peak parameter. All three use the same photo weights and ACES 2.0 SDR Rec.709 display transform.

The aggregate target schedules one fit at a time. It collects all three private fit directories, `comparison.json` and `results.md`. Use the subtargets `[report]` or `[results]` for just the comparison file. Each `:search-full-<family>-off-64[fits]` target caches its starts separately from reporting. Smaller benchmarks are `:fit` for nine Linear controls and `:fit-linear-tone` for 14 Linear and Tone controls with native AP1 projection.

Each fit target writes three private files.

- `report.json` contains reset and fitted loss, native slider settings and gradients, fixed settings, solver termination for every start, independent replay scores, ΔE statistics and transform provenance.
- Each `full-*.cube`, `linear-tone.cube`, or `linear.cube` contains the fitted Cineon/Rec.709 to display-encoded Rec.709 gamma 2.4 transform from independent replay.
- `residuals.npy` contains 35,937 float64 triples, candidate minus target in J′, a′, b′ in cube row order. The weighted average of their squared norms gives the replay loss.

## Kodak 2383 Output comparison, 64 starts per variant

**Focus achieved the lowest continuous loss. Direct Focus had the lowest median and the best rounded recipe in this run.** Direct Focus finished 0.16% above Focus on the continuous minimum and won 33 of their 64 matched starts. Both beat Slope on most starts. All upstream sliders were refitted separately for each Output.

| Output | Best loss | Median loss | Rounded loss | Mean ΔE | P95 ΔE | Max ΔE | Uniform off-grid P95 | Gray P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Slope | 9.075764 | 13.7612 | 9.242622 | 2.3355 | 5.8799 | 44.6904 | 35.7954 | 7.5569 |
| Focus | 8.772800 | 11.9149 | 8.987235 | 2.3233 | 5.8968 | 41.6608 | 33.1294 | 7.5569 |
| Direct Focus | 8.786680 | 11.5827 | 8.857317 | 2.3191 | 5.8905 | 42.2610 | 34.3518 | 7.5569 |

Lower loss is better. Independent replay uses photo-weighted mean squared ΔE on 35,937 LUT vertices. The 26 photographs give 25,759 vertices positive weight. Mean, P95 and maximum use that support. The final two columns report P95 ΔE on 32,768 uniformly sampled cell interiors and a 128-sample neutral ramp. The off-grid errors are much larger than the photo-weighted errors for all three.

| First | Second | First wins | Second wins | Ties | Median paired difference |
| --- | --- | ---: | ---: | ---: | ---: |
| Slope | Focus | 19 | 45 | 0 | 0.85647 |
| Slope | Direct Focus | 16 | 48 | 0 | 1.32274 |
| Focus | Direct Focus | 31 | 33 | 0 | 0.01147 |

The paired difference is the first loss minus the second for each shared start. All three winners came from start 3 and reached the 1,500-iteration limit. Each exported cube reproduced its independent replay loss within 0.000001. These results describe this search budget and this LUT. The earlier narrow-range Slope minimum of 9.023252 and rounded Focus loss of 8.814415 remain achievable with the wider controls.

| Output | Winning start (zero-based) | Converged | Iteration limit | No certified descent step | Search time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slope | 3 | 0 | 55 | 9 | 756.6 s |
| Focus | 3 | 4 | 58 | 2 | 715.0 s |
| Direct Focus | 3 | 2 | 56 | 6 | 735.8 s |

### How much steering did the fits use?

These diagnostics replay the continuous winners without refitting. The shares count photo-weighted removed chroma where the magnitude of the effective slope exceeds the stated threshold. The cap replays reduce only the slope control magnitude. The black replay sets all six handles to the positive-slope endpoint. The last column measures the change in output lightness after rotating the hue entering Output by 180° with lightness and chroma held fixed.

| Output | Removed C above 0.40 | Above 0.45 | Loss at cap 0.40 | At cap 0.45 | All handles at black | Opposite hue RMS ΔJ_A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Slope | 89.13% | 85.41% | 9.712196 | 9.137186 | — | 0.0000 |
| Focus | 70.63% | 50.01% | 13.375184 | 12.207197 | 19.625952 | 1.1287 |
| Direct Focus | 77.25% | 61.63% | 12.950775 | 11.763851 | 15.724680 | 0.6133 |

All three used the extra range. For Direct Focus, 61.63% of weighted removed chroma had an effective slope above 0.45. Forcing all six of its handles to zero raised loss from 8.786680 to 15.724680. That replay retains the fitted maximum of 0.693535 and the rest of the Direct Focus grade.

A separate equivalence test copied the **Slope** winner into each Focus variant with all handles at black and Maximum Slope equal to the winning positive slope. Both translations reproduced 9.07576445 continuously and 9.24262221 after rounding, within 1e−8. The report includes rounded diagnostics separately. These extra replays are excluded from the 192 starts.

### Winning Output settings

Focus handles are offsets in percent relative to the AP1 unit-cube cusp. Direct Focus handles are absolute `J_A`. The [offline comparison](../../products/perceptual-grade-dctl/README.md#offline-output-comparison) uses the rounded Output columns on a shared probe.

| Control | Slope continuous | Slope rounded | Focus continuous | Focus rounded | Direct Focus continuous | Direct Focus rounded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saturation Knee | 0.037072 | 0.04 | 0.037810 | 0.04 | 0.033167 | 0.03 |
| Chroma Compression Strength | 1.320006 | 1.32 | 1.330919 | 1.33 | 1.306196 | 1.31 |
| Slope or Maximum Slope | 0.471160 | 0.47 | 0.730130 | 0.73 | 0.693535 | 0.69 |
| Shadow Slope Transition | 46.393622 | 46 | 48.228070 | 48 | 47.027368 | 47 |
| Highlight Slope Transition | 934.727107 | 935 | 935.006273 | 935 | 934.823550 | 935 |
| Focus Distance | — | — | 1.816033 | 1.82 | 1.192538 | 1.19 |
| 30° handle | — | — | −99.983315 | −100 | 0.000001 | 0 |
| 90° handle | — | — | −56.648167 | −57 | 27.877483 | 28 |
| 150° handle | — | — | −77.300927 | −77 | 11.508648 | 12 |
| 210° handle | — | — | −99.657660 | −100 | 0.000000 | 0 |
| 270° handle | — | — | −35.313769 | −35 | 19.747153 | 20 |
| 330° handle | — | — | −81.471070 | −81 | 13.288926 | 13 |

### Upstream settings for Resolve

Use the matching column for each Output, with Custom Source White, Forward direction, 203-nit reference white, 1000-nit Tone and Adaptation, AP1 and limiting off. The only rounding repair in each recipe was a 0.999 scale on Warp geometry before rounding to maintain invertibility. These values include the repair. The generated `results.md` contains every continuous and rounded value.

| Stage | Controls in order | Slope rounded | Focus rounded | Direct Focus rounded |
| --- | --- | --- | --- | --- |
| Linear | Exposure, Source White x and y | 1.05, 0.2498, 0.1493 | 1.03, 0.2509, 0.1463 | 0.95, 0.2519, 0.1500 |
| Linear | Cyan–Red and Yellow–Blue Balance | −0.03, −0.19 | −0.09, −0.13 | −0.09, −0.12 |
| Linear | Cyan–Red and Yellow–Blue Spread | −30.4, −22.7 | −23.6, −12.5 | −25.1, −11.7 |
| Linear | Cyan–Red and Yellow–Blue Heading | 20.1°, 28.8° | 20.6°, 27.5° | 23.1°, 29.1° |
| Warp | Half-Influence Saturation | 0.70 | 0.86 | 0.67 |
| Tone | Input Shadows, Midtones and Highlights in nits | 0.01, 52.9, 699.4 | 0.01, 53.0, 685.1 | 0.01, 52.9, 688.3 |
| Tone | Black Compression in nits, Remap Fit | 10.000, 2 | 10.000, 2 | 10.000, 2 |
| Adaptation | Shadows a and b, Midtones a and b | 7.8, −14.3, 29.0, −29.6 | 8.2, −13.8, 30.7, −28.0 | 8.1, −13.9, 30.0, −28.6 |
| Adaptation | White a and b, Highlights a and b | 56.7, −51.0, 92.8, −88.7 | 60.1, −47.7, 100.0, −80.5 | 58.8, −48.8, 97.2, −84.9 |
| Adaptation | Half-Influence Saturation | 1.00 | 0.99 | 1.00 |
| Appearance | Saturation Contrast and Pivot | 1.96, 0.89 | 2.03, 0.88 | 1.97, 0.88 |
| Appearance | Shadow and Highlight Chroma | −3.76, 0.05 | −3.90, −0.05 | −3.97, −0.06 |
| Appearance | Tone Crossover and Width | 0.342, 0.89 | 0.341, 0.91 | 0.343, 0.92 |

Each Warp row lists Exposure, Radial Spread, Radial Hue Offset, Perpendicular Spread and Perpendicular Hue Offset, in that order.

| Anchor | Slope rounded | Focus rounded | Direct Focus rounded |
| --- | --- | --- | --- |
| 30° | 0.03, 149.8, −21.2°, 17.2, −7.2° | 0.08, 149.0, −27.5°, 2.8, −18.5° | −0.10, 149.8, −21.5°, −6.6, −22.5° |
| 90° | 0.46, 119.4, −34.6°, 85.2, −50.0° | 0.47, 68.3, −26.1°, 42.5, −45.1° | 0.43, 76.5, −30.7°, 42.0, −38.6° |
| 150° | 0.10, 19.7, −31.5°, 101.8, 0.5° | 0.07, 4.7, −27.4°, 123.1, −1.5° | 0.09, 8.7, −29.1°, 149.8, −0.8° |
| 210° | −0.10, 106.3, 37.5°, 48.2, 27.2° | 0.13, 93.3, 48.8°, 46.2, 12.6° | 0.17, 102.4, 39.6°, 55.8, −3.8° |
| 270° | 0.38, 117.6, −9.3°, 45.4, 42.2° | 0.38, 87.2, −6.7°, 39.1, 36.4° | 0.42, 79.7, −14.0°, 20.5, 32.8° |
| 330° | 0.39, −21.3, −50.7°, 40.3, −29.0° | 0.15, −51.6, −28.3°, 34.6, −41.5° | 0.09, −49.5, −39.2°, 23.9, −40.4° |

### Historical comparison with narrower slope ranges

With Slope limited to ±0.40 and Focus to 0.45, Focus achieved the lowest continuous and rounded losses. Slope won 36 of 64 paired starts. The separate endpoint replays of Slope through Focus reproduced 9.02325196 and 9.64929262 for the continuous and rounded grades.

| Output | Best loss | Median loss | Rounded loss | Mean ΔE | P95 ΔE | Max ΔE | Uniform off-grid P95 | Gray P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Slope | 9.023252 | 12.3725 | 9.649293 | 2.3437 | 5.9095 | 45.7711 | 35.6892 | 7.5569 |
| Focus | 8.794360 | 15.3198 | 8.814415 | 2.3138 | 5.9464 | 43.9813 | 34.4945 | 7.5569 |

Loss is independently replayed photo-weighted mean squared ΔE. The 26 photographs give 25,759 vertices positive weight. Mean, P95 and maximum refer to that support for each continuous winner. The last two columns cover 32,768 uniformly sampled cell interiors and 128 neutral samples respectively. The much larger uniform P95 values show that both recipes have significant errors away from the photo-weighted distribution.

| Output | Winning start (zero-based) | Converged | Iteration limit | No certified descent step | Search time |
|---|---:|---:|---:|---:|---:|
| Slope | 3 | 1 | 59 | 4 | 559.7 s |
| Focus | 3 | 1 | 58 | 5 | 763.3 s |

Both winning searches reached the 1,500-iteration limit. The results establish the best fits observed under this search budget. Reading back each exported cube reproduced its replay loss within 0.000001.

The Focus winner used the full 0.45 slope magnitude. The effective slope exceeded 0.40 for 13.72% of photo-weighted removed chroma. Lowering Maximum Slope to 0.40 with the rest of that grade fixed raised loss to 9.135674. The hue adjustments moved all six cusps toward black, reaching it at 30° and almost reaching it at 210°. Rotating the input hue at Output by 180° with lightness and chroma fixed changed output J_A by 0.665 RMS across the photo-weighted lattice.

#### Historical Output settings

| Control | Slope continuous | Slope rounded | Focus continuous | Focus rounded |
|---|---:|---:|---:|---:|
| Saturation Knee | 0.026294 | 0.03 | 0.010286 | 0.01 |
| Chroma Compression Strength | 1.339396 | 1.34 | 1.402385 | 1.40 |
| Compression Slope | +0.400000 | +0.40 | — | — |
| Maximum Slope | — | — | 0.450000 | 0.45 |
| Shadow Slope Transition | 46.066684 | 46 | 43.057801 | 43 |
| Highlight Slope Transition | 934.677353 | 935 | 934.219460 | 934 |
| Focus Distance | — | — | 1.065465 | 1.07 |
| 30° Focus J % | — | — | −100.000 | −100 |
| 90° Focus J % | — | — | −56.857 | −57 |
| 150° Focus J % | — | — | −77.617 | −78 |
| 210° Focus J % | — | — | −99.999814 | −100 |
| 270° Focus J % | — | — | −33.421 | −33 |
| 330° Focus J % | — | — | −80.197 | −80 |

#### Historical upstream settings for Resolve

Pair each rounded Output with its own column below. Use Custom Source White, Forward direction, 203-nit reference white, 1000-nit Tone and Adaptation, AP1 and limiting off. The rounded recipes scale Warp geometry by 0.998 for Slope and 0.999 for Focus to keep the sectors invertible. The tables already include that adjustment. The generated `results.md` includes the continuous values for every control.

| Stage | Controls in order | Slope rounded | Focus rounded |
|---|---|---|---|
| Linear | Exposure, Source White x and y | 0.99, 0.2461, 0.1408 | 0.98, 0.2477, 0.1458 |
| Linear | Cyan–Red and Yellow–Blue Balance | −0.05, −0.23 | −0.09, −0.13 |
| Linear | Cyan–Red and Yellow–Blue Spread | −27.9, −26.2 | −21.3, −12.6 |
| Linear | Cyan–Red and Yellow–Blue Heading | 20.3°, 24.1° | 19.3°, 28.0° |
| Warp | Half-Influence Saturation | 0.65 | 0.86 |
| Tone | Input Shadows, Midtones and Highlights in nits | 0.01, 52.7, 704.9 | 0.01, 52.3, 693.7 |
| Tone | Black Compression in nits, Remap Fit | 10, 2 | 10, 2 |
| Adaptation | Shadows a and b, Midtones a and b | 7.7, −14.5, 29.0, −29.8 | 8.0, −14.7, 30.3, −29.9 |
| Adaptation | White a and b, Highlights a and b | 56.7, −51.4, 91.6, −89.1 | 59.6, −51.1, 97.4, −85.8 |
| Adaptation | Half-Influence Saturation | 1.00 | 0.86 |
| Appearance | Saturation Contrast and Pivot | 2.03, 0.88 | 2.25, 0.89 |
| Appearance | Shadow and Highlight Chroma | −3.99, 0.03 | −4.00, 0.13 |
| Appearance | Tone Crossover and Width | 0.341, 0.91 | 0.348, 0.98 |

Enter the Warp controls in this order — Exposure, Radial Spread, Radial Hue Offset, Perpendicular Spread, Perpendicular Hue Offset.

| Anchor | Slope rounded | Focus rounded |
|---:|---|---|
| 30° | −0.06, 149.7, −24.6°, 19.1, −11.5° | 0.10, 149.8, −23.7°, 12.3, −13.4° |
| 90° | 0.50, 111.6, −36.9°, 83.4, −40.9° | 0.40, 86.1, −31.2°, 65.7, −49.9° |
| 150° | 0.18, 13.6, −28.0°, 114.5, 3.0° | 0.11, 8.0, −29.5°, 111.7, −3.2° |
| 210° | 0.08, 81.7, 51.2°, 80.1, 28.7° | 0.15, 102.3, 55.5°, 56.8, 22.5° |
| 270° | 0.42, 95.7, 0.9°, 35.9, 32.1° | 0.39, 104.9, 0.5°, 44.4, 42.8° |
| 330° | 0.32, −48.3, −27.7°, 29.2, −57.0° | 0.16, −46.5, −23.1°, 34.5, −40.6° |

## Contribution of stages and control families

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:contribution-study --show-output
```

The private target produces `results.md` and `report.json`. It fits all 64 subsets of the six stages and measures each family's contribution with the other families adjustable. Every row runs the full Grade and display pipeline with unity Saturation Gain, full Tone H–K Influence, and a 203-nit Tone Input White. Locked controls take their native reference values, including D65 source white, zero slope, transitions at 10 and 985, a 0.4 saturation knee, Chroma Compression Strength 2 and Gamut Softness 0 with AP1 limiting on. A frozen recipe is replayed with the remaining sliders at the full winner. The refitted recipe measures how much of that loss the other sliders can recover.

Stage Shapley credit is the average loss reduction from making a stage adjustable across all stage orderings. Unique cost is the loss increase from locking it in the full model. The paired comparisons cover Linear Spread and Warp Radial Spread, Warp Exposure and Chroma Slope, Global Exposure and the Tone input landmarks, and Source White and Adaptance. The Tone scale comparison fixes the geometric mean of the three free landmarks at its reference while retaining two degrees of freedom for curve shape. The tied Warp comparison shares a single exposure across the six anchors. The Source White comparison also runs with Adaptance Half-Influence Saturation fixed at 0.25 or 1.

The search runs four matched starts per adjustable configuration. It interleaves reset, warm, local Sobol and broad Sobol starts across configurations in a single resource-bounded process pool. Duplicate masks share results. The all-locked configuration is scored directly. The fit sums over the 25,759 vertices with positive photo weight. The best independently replayed photo-weighted mean squared ΔE determines the winner. Rank ranges and paired marginal costs show sensitivity to omitting one start. Signed differences remain visible when a restricted fit beats an enclosing fit.

Off-grid diagnostics compare analytic Grade replay to tetrahedral interpolation of the Kodak cube in encoded RGB at 32,768 cell-interior points and on a separate 128-point input gray ramp. The report includes mean and P95 ΔE and signed candidate-minus-target J′ and C′ errors. Regional tables use target lightness boundaries of 25, 50 and 75, target chroma boundaries of 5 and 25, and six 60° hue sectors for C′ ≥ 5. Each region carries its sample count.

The report compares the full 66-control Slope winner with the prior 67-control study and its 66-control Gain-locked fit when the LUT, photo profile, metric, OCIO, and off-grid sampling provenance match. The historical study let Tone H–K Influence and Input White vary in both fits. The comparison retains each search's observed winner and reports changes in regional off-grid P95.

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

The first 14 scalars control Linear and Tone in all three fits. Peak Anchor Nits is fixed at 1000, reference white at 203 nits and direction at Forward. Source White uses Custom. Tone Input White is fixed at 203 nits and Tone H–K Influence at 1. The four input landmarks must increase strictly. Remap Fit varies continuously through the published width equation `0.05 × 2^(−fit)`. The DCTL accepts integer Fit values.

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

All three fits add 50 shared controls and their own steering controls. Each of the five Warp families has an independent slider at each of 30°, 90°, 150°, 210°, 270° and 330°. Adaptance offers two axes for each of Shadows, Midtones, White and Highlights. The full fitter omits Saturation Gain and passes unity when replaying the shared reference. [DCTL specification](../../products/perceptual-grade-dctl/src/ui-spec.json) · [Generated Warp controls](../../products/perceptual-grade-dctl/tools/generate_dctl.py)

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
| XYZ Output Saturation Knee | 1 | 0–2 | 0.4 | 0.01 |
| XYZ Output Chroma Compression Strength | 1 | 0–4 | 2 in study, 0 in Resolve | 0.01 |
| Slope only · Compression Slope | 1 | −1 to +1 | 0 | 0.01 |
| Both Focus variants · Maximum Slope | 1 | 0–1 | 0.40 | 0.01 |
| Shadow Slope Transition | 1 | 1–1093 | 10 | 1 |
| Highlight Slope Transition | 1 | 2–1094 | 985 | 1 |
| Both Focus variants · Focus Distance | 1 | 0.25–4 | 1 | 0.01 |
| Focus only · Focus J % | 6 | −100 to +100 | 0 | 1 |
| Direct Focus only · Direct J | 6 | 0–100 | 50 | 1 |

The three fits share the first 62 controls and both transition positions. Slope fits 65 controls and each Focus variant fits 72. At a given knee `k`, the slope magnitude is bounded by `0.90 / max(0.90, k)`. The normalized search coordinates cover the entire legal interval, including both signs for Slope. The fitter keeps the highlight transition at least one unit above the shadow transition. The separate contribution study uses Slope with AP1 limiting and also fits Gamut Softness (0–0.5, default 0, step 0.01).

## Signal path and loss

For each input triple `(r,g,b)/32`, decode standard Kodak Cineon (95 black, 685 reference white, 300 ten-bit codes per decade) to scene-linear Rec.709, including signed sub-black and above-white samples. Convert through XYZ D65 with Bradford adaptation to ACEScg at the ACES white. The stored LUT row supplies the target display code.

Apply Grade's Linear matrix in XYZ D65, with unit scene white at 203 cd/m². In the full fit, Warp deforms the opened chart and applies saturation-weighted exposure by hue. Tone applies near-black compression and the four-landmark remap, scaling achromatic lightness and opponent chroma together. Adaptance interpolates a/b destinations at the four **output** tonal landmarks. Appearance shapes saturation contrast and tonal chroma. Output applies the selected compression and optional gamut mapping.

Tone uses the full H–K chroma coefficient of 66 when measuring Tone height and solving for the common gain. A zero-height ray receives unity gain. Physical chart closure folds cone responses back inside their response pole.

Both [Output variants](../../products/perceptual-grade-dctl/README.md#xyz-output) compress absolute chroma above `C = knee × |J_A|`. If the path intersects the knee at `C₀`, the new chroma is `C₀ + e / (1 + q e / 100)` for excess `e = C − C₀` and strength `q`. Both preserve hue and restore the original lightness sign.

All three preserve `I = Y(|J_A|) − m C`, with reciprocal tails near black and cube white. Slope sets `m` directly. Focus sets it from the neutral intercept and the adjusted AP1 unit-cube cusp at the input hue. Direct Focus interpolates six absolute lightnesses at 30° through 330° in 60° intervals, using periodic smoothstep and no cusp lookup. Both Focus variants steer through unit white using the same equation. JAX differentiates the analytic solution. NumPy independently solves for the distance of the neutral intercept from the focus and for the knee on the appropriate interval.

The optional limiter uses the DCTL's shared 1024 × 256 quantized log-saturation atlas for the selected RGB cube and applies the same face correction. The cube spans [0, 1024] on each linear channel. Limiting off preserves signed values through Output. The downstream OCIO display processor still has its own range operations.

The Linear + Tone benchmark uses geometric projection into the native AP1 cube. [Tone](../../products/perceptual-grade-book/docs/book/src/theory/tone.md) · [Reference cube projection](../perceptual-grade-reference/src/cube_guard.py)

Each benchmark applies ACES 2.0 SDR 100-nit Rec.709 rendering and the BT.1886 display. The differentiable view uses the repository's OCIO-derived parameters and tables. Independent replay uses NumPy reference Grade math, the pinned OCIO 2.5 ACEScg display processor and Colour's Hellwig model. Re-reading the exported LUT verifies its lattice loss.

Decode display codes with gamma 2.4. Use adopted white D65 at Y=100, adapting luminance 20.3 cd/m², background Y=10, Dark surround and full adaptation. Normalized display white has J=100. Use the revised relative coordinates `J′ = 1.7 J/(1 + 0.007 J)` and `C′ = 2.4 log1p(0.098 C)/0.098`, with a′ and b′ given by the cosine and sine of hue times C′. For Euclidean distance ΔE at each vertex, the loss is `Σ(w × ΔE²) / Σw`. The photo-weighted mean uses unsquared ΔE. Its p95 is the first sorted ΔE whose cumulative weight reaches 95%. The maximum and worst row index cover vertices of positive weight. The optimizer, independent replay ranking and exported-cube verification use the same profile. [Hellwig and Fairchild, Revising CAM16-UCS](https://doi.org/10.2352/CIC.2022.30.1.48)

## Optimization and derivatives

`color_tools.perceptual_grade_lut_fit.objective.shape(theta, scene_ap1)` returns display-linear Rec.709. `slider_gradients(theta, scene_ap1, target_ucs, weights=weights)` returns the loss and its native slider derivatives for the supplied rows and weights. The native parameter orders are `linear.NAMES` (9), `joint.NAMES` (14), and `full.NAMES` (66).

The new Output comparison uses `objective.shape_for(variant)` and `output_fit.MODELS[variant].NAMES`. Each configuration runs **64 matched starts** with seed 2383, comprising reset, the historical Linear + Tone warm start, 30 nearby Sobol perturbations and 32 broad Sobol points. The shared controls use the same coordinates across all configurations. The two Focus variants share Sobol coordinates for steering. Their handle values map to different physical ranges. Slope samples a signed interval. Warp geometry is admitted by the same invertibility certificate. Only positive-weight vertices enter the solver. Each winner is replayed on all 35,937 vertices and scored separately on 32,768 off-grid points and a 128-sample neutral ramp against the tetrahedral interpolant of the encoded LUT.

The report also rounds each winner to DCTL steps, including integer Remap Fit, and scores that recipe without further optimization. If rounding violates Tone order or the Warp certificate, it raises the midtone landmark one step above shadows or contracts the rounded Warp geometry toward neutral and records the adjustment. If rounding breaks the slope–knee bound, it reduces the slope magnitude to the largest legal hundredth at the rounded knee, keeping its sign. The report records repairs and scores the result through the independent reference pipeline.

The report replays the continuous and rounded Slope winners as Focus by copying the absolute slope into Maximum Slope and setting all offsets to −100% for nonnegative slopes or +100% otherwise. Direct Focus also replays a nonnegative Slope winner with six zero handles. Its handles cannot reach cube white for a negative slope. Each equivalent replay must agree within 1e−8. Additional replays cap the magnitude at 0.40 and 0.45 for each variant or put all six focus handles at black with the remaining controls fixed. Only the original 64 starts per variant participate in the rankings.

JAX compiles a float64 loss and reverse-mode gradient per worker. Every trial must pass the reference Warp sector and winding certificate before evaluating the lattice. The projected limited-memory BFGS solver backtracks failed proposals and records certificate rejections, iteration counts and termination reasons. Each worker replays its best eligible settings independently for every start. The lowest replay loss determines the exported cube.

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
