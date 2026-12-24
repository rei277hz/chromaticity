# Perceptual Grade LUT fitter

The standard fit model is [A02 with 1,000-nit Shared Highlights](#a02-with-1000-nit-shared-highlights).
Import `A02_FINAL` from `a02_final` through the `:a02_final` Buck library.
The control studies fit Perceptual Grade to per-pixel grades from other
applications. Validation uses nine looks, each fitted with photographic
and uniform weights. Run Buck2
commands from the repository root.

## Evaluate the reference grade

The [A02_1000 evaluator](src/a02_reference.py) defines numerical behavior
for the Blender extension, the Resolve DCTL and the LUT Editor's open grade.
It calls the same float64 grading
functions as the fitter. It requires no chart, photographs or optimizer run.
The [physical specification](src/a02_spec.py) owns the control names, defaults,
ranges and fixed landmarks. Use `parameters` and `slider_values` to translate
between physical settings and the fitter's internal vector.

Depend on `//libraries/perceptual-grade-lut-fit:a02_reference` and set
`JAX_ENABLE_X64=1` before importing JAX. Inputs and outputs are finite
arrays of shape `(..., 3)`. The open grade preserves signed scene-linear
colors with reference white at 203 nits.

```python
from color_tools.perceptual_grade_lut_fit import a02_reference as grade

settings = grade.Settings(input_highlights_ev=1., toning_white_b=.25)
forward = grade.evaluate_xyz([[.2, .18, .15]], settings)
recovered = grade.evaluate_xyz(forward, settings, inverse=True)
```

- `evaluate_xyz` takes XYZ D65. `evaluate_ap1` takes ACEScg. `evaluate_rgb`
  also accepts `space="Linear Rec.709"` or `"Linear Rec.2020"`.
- `evaluate_stage` takes XYZ D65 for `linear` and `output`. It takes open
  signed `(J_A, a, b)` triples for `hue_density`, `tone`, `black`, `toning`,
  `saturation`, `compression` and `exposure`, in that order.
- `evaluate_stack(values, grades, directions)` takes a list of settings and
  optional per-entry `"forward"` or `"inverse"` directions. Inverting the
  stack reverses the order and flips each direction. Forward stacks apply
  optional Output once with the final entry’s controls, even if that entry
  runs in reverse.
- Omit `gamut` for an open grade. A final `"ap1"`, `"rec709"` or
  `"rec2020"` shoulder is forward-only. It preserves the input encoding.
  The ACES view transform belongs only to display scoring. Invalid settings,
  nonfinite inputs, singular Linear inverses and unreachable Compression
  inverses raise errors.

The `:evaluate` binary reads one JSON object on stdin. It accepts `values`,
`controls`, `inverse`, `space` (default `"XYZ D65"`) and `gamut`. Supply
`grades` and optional `directions` for a stack, or `stage` for an isolated
operation. This request returns graded `values` and model ID `A02-1000`.
A malformed request returns a JSON error on stderr and exits with code 2.

```json
{"values":[[0.2,0.18,0.15]],"controls":{"exposure":-1.0}}
```

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:evaluate
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:a02_fixtures[json]'
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:a02_reference_tests
```

The generated synthetic probes include mixed grades, isolated edits,
hue seams, signed and HDR colors, a reachable inverse and all three gamut
limits. Product parity on these public probes is separate from the
[nine-look numerical verdict](#numerical-soundness). The `src/history`
helpers only support older research comparisons.

The [Lean proofs](proofs/PerceptualGrade/Grade.lean) show that every
reachable open Grade or Stack target has a unique inverse under the stated
parameter and domain conditions. They cover real arithmetic. The native
products use independent implementations, so their floating-point results
are measured against the evaluator. The extension's `:a02_proof` CI target
checks the theorems and audits their transitive axioms.

## Grade a chart in another application

Use both sources below for the nine-look studies. Generate them with the
[grading image study](../grading-image-study/README.md#generate-a-chart).

```sh
buck2 build --remote-only '//libraries/grading-image-study:shadow_chart_256[image]' \
  --out /tmp/grade-shadow-256.exr
buck2 build --remote-only '//libraries/grading-image-study:validation_chart_512[image]' \
  --out /tmp/grade-validation-512.exr
```

1. Open the source EXR as raw data. R stores X, G stores Y and B stores Z
   in scene-linear CIE XYZ D65. White has Y = 1 at 203 nits. Convert
   explicitly into the grading space and back to XYZ D65.
2. Apply a deterministic per-pixel grade. Disable automatic color conversions,
   spatial filters, grain, resizing and flips. Preserve the pixel order.
3. Apply identical settings to each source. Save the [eight stock looks](#shadow-lightness-and-chroma-studies)
   and the [direct 2383 look](#control-alternatives) in the ignored
   `grades/shadow-256/` and `grades/validation-512/` directories. The 256
   chart supplies training and holdout pixels. The independent 512 chart
   evaluates frozen settings.

| Mode | Returned EXR | Candidate |
| --- | --- | --- |
| `xyz` | Scene-linear XYZ D65, including signed and above-one values | Open Grade with Limit to Gamut off |
| `aces` | Display-linear XYZ D65 with white Y = 1 | Grade limited to AP1, then the ACES 2.0 SDR 100-nit Rec.709 BT.1886 view |

For display looks, decode normalized BT.1886 codes into linear light before
converting linear Rec.709 to XYZ D65. The nine-look studies retain display
pixels only where all three graded linear Rec.709 channels lie in [0, 1].
Signed and HDR source colors remain eligible in both modes.

Use a single-part EXR with lossless FLOAT RGB where possible. HALF also
works with less precision. Optional alpha is ignored. Both windows must
match the source, all RGB values must be finite and every channel must
cover the full image. Stripped color tags are accepted. Conflicting tags
produce a warning and never trigger conversion.

The objective is mean squared Euclidean ΔE in modCAM16 UCS J′a′b′. Both
modes use D65 with a 203-nit reference, full adaptation, dark surround,
L_A = 20.3 and Y_b = 10. Lightness is compressed as
`J′ = 1.7 J_A / (1 + 0.007 |J_A|)` and chroma as
`C′ = (2.4 / 0.098) log1p(0.098 C)`, preserving hue.

The original four-look study uses a different 256 chart. Generate
`//libraries/grading-image-study:appearance_space_volume_256[image]`
and put those returns directly in `grades/`. Its sample locations differ
from the shadow chart even though their dimensions match.

### Original chart photo weights

The tracked `chart_photo_weights.npz` uses all 26 linear Rec.2020 D65 photographs. Each image has equal mass, divided equally among pixels. Exposures at −2, −1, 0, +1 and +2 stops get 10%, 20%, 40%, 20% and 10%. Each exposed color contributes to the four nearest source colors by inverse squared signed modCAM16 UCS distance, separately in each half. Exact hits get the entire mass. Both modes share this distribution. Unvisited colors have zero weight. A missing profile or chart fingerprint mismatch fails the fit.

The current profile reaches 25,663 fitting and 25,633 holdout pixels. Mass concentrates on a small subset. Effective sample counts, computed as `1 / sum(w²)` for normalized weights, are 50.0 and 36.2 respectively. The mean distances from exposed photos to the nearest chart colors are 8.16 and 6.43 ΔE. These measure source coverage, independent of any grading result.

Only regeneration of this profile needs the original photos under `photos/`.

```sh
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:weights-chart[profile]' \
  --out libraries/perceptual-grade-lut-fit/chart_photo_weights.npz
buck2 test --remote-only //libraries/grading-image-study:cube_chart_tests \
  //libraries/perceptual-grade-lut-fit:chart_tests //libraries/perceptual-grade-lut-fit:tests
```

## Shadow lightness and chroma studies

These experiments use the differentiable fit model for search, scoring and EXR export.

The [shadow chart](../grading-image-study/README.md#shadow-chart-for-the-control-study) uses eight returns in `grades/shadow-256/`. Make the four looks below with each film stock. For the original chart, use only the four 5219 files in `grades/`. The pixel assignments differ between charts despite their identical dimensions. Buck2 exposes each study when all its grades are present.

| Look | Kodak 5219 | Fuji 8547 |
| --- | --- | --- |
| Open XYZ | `ev0-rgc-5219.exr` | `ev0-rgc-8547.exr` |
| 2383 EV0 | `ev0-rgc-5219-ev0-rgc-2383fix.exr` | `ev0-rgc-8547-ev0-rgc-2383fix.exr` |
| 2383 EV−1 | `evm1-rgc-5219-evp1-rgc-2383fix.exr` | `evm1-rgc-8547-evp1-rgc-2383fix.exr` |
| 2383 EV−2 | `evm2-rgc-5219-evp2-rgc-2383fix.exr` | `evm2-rgc-8547-evp2-rgc-2383fix.exr` |

Each open look uses scene-linear XYZ with Limit to Gamut disabled. For the other three looks, change exposure before the stock LUT and compensate before 2383 when making the grade. Return display-linear XYZ. The candidate always starts with the same source chart. In display mode only, the candidate includes AP1 limiting and the ACES 2.0 Rec.709 BT.1886 transform.

Run each study separately. Each search job covers one grade and a batch of designs. Shared coordinates use the same Sobol draws. Disabled sliders stay at reset with zero gradient. The first study compares 12 designs per grade using four local and four wide starts. The studies from Black Level through the two-anchor landmark comparison use three starts. The three-anchor comparison restores all eight.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:control-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/shadow
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:control-study-original \
  --out libraries/perceptual-grade-lut-fit/results/control-study/original
```

Open `index.html` for the ranking, paired comparisons, regional errors and links to the winning EXRs. Each `report.json` includes the split and weight fingerprints, every start, native settings, boundary hits and stopping reasons. The control order applies to normalized and native vectors. Residuals are candidate minus target in J′, a′, b′.

Each study selects the lowest photo-weighted training loss among the optimized starts and exact reset. It ranks designs by the average within-grade percentage change in holdout loss, giving each grade equal weight. The stock averages compare each family’s four looks. The table by film stock shows where the remaining loss falls and gives signed lightness and chroma errors. Highlighted increases exceed 5%. Changes in the winning start can affect these results.

Use the shadow chart for decisions about dark colors. The original chart has only seven holdout colors with 0 < Y < 0.01. The shadow report compares J′, C′ and ΔE on the D65 ramp, including zero-weight grays. The horizontal axis measures input stops relative to Y = 1. The isolated point at the left gives the response to exact black. The ranking also scores the same winners with exact black excluded and the other holdout weights renormalized.

### Black Level and Warp Exposure

The follow-up fit vector drops Shadow Chroma, Highlight Chroma, Tone Crossover and Width. Saturation Contrast and Pivot remain adjustable. The starting design uses 59 XYZ or 66 ACES controls including Black Level and independent Black Compression.

In the first study on 5219, this design’s largest mean shares of photo-weighted training loss were 28.5% for 0.01 ≤ Y < 0.05, 35.7% for compressed saturation 0.5 to 0.8, and 27.4% for hues 240–300°. The three partitions overlap. Blue samples were too light on all four 5219 grades.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:compact-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/compact
```

This study uses the original photo weights and split for every grade. It refits the baseline under the same solver settings as each alternative. Four Black Level methods, two Warp Exposure modes and two chroma settings give 16 designs across eight grades. Each fit uses three starts, for 384 solver runs in total.

The three starts correspond to rows 0, 1 and 4 of the first study. Start 0 begins at reset. Start 1 uses a local Sobol perturbation for open XYZ and sets the three Output Limits to 1.25 for display fits. Start 2 uses the first wide Sobol draw. All designs start with the same physical displacement at black. The small search budget can make rankings sensitive to local minima.

| Black Level design | Controls | Shape |
| --- | ---: | --- |
| Separate | 2 | Original lift and adjustable Black Compression |
| Lift only | 1 | Same lift with Black Compression disabled |
| Extended | 1 | Higher Black Level ceiling with a constant slope between ¼ and ¾ of gray |
| Merged | 1 | Same higher ceiling with the lowest slope starting at black |

Black Level gives the displacement B at zero in J_A. All curves are continuously differentiable, preserve ±18% gray and leave larger magnitudes unchanged. With M equal to the positive gray anchor, the original limit is 0.45M and both new curves allow 0.675M. The minimum slope at either limit is 0.1. Merged uses a slope of 1 − 4B/(3M) from zero through M/2, with quadratic joins on the negative side and above M/2.

**Lift Chroma** scales the opponent pair before Adaptance by `1 + k × ΔJ_A/(0.675M)` at the actual displacement, with k in [−0.8, 0.8]. At reset k is zero. This tests whether the shadow chroma bias can be addressed with one extra control. **Warp J only** applies the existing Warp Exposure multiplier to J_A alone. This tests the blue lightness bias without simultaneously reducing chroma at the Warp stage. The original mode multiplies all three coordinates. Both preserve the same six-anchor hue geometry and admission check. These are forward-model experiments. No inverse implementation or Blender performance claim follows from the results.

### Results with three starts on eight grades

Use **Merged Black Level with the existing Warp Exposure** for the smaller design. It removes the independent Black Compression slider and improves all eight grades. **Lift Chroma** is the strongest use of the freed slider if keeping the same count is acceptable. Both designs retain Saturation Contrast and Pivot. All comparisons below use a fresh three-start baseline with separate Black Level and Black Compression and the four tonal controls disabled.

| Design | XYZ / ACES sliders | 5219 loss change | 8547 loss change | All grades | Excluding exact black | Mean ΔE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate | 59 / 66 | — | — | — | — | 2.125 |
| Lift only | 58 / 65 | −4.6% | −0.4% | −2.5% | −2.5% | 2.071 |
| Extended | 58 / 65 | −18.0% | −19.9% | −19.0% | −18.8% | 1.815 |
| Merged | 58 / 65 | −26.5% | −43.3% | −34.9% | −34.3% | 1.622 |
| Merged with Lift Chroma | 59 / 66 | −32.8% | −45.0% | −38.9% | −38.4% | 1.523 |

Each row keeps Warp Exposure on the full chart ray. Loss change averages the percentage change on each grade’s holdout. Mean ΔE averages the eight photo-weighted means. Merged won all 32 comparisons against Separate when holding the Warp and chroma choices fixed, and 87 of 96 comparisons between matched starts. Simply disabling Black Compression won 13 of 32 comparisons.

| Target | Separate loss | Merged loss | Merged with Lift Chroma loss | Change vs Separate | Black Level in J_A | Lift Chroma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5219 XYZ | 6.122 | 5.113 | 4.772 | −22.0% | 12.32 | +0.800 |
| 5219 + 2383 EV0 | 6.895 | 5.319 | 5.153 | −25.3% | 15.41 | +0.723 |
| 5219 + 2383 EV−1 | 7.870 | 6.443 | 6.211 | −21.1% | 19.70 | −0.553 |
| 5219 + 2383 EV−2 | 17.127 | 8.841 | 6.351 | −62.9% | 32.46 | −0.800 |
| 8547 XYZ | 3.688 | 2.784 | 2.719 | −26.3% | 10.31 | +0.800 |
| 8547 + 2383 EV0 | 3.949 | 2.945 | 2.903 | −26.5% | 14.57 | +0.794 |
| 8547 + 2383 EV−1 | 2.971 | 1.622 | 1.612 | −45.7% | 18.77 | +0.106 |
| 8547 + 2383 EV−2 | 8.195 | 1.814 | 1.503 | −81.7% | 28.14 | −0.679 |

The final three columns describe Merged with Lift Chroma. It won seven grades outright. On 8547 EV0, Merged with J_A-only Warp Exposure and no Lift Chroma scored 2.852. Adding Lift Chroma to Merged with the existing Warp lowered loss on all eight grades, with a median reduction of 3.4%. Its largest benefits came at EV−2, where it reduced loss by another 28.2% on 5219 and 17.2% on 8547. Both EV−2 baselines hit the old Black Level ceiling of 23.11.

Applying Warp Exposure to J_A alone raised average loss by 3.0% across 64 matched design comparisons. All four regressions above 5% used this mode. On 5219 EV0 they were Separate with Lift Chroma (+6.8%), Lift only with Lift Chroma (+7.9%) and Lift only (+11.4%). On 8547 EV0 it was Separate (+8.4%).

The solver reached the 1,500-iteration cap in 357 of 384 runs. The wide start won 11 of 128 fits. Repeating selection while omitting each start in turn kept both top designs in the Merged family. Omitting start 1 reversed their Warp ordering. Treat small differences as provisional.

### Remaining errors

With Merged and Lift Chroma, input saturation from 0.5 to 0.8 accounts for 38.9% of the remaining holdout loss on 5219 and 36.1% on 8547. The 240–300° sector is the largest hue contributor on both stocks. Within that sector, inputs with saturation ≥ 0.5 carry 5.8% of holdout weight and account for 17.1% of 5219 loss and 16.3% of 8547 loss. These groups overlap.

The same saturated blues are too light on all eight training splits. Their mean signed holdout errors are +1.11 J′ and −0.62 C′ for 5219, and +0.42 J′ and −0.34 C′ for 8547. Three Fuji winners reached the −0.5 EV bound at the 270° Warp anchor. The next experiment should test widening the existing Warp Exposure range to ±1 EV with the same three starts. Check the blue lightness improvement against chroma loss and the full-grade holdout.

### Warp Density and chroma compression

The Density study starts from **Merged Black Level** with the existing Warp Exposure, no Lift Chroma and no independent Black Compression. Saturation Contrast and Pivot stay adjustable. This gives 58 controls for open XYZ and 65 for display. The comparison asks whether one per-hue change can take over the jobs of several existing sliders, especially for blue and highly saturated colors.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:density-comparison-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/density
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:density_tests \
  //libraries/perceptual-grade-lut-fit:control_study_tests
```

The interactive `index.html` compares isolated changes on eight sample colors. The numerical readings precede preview clipping. Fitted charts use all the original photo weights and both stocks. The comparison replays training settings and verifies that the same two designs advance when scoring the full chart. The model here is forward only.

#### Round one

All variants keep six Warp hue adjustments. The signed chart has achromatic lightness J_A, chroma C and brightness magnitude M = √(J_A² + 66 C). A brightness-preserving move changes the chroma to lightness ratio, then rescales the entire chart ray to recover M. It preserves the sign of J_A. Pulling Density down makes a positive-J_A color darker and richer.

| Warp design | Vertical adjustment | Radial adjustment |
| --- | --- | --- |
| Exposure + Spread | Scale all three coordinates by 2^s | Existing opponent-plane map |
| Density + Spread | Scale the mapped opponent pair by 2^(−s) and restore the mapped brightness | Existing map |
| Shared response + Spread | Use a fraction of s for Density and the remainder for Exposure | Existing map |
| Exposure + Radial Density | Apply Exposure after the map | Restore the incoming brightness after the map |
| Radial Density only | Remove the six vertical sliders and Neutral Protection | Restore the incoming brightness after the map |

Here s is the interpolated, neutral-protected amount in stops. The shared response uses one global fraction in [0, 1]. The experiment reuses the native Warp setting names in the search records. The HTML labels them by function. Each design tests three chroma shoulders, with adjustable Compression Slope, with slope fixed at zero, and with zero slope followed by brightness restoration. Radial Density only also tests removing the whole shoulder. This gives 16 designs × 8 grades × 3 starts = 384 fits.

#### Round two

`density-parents-shadow` uses only supported training pixels. It picks one Radial Density only variant and one of the other variants. Within each family, designs less than one percentage point behind the best mean relative training loss compete on control count, then on loss. The parents and per-grade training losses are in `report.json` under `selection`.

Each parent tests all eight combinations of three changes.

- **Linked** gives each hue one spread and one angle for both Warp axes. The shared ranges are −95% to 150% and ±90°. The six-sector admission check still applies. This removes twelve controls.
- **Color follows contrast** uses the local logarithmic slope e = M F′(M)/F(M) of Tone. After Tone and before Black Level, multiply the opponent pair by 2^[k(e−1)/(e+1)] and restore brightness. One global k in [−1, 1] sets the response.
- **Print** replaces the parent’s shoulder setting with a signed linear AP1 response before Output. Each channel x becomes x(1 + p max|RGB|)/(1 + p|x|), with one strength p in [0, 1]. Grays and the largest absolute channel stay fixed. The report measures hue rotation from Print alone before Output, separately from final hue error. Both angular measures use shortest rotations and require C′ ≥ 1 at both ends.

The two unchanged parents reuse their first-round fits. The combined report covers 30 unique designs and 720 solver runs. It lists the best average relative holdout loss, the best design below 58 open controls and the fewest controls within 5% of the best normalized loss. Per-grade increases over 5% are flagged against the fresh first-round baseline.

Two diagnostics help interpret close calls. First, the report omits each start in turn and reselects both sets of winners on training. Second, it measures local overlap at each winner with an adjustable Slope. The columns of the final UCS Jacobian are weighted by the square roots of the holdout photo weights. A least-squares projection estimates the fraction of one control’s squared effect that a combination of other controls can reproduce. A score near 100% indicates local redundancy. Slider limits and finite moves may still distinguish the controls.

#### Density results on both stocks

**Keep Exposure and give Radial Density the job of Spread. Link both Warp axes and add one Color Follows Contrast slider. Keep adjustable Compression Slope.** The resulting Warp has one Exposure, one Density and one hue angle at each of six anchors, plus shared Neutral Protection. It removes twelve perpendicular controls and adds one global control. Its normalized holdout loss is 1.6% above the best of the 30 designs.

| Design | XYZ / ACES controls | 5219 loss Δ | 8547 loss Δ | Mean loss Δ | Mean ΔE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Merged baseline | 58 / 65 | — | — | — | 1.620 |
| Density replacing Exposure | 58 / 65 | +0.9% | +0.6% | +0.7% | 1.604 |
| Shared response replacing Exposure | 59 / 66 | +0.8% | −2.3% | −0.8% | 1.616 |
| Exposure + Radial Density | 58 / 65 | −2.2% | −9.7% | −6.0% | 1.561 |
| Radial Density only | 51 / 58 | +11.9% | −1.2% | +5.4% | 1.649 |
| Radial Density only + Follow | 52 / 59 | −5.6% | −15.2% | −10.4% | 1.521 |
| Exposure + Radial Density + Follow | 59 / 66 | −6.8% | −20.7% | −13.7% | 1.502 |
| **Linked Exposure + Radial Density + Follow** | **47 / 54** | **−5.1%** | **−19.6%** | **−12.3%** | **1.512** |
| Linked Exposure + Radial Density + Follow + Print | 45 / 52 | −2.1% | −18.1% | −10.1% | 1.544 |

Linked refers to the two geometric axes. Exposure remains independent. Every row except Print uses the adjustable shoulder. The comparison uses the new three-start baseline. Its mean ΔE differs slightly from the earlier 1.622 obtained with the same controls. Mean loss Δ averages the eight within-grade percentage changes in photo-weighted squared ΔE. Mean ΔE averages the eight photo-weighted means directly.

| Grade | Baseline loss | 47-control loss | Loss Δ | Mean ΔE | Follow | Slope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5219 XYZ | 5.115 | 4.651 | −9.1% | 1.727 | +1.000 | −0.259 |
| 5219 EV0 | 5.321 | 5.479 | +3.0% | 1.907 | +1.000 | +0.075 |
| 5219 EV−1 | 6.442 | 6.360 | −1.3% | 2.031 | +0.050 | +0.217 |
| 5219 EV−2 | 8.824 | 7.677 | −13.0% | 2.245 | −1.000 | +0.087 |
| 8547 XYZ | 2.776 | 2.449 | −11.8% | 1.171 | +1.000 | +0.006 |
| 8547 EV0 | 2.948 | 1.878 | −36.3% | 1.047 | +0.974 | −0.164 |
| 8547 EV−1 | 1.622 | 1.414 | −12.8% | 0.959 | +0.639 | +0.038 |
| 8547 EV−2 | 1.816 | 1.500 | −17.4% | 1.012 | −0.466 | −0.002 |

**Overlap.** In the linked 47-control design, the six radial adjustments together reproduce a median 20.6% of an individual Exposure move’s squared effect. They reproduce 13.9% of a Slope move. Adding all six Exposure adjustments raises the latter to 33.6%. In the alternative with vertical Density and conventional Spread, Spread reproduces 45.9% of a Density move. This supports giving Density the radial position.

**Matched changes.** Radial Density improved 20 of 24 first-round comparisons against Spread. Removing Exposure improved only 3 of 24. Fixing Slope at zero improved 3 of 40. In round two, Color Follows Contrast improved 60 of 64 comparisons and 153 of 192 paired starts. The fitted sign changes across grades. Linking Warp axes costs 3.4% on average over all second-round pairs. The 45-control Print design is the smallest within 5% of the best average loss, but it increases 5219 EV−1 loss by 14.6%. Its mean absolute hue rotation before Output ranges from 0.07° to 2.30° across grades.

**Remaining errors.** With the 47-control design, samples with 0.5 ≤ S < 0.8 contribute 32.1 points of baseline loss, down from 37.9. For hues 240–300° with S ≥ 0.5 the contribution falls from 16.7 to 14.3. Those blues remain too light and pale on all eight grades. For 5219 their mean ΔE falls from 3.671 to 3.444, while their signed mean ΔJ′ increases from +1.110 to +1.187. The mean ΔE of 5219 samples with Y ≥ 1 also rises from 3.380 to 3.619. For 8547 the corresponding bright samples improve from 2.965 to 2.664.

**Search sensitivity.** Of 720 runs, 648 reached 1,500 iterations. The three starts won 52, 170 and 18 of the 240 fits respectively. Leaving out one start at a time keeps the recommended design 7.7% to 12.3% ahead of the similarly reselected baseline. Excluding exact black gives a 12.2% gain. Small differences between designs remain provisional.

### Warp controls and Tone lightness

This study starts from **Best Overall** in the Density comparison. It keeps Merged Black Level, Warp Exposure with shared Neutral Protection, brightness-preserving radial Density, Color Follows Contrast, Saturation Contrast, Pivot and the adjustable chroma shoulder. It compares all combinations of three Warp geometries, two Tone inputs and two Follow behaviors. Each has 59 XYZ or 66 ACES controls.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:warp-tone-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/warp-tone
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:warp_tone_tests \
  //libraries/perceptual-grade-lut-fit:warp_tone_browser_tests \
  //libraries/perceptual-grade-lut-fit:control_study_tests
```

Open `index.html` to explore isolated edits around 270° and the 300° midpoint. The hue ramps show destination angle, hue shift, angular derivative, radial gain, signed lightness and modeled brightness. The report includes fitted EXRs and residuals for each grade and design. In `report.json`, keys list geometry, Tone input and the quantity Follow preserves, in that order. For example, `anchor-ja-hk` uses anchor shaping, J_A Tone and H–K Follow. The search records give the native setting names in order for each geometry.

#### Three Warp geometries

All three interpolate the original six Exposure amounts in input hue. The **matrix** baseline keeps the independent perpendicular controls and the existing sector certificate. The two alternatives map hue and log₂ density gain independently. The primary anchors remain at 30°, 90°, 150°, 210°, 270° and 330°. Each offers a hue offset of ±180° and Density from −95% to +150%, corresponding to gains of 0.05 to 2.5.

Destination gaps wrap in the positive direction and must sum to one turn. The minimum gap is 0.0001° for numerical stability. The alternatives use monotone rational quadratics with positive slopes. At each primary anchor, use the harmonic mean of the adjacent output-to-input angular span ratios as the base derivative. Both alternatives interpolate log₂ gain with smoothstep between primary anchors. Let t be the fraction through one 60° input sector.

| Geometry | Hue adjustment | Density adjustment |
| --- | --- | --- |
| Anchor shaping | Hue Separation multiplies the base derivative by 2^s for s from −2 to +2 stops. Positive values separate nearby hues, negative values gather them. | Density Balance B ranges from −0.5 to +0.5 stops. Add `8t(1−t)² B_left − 8t²(1−t) B_right`. A positive setting adds density toward the next hue and removes it toward the previous hue. |
| Transition editing | Midpoint Hue moves the intervening 30° knot by ±90% of the output half-gap. Its slope is the harmonic mean of the two half-sector rates. | Midpoint Density D ranges from −1 to +1 stop. Add `16t²(1−t)² D`, reaching the full adjustment halfway through the sector. |

The midpoint controls are labeled by input angle, from 0° to 300° in 60° steps. Zero trims keep the midpoint at the mean destination hue along the positive arc and the geometric mean of its neighbors’ gains. From reset, setting Midpoint Hue to +50% at 300° moves that hue to 315°, while both 270° and 330° stay fixed. Rotating all six anchors by +120° then carries that midpoint to 75°. Primary rotations can exceed 90° as long as the destination anchors stay in circular order. Neither kind of secondary edit moves a primary anchor. Both alternatives restore the incoming H–K brightness after changing the opponent pair and before applying Exposure.

#### Tone and Follow

The H–K driver evaluates Tone at `x = √(J_A² + 66 C)` and solves for the ray gain that produces brightness F(x). The J_A driver uses `x = |J_A|` and scales all three chart coordinates by `F(x)/x`. At zero, the gain is the right derivative F′(0), including for chromatic points on that plane. Both drivers provide the local contrast `e = x F′(x)/F(x)`, with limit one at zero.

Color Follows Contrast uses that same driver’s e. The H–K setting restores the modeled brightness of the toned color after the chroma change. The J_A setting leaves its achromatic coordinate unchanged. Warp Density always retains H–K compensation.

#### Scoring and selection

The study refits all 12 designs across eight grades with the same photo weights, split, three starting draws and 1,500-iteration budget. The two alternatives share physical primary settings with the baseline wherever their ranges allow. The secondary draws are centered at each slider’s own reset. Each training winner is also rescored unchanged under all three other Tone and Follow combinations for its geometry. This separates the immediate effect of a switch from the result after refitting.

The recommendation prefers transition editing, then anchor shaping, within 1% of the lowest mean normalized holdout loss, subject to no grade losing more than 5% against `matrix-hk-hk`. If neither qualifies, keep the matrix with its best driver combination passing the per-grade guard. Overlap uses the fraction of each secondary move’s squared UCS effect that the 18 primary Warp directions can reproduce locally. The tables show the median over the six controls and all grades, omitting zero effects.

#### Warp and Tone results

**Choose Midpoint Hue and Midpoint Density. Keep H–K in Tone and Color Follows Contrast.** This design won on mean normalized holdout loss. At each of the six transitions, the two new controls independently set where the midpoint hue lands and how much density it has. Both endpoint colors stay fixed. Exposure, Density and Hue remain on the six primary anchors. The control count stays at 59 for open XYZ and 66 for display.

The table gives changes in photo-weighted mean squared modCAM16 UCS ΔE against the refitted matrix with H–K in both stages. Negative is better. The first driver is Tone’s input and the second is the quantity Follow preserves. Each cell averages the eight grades equally.

| Warp | H–K / H–K | H–K / J_A | J_A / H–K | J_A / J_A |
| --- | ---: | ---: | ---: | ---: |
| Matrix | 0.00% | −0.88% | +44.22% | +38.63% |
| Anchor shaping | −1.34% | +0.33% | +40.59% | +37.01% |
| Transition editing | **−1.72%** | +1.01% | +44.27% | +40.55% |

With H–K in both stages, transition editing improved 7 of 8 grades and 19 of 24 matched starts against the matrix. The largest gain came from 5219 EV−2. Anchor shaping won the direct comparison on five grades and finished only 0.39% behind on aggregate, inside the 1% band. The matrix with J_A Follow also came within 1%, but raised 8547 EV0 loss by 7.09%, exceeding the 5% limit.

| Grade | Matrix mean ΔE | Anchor mean ΔE | Midpoint mean ΔE | Midpoint loss vs matrix |
| --- | ---: | ---: | ---: | ---: |
| 5219 XYZ | 1.688 | 1.675 | 1.668 | +0.28% |
| 5219 + 2383 EV0 | 1.880 | 1.826 | 1.877 | −1.01% |
| 5219 + 2383 EV−1 | 1.971 | 2.003 | 1.983 | −0.13% |
| 5219 + 2383 EV−2 | 2.299 | 2.293 | 2.231 | −7.99% |
| 8547 XYZ | 1.171 | 1.171 | 1.166 | −0.90% |
| 8547 + 2383 EV0 | 1.048 | 1.042 | 1.042 | −0.65% |
| 8547 + 2383 EV−1 | 0.960 | 0.941 | 0.954 | −0.99% |
| 8547 + 2383 EV−2 | 1.045 | 0.985 | 0.992 | −2.36% |
| **Mean** | **1.508** | **1.492** | **1.489** | **−1.72%** |

**Distinct controls.** The 18 primary Warp controls could reproduce a median 44.2% of a Midpoint Density move’s squared effect and 46.9% of a Midpoint Hue move’s effect. Those figures were 45.3% and 59.1% for Density Balance and Hue Separation, and 61.3% and 55.6% for Perpendicular Spread and Hue. No midpoint trim reached a limit in the eight winning H–K / H–K fits. One came close, with +89.0% at 60° for 5219 EV−1.

**Tone and Follow.** J_A Tone lost all 48 comparisons holding geometry and Follow fixed, averaging 42.1% higher loss after refitting. At a given |J_A| it applies the same ray gain to pale and vivid colors. H–K lets their chroma affect where they sample Tone. With midpoint controls, switching Tone alone raised loss 583.9% with the existing settings and 47.0% after refitting. The refitted increase was 34.9% for 5219 and 59.1% for 8547. Switching only Follow to preserve J_A raised loss 21.5% with the existing settings and 2.8% after refitting. Switching both raised refitted loss 43.3%, or 6.6 percentage points less than the sum of their isolated effects.

**Where the differences occur.** On a scale where the refitted matrix loss is 100, replacing H–K Tone with J_A in the midpoint design increased the lightness component from 27.9 to 53.8. Samples with 0 < Y < 0.05 rose from 23.7 to 47.5 points. Keeping H–K and changing only the matrix to midpoints reduced the contribution of 0.5 ≤ S < 0.8 from 37.1 to 36.5. Blues at 240–300° with S ≥ 0.5 remained too light and pale on all eight grades. Their mean ΔE fell from 3.403 to 3.308 for 5219 and rose from 1.745 to 1.762 for 8547.

**Search sensitivity.** Of 288 runs, 281 reached 1,500 iterations. Omitting one start at a time left midpoints 0.96% to 4.30% ahead of the similarly reselected matrix, with anchor shaping narrowly ahead of midpoints when the wide start was omitted. The two geometries are close. The case for H–K Tone is much stronger.

**Archived baseline.** The earlier Density study’s Best Overall averaged 1.502 ΔE. The fresh matrix search reached 1.508 with the same starts, with most of the loss difference on 8547 EV−2. Replaying all eight archived winners through the new matrix path reproduced their saved losses within 8 × 10⁻¹⁵. Against those archived fits, midpoints lowered normalized loss 1.03%. Their worst regression was 3.58% on 8547 EV−2, still inside the grade limit.

### Tone shaping and Toning

This forward-only experiment uses **Transition editing** with H–K in Tone, Follow and Warp Density. The baseline has 59 open or 66 display controls, including Merged Black Level. **Toning** is the study name for adding color by mapped tonal level. The production model and earlier studies retain their original names and behavior.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:tone-toning-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/tone-toning
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:tone_toning_tests \
  //libraries/perceptual-grade-lut-fit:toning_selection_tests \
  //libraries/perceptual-grade-lut-fit:toning_report_tests \
  //libraries/perceptual-grade-lut-fit:warp_tone_browser_tests
```

Open `index.html` to compare a grade’s fitted Tone curve, slope, local contrast, a/b tint and influence weights with the refitted baseline. The source and destination table shows how closely each **soft** mapping hits its nominal level. The extended D65 plot samples the entire grade from black to 10,000 nits without assigning targets or weights. The per-grade D65 plots use the measured holdout ramp. Isolated slider sweeps show the effect of one adjustment at a time. The complete `report.json` includes the selection history, native settings, training starts, error breakdowns, Jacobian screens and curves. Each grade and design has a fitted XYZ EXR and a row-major array of signed J′a′b′ residuals.

The optional `buck2 test --remote-only //libraries/perceptual-grade-lut-fit:toning_study_browser_tests` exercises the real report in offline Chromium. This target depends on the full study. The regular browser test uses a small EXR fixture.

#### Mapping brightness

The source landmarks are still in nits, with adjustable shadows, midtones and highlights around fixed 203-nit white. Tone maps H–K brightness toward the nominal destinations, with the peak fixed at 1,000 nits. Remap Fit controls the width of integrated logistic windows. At identical source and destination levels the residual window weights vanish, so Fit alone cannot produce contrast from reset.

| Tone model | Change from the baseline |
| --- | --- |
| Wider Fit range | Extend Fit from [−2, 2] to [−2, 4]. Keep width proportional to the source peak in H–K. |
| Split Fit | Give the first and last two intervals independent Fit values. Scale the widths by the fixed destination peak. |
| Midtone Contrast | Change the slope at the nominal midtone by a factor of 2 raised to the slider value in stops. |
| Shadow & White Contrast | Give shadows and white independent slope controls. |
| Split Fit + Midtone | Combine both widths with the midtone slope. |
| Seven rises | Fit seven relative interval rises on an eight-interval grid. Normalize the total rise to the nominal peak. |

All alternatives use the extended Fit range. Contrast and rise experiments compose the soft map with increasing rational quadratics. Slope controls range from −2 to +2 stops and work even at the original source nits. Black and peak stay fixed under this additional curve. Follow uses the local contrast of the composed map, including its derivative.

#### Adding color by tonal level

Direct Toning interpolates signed a/b pairs linearly or with cubic Hermite curves. Black has zero tint, and the last tint continues above its level. The original four locations are the neutral J_A values for 3.148, 36.54, 203 and 1,000 nits. The dense probe adds a midpoint in J_A before each of those levels. The digits in each design name number the resulting grid from 1 to 8, so the baseline is `current-linear2468`. The shared experiment moves the two lower Tone destinations with the Toning locations. Independent layouts keep the Tone destinations unchanged.

The broad alternative uses overlapping shadows and midtones weights peaking at levels 25 and 50, with a smooth highlights ramp from the original midtone to peak. The four-pair version adds a white bell. This tests a gamma-like editing gesture in opponent space. The responsive variant also changes the gain along three opponent directions at 30°, 150° and 270°. Each gain is bounded between 0.25 and 1.75 and follows the slope of the tint over a ±5-unit window. Uniform and responsive edits give the same shift on neutral inputs with the same settings. Each response is tested with |J_A| or H–K as the selector, and with either J_A unchanged or H–K restored after the shift.

#### Comparing the designs

Each round reuses the eight shadow charts, 26-photo profile, three matched starts and 1,500 iterations per start. The objective is the full weighted mean squared modCAM16 UCS ΔE. The solver sums values and gradients in blocks over every supported training pixel. It includes AP1 limiting and ACES 2.0 Rec.709 BT.1886 only for the six display grades. The search and the next round’s selection use training data exclusively.

1. Measure the Tone alternatives, the eight-level linear tint and the two dense probes together.
2. Project the dense tint onto all three-, four- and five-level subsets and a proposed shared grid. Use bounded least squares with the mapped training weights of each grade. Refit the selected layouts, interpolation choices and broad responses.
3. Cross selector, color response and brightness preservation for the best eligible direct and broad layouts on training.
4. Combine the leading responses and Tone shapes and test placing Toning on either side of Black Level.
5. Refit the leading practical training design with one adjustment at a time held at reset. Remove both axes together for each tint.

The final ranking weights each grade equally by its holdout loss divided by its own freshly fitted baseline loss. The recommendation minimizes control count within 1% of the best eligible normalized loss. Eligibility requires at most 61 open and 68 display controls, no grade more than 5% worse than baseline and a passing Toning screen on every grade. The dense probes stay visible outside the selection. The screen checks the determinant of isolated Toning on signed samples and continuity across joins. Passing this finite check does not establish global invertibility. A separate test checks Tone monotonicity. The overlap columns measure the fraction of a small edit’s weighted squared UCS displacement reproducible locally by white balance, exposure, Black Level and Follow together.

#### Tone and Toning results

**Add Shadow Contrast and keep the four existing Toning locations.** The recommended design has 60 open controls or 67 display controls. It uses the extended Remap Fit range [−2, 4] and one contrast control, with White Contrast fixed at zero. In the report this is `regional-linear2468-omit79`. Shadow Contrast adjusts the tangent at the nominal shadow destination (J_A ≈ 19.60 for a neutral). At zero the added curve is identity. At +1 stop the local slope doubles. All four Toning a/b pairs still interpolate linearly by |J_A| after Black Level. Toning preserves J_A.

| Model | XYZ / display | Mean ΔE | Holdout loss change |
| --- | ---: | ---: | ---: |
| Fresh midpoint baseline | 59 / 66 | 1.499 | 0.00% |
| Wider Fit range | 59 / 66 | 1.485 | −0.81% |
| Split Fit | 60 / 67 | 1.489 | −1.66% |
| Midtone Contrast | 60 / 67 | 1.441 | −4.61% |
| Split Fit + Midtone Contrast | 61 / 68 | 1.430 | −6.22% |
| **Shadow Contrast** | **60 / 67** | **1.382** | **−9.08%** |
| Shadow & White Contrast | 61 / 68 | 1.373 | −9.53% |
| Original Tone, four cubic Toning pairs | 59 / 66 | 1.461 | −4.76% |
| Original Tone, five cubic Toning pairs | 61 / 68 | 1.418 | −8.48% |
| Original Tone, four broad Toning pairs | 59 / 66 | 1.531 | +1.99% |
| Seven rises, original Toning | 66 / 73 | 1.249 | −21.27% |
| Seven rises, eight Toning pairs | 74 / 81 | 1.178 | −27.31% |

Each row averages eight grades equally. Mean ΔE averages the per-grade weighted mean distance. Loss change averages the percentage change in weighted **squared** distance relative to each grade’s baseline. The two metrics can rank candidates differently.

| Grade | Baseline mean ΔE | Recommended mean ΔE | Loss change | Shadow Contrast (stops) | Remap Fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5219 XYZ | 1.670 | 1.619 | −3.40% | +0.45 | 0.55 |
| 5219 + 2383 EV0 | 1.871 | 1.798 | −2.27% | +0.40 | 0.56 |
| 5219 + 2383 EV−1 | 1.980 | 1.841 | −4.01% | +0.84 | 0.97 |
| 5219 + 2383 EV−2 | 2.329 | 2.042 | −15.84% | +1.51 | 1.96 |
| 8547 XYZ | 1.162 | 1.103 | −6.79% | +0.30 | 2.28 |
| 8547 + 2383 EV0 | 1.042 | 0.959 | −7.67% | +0.37 | 2.14 |
| 8547 + 2383 EV−1 | 0.945 | 0.837 | −9.41% | +0.60 | 1.31 |
| 8547 + 2383 EV−2 | 0.990 | 0.860 | −23.23% | +1.26 | 1.64 |

**What each adjustment buys.** With Shadow and White Contrast together as the parent, fixing White Contrast at reset cost 0.49% on average after refitting. Fixing Shadow Contrast cost 11.27%, Follow 14.43% and Remap Fit 15.32%. Resetting one Toning pair cost 92.60% at shadows, 14.78% at midtones, 27.24% at white and 9.43% at peak. The peak pair is useful despite its small mean influence of 2.4%. In the recommended fits, white balance, exposure, Black Level and Follow together reproduced a median 21.0% of the local effect of Shadow Contrast. The corresponding figure was 77.9% for the midtone source landmark.

**Toning and the gamma analogy.** The best independent three-, four- and five-pair projections all placed the lowest pair at 0.544 nits. The strongest direct refit added it to the four original levels with cubic interpolation. Giving those five pairs a color-dependent response reduced the gain from 8.48% to 6.00% and exceeded the regression limit on one grade. Broad controls lowered average loss on 8547 but raised it on 5219. Moving the two lower Tone destinations with the revised Toning points raised loss by about 9% on average. The shared linear layout improved six grades yet regressed by 93.84% on 8547 XYZ and 69.86% on 8547 EV0.

**Ordering and safety.** Placing Toning before Black Level lost 38 of 40 paired comparisons. With black faded to zero tint, this order leaves the lifted black neutral. Restoring H–K after Toning lost all 64 matched comparisons. Every design selecting tint by H–K had sampled orientation reversals on all eight grades. Two additional cubic designs selecting by |J_A| and restoring H–K also failed the screen on some grades. The recommended additive tint has determinant one on each linear segment. This finding concerns Toning only. Tone, Follow and Warp Density keep H–K.

**What remains.** Relative to a baseline loss of 100, the recommendation lowers the J′ component from 27.70 to 23.17. Source colors with 0 < Y < 0.05 fall from 24.18 to 19.73. Colors at or above white barely change, from 25.01 to 24.71. The seven-rise curve with original Toning brings those bright colors down to 20.41 and the low group to 15.04. On the open 8547 fit and its EV0 display version, the optimized lower source landmarks nearly coincide and the highlight source reaches approximately 10,000 nits. The nominal 19.60 and 51.35 shadow and midtone destinations then map to actual H–K values near 34 and 34 for open 8547, and 36 and 36 for EV0. The mapping is soft enough to give up much of that separation.

**Search sensitivity.** Of 1,272 runs across 53 designs, 1,244 reached 1,500 iterations. Omitting one matched start at a time leaves Shadow Contrast 7.59% to 9.61% ahead of the reselected baseline. Excluding exact black gives an 8.94% gain. The fresh midpoint baseline averaged 1.499 ΔE versus 1.489 in the preceding study, with the largest loss difference on 5219 EV−2. Against the saved midpoint winners the recommendation still improves all eight grades, by 8.60% on average. Treat close rankings as provisional. Holdout colors are used for the final design choice, so the reported gains describe these eight grades.

### Tone landmarks and Shadow Contrast

This fit-only study starts from **Shadow Contrast** with Remap Fit in [−2, 4]. It keeps Transition editing, H–K in Tone and Color Follows Contrast, and four linear Toning pairs selected by |J_A| after Merged Black Level. Shadow Contrast multiplies the curve tangent at the shadow destination by 2 raised to the setting in stops. Its range is [−2, 2] and its reset is zero. The 203-nit white anchor remains nominal, with Linear Exposure responsible for overall exposure. The soft mapping can drift from its nominal destinations. There is no white adjustment.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:landmark-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/landmarks
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:landmark_tests \
  //libraries/perceptual-grade-lut-fit:landmark_selection_tests \
  //libraries/perceptual-grade-lut-fit:landmark_report_tests
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:landmark_study_browser_tests
```

The browser test uses the complete study. Open `index.html` to inspect soft landmark mapping, derivatives, isolated edits, transition sensitivity, fitted EXRs and per-grade residuals. The machine-readable results are in `report.json`. The study retains the two scene-linear XYZ and six display comparisons, 26-photo profile, shadow chart, three matched starts, solver limits and training-only fit selection of the preceding study.

#### Transition and placement

**Shadow Slope Transition** is a temporary per-grade fit variable. It sets the join in the chroma compression axis at |J_A| = A. Below A the axis is `2A − A² / |J_A|`. Above A it is |J_A|. This has a different role from Shadow Contrast in Tone. The solver searches [1, 1093] logarithmically starting at 60. Compare `original-fixed60` against `original` to measure the effect of freeing it after full refitting. The sensitivity slider freezes every other setting and varies only A. The highlight transition stays absent.

The original lower destinations correspond to 3.148 and 36.54 neutral nits. Each new pair is common to all grades. Tone locations also determine the reset source nits and move the Shadow Contrast tangent with the shadow level. Toning locations determine where its four a/b offsets take full effect. Black Level keeps its original displacement range and falloff to J_A ≈ 51.35 throughout.

For each of Tone only, Toning only, shared locations and independent locations, learn the ordered levels in neutral J_A within the original source-nits domains. Use a minimum gap of 0.1 J_A. During placement only, cache the Linear and Warp output of each grade’s baseline training winner. Optimize the common levels together with the grade-specific settings from Tone onward, minimizing the average training loss ratio against each grade’s free baseline. Use three location seeds and up to 350 iterations each. Try neighboring half-stop combinations relative to 203 nits with 55 iterations to readjust the downstream settings. Give the best continuous and rounded locations independent full refits with every stage unlocked. The placement search consumes training colors exclusively. Each full refit starts from the original three draws adapted to its own locations.

#### Compact alternatives to seven rises

The earlier seven-rise curve could move nominal white by changing the balance of rises below and above it. The new six-rise probe normalizes the two regions separately. Below white it fits five relative rises across six intervals. Above white it fits one across two intervals. Each region uses the last interval as its reference.

The practical alternatives bend one or two of four intervals bounded by black, shadows, midtones, white and peak. After Shadow Contrast, split an interval halfway along the H–K axis. A setting b in [−2, 2] gives the lower half a fraction `2^b / (1 + 2^b)` of the total rise. Positive values brighten the middle of that interval. Two monotone rational quadratics preserve its endpoints, have unit slope there and share the harmonic mean of the two rates at the midpoint. Zero gives the identity. Follow uses the derivative of the full composition.

Test all four single edits and six pairs on the original and training-leading revised layouts. For each layout, select the best single and double edit on training and refit with Shadow Contrast or Remap Fit held at reset. Removing an interval edit reuses the already fitted subset. The report also measures local overlap with Exposure, the three source sliders and Compression Slope. Each projection excludes the control being measured.

The 60 open and 67 display baseline controls exclude the temporary transition. Allow up to 62 and 69 respectively. Prefer the fewest controls within 1% of the lowest eligible normalized holdout loss. Exclude the fixed reference, capacity probes, any failed Toning screen and regressions over 5% on any grade relative to the free baseline.

#### Landmark results

**Keep the 3.148 and 36.54 nit anchors for the two-bend design.** The strongest eligible fit was `original-bend14`. It adds one bend between black and shadows and one between white and peak. Mean ΔE fell from 1.381 to 1.300. Photo-weighted squared ΔE improved on seven grades, by 5.29% on average. The only increase was 1.00% on 8547 EV−1. The study leaves Shadow Slope Transition free for future experiments.

| Design | XYZ / display | Mean ΔE | Holdout loss Δ | Worst grade Δ |
| --- | ---: | ---: | ---: | ---: |
| Shadow Contrast, free transition | 60 / 67 | 1.381 | 0.00% | 0.00% |
| Toning only, learned locations | 60 / 67 | 1.369 | −1.26% | +3.83% |
| Shared half-stop locations | 60 / 67 | 1.337 | −4.06% | +2.35% |
| Original anchors, black–shadow and midtone–white | 62 / 69 | 1.307 | −4.33% | −0.42% |
| **Original anchors, black–shadow and white–peak** | **62 / 69** | **1.300** | **−5.29%** | **+1.00%** |
| Shared half stops, black–shadow and midtone–white | 62 / 69 | 1.323 | −5.68% | +10.03% |
| Original anchors, six rises | 66 / 73 | 1.249 | −12.92% | −4.19% |
| Shared half stops, six rises | 66 / 73 | 1.217 | −14.59% | −4.45% |

Loss changes are averaged across eight grades, each normalized to its own free baseline. Mean ΔE averages the eight weighted means directly. A negative value in the last column means every grade improved. Both six-rise probes exceed the control budget.

**What the lower locations control.** The Tone pair determines the source sliders at reset and their nominal destinations. The solver still adjusts the source sliders separately for each grade. Toning applies at fixed levels of mapped |J_A|. This table gives neutral-equivalent nits for both pairs. It compares layouts without extra bends.

| Layout | Tone nits | Toning nits | Holdout loss Δ |
| --- | ---: | ---: | ---: |
| Original | 3.148 / 36.540 | 3.148 / 36.540 | 0.00% |
| Tone only | 1.048 / 37.827 | 3.148 / 36.540 | +5.73% |
| Toning only | 3.148 / 36.540 | 2.534 / 45.021 | −1.26% |
| Shared | 1.358 / 40.013 | 1.358 / 40.013 | +3.08% |
| Independent | 1.049 / 37.794 | 2.731 / 45.498 | +6.37% |
| Tone only, half stops | 1.121 / 35.886 | 3.148 / 36.540 | +7.33% |
| Toning only, half stops | 3.148 / 36.540 | 2.243 / 50.750 | −0.01% |
| Shared, half stops | 1.121 / 35.886 | 1.121 / 35.886 | −4.06% |
| Independent, half stops | 1.121 / 35.886 | 2.243 / 50.750 | +6.66% |

**Best at the same count.** Moving both pairs to −7.5 and −2.5 stops relative to 203 nits gave the largest gain without adding sliders. Its gain came from 8547 (−8.37%), with 5219 nearly unchanged (+0.26%). Omitting the first start turned this into a 5.72% overall regression. Moving only Tone to those exact levels raised loss 74.59% on 8547 EV−2. Only the original and shared half-stop layouts were tested with bends. The data give little reason to move midtones far from 18% gray, and the best shadow location depends on the curve.

**Source separation.** Moving the anchors did not resolve the nearly coincident lower source values on 8547 XYZ and EV0. With the two recommended bends, the open fit used 1.914 and 1.915 nits, mapping them to 33.020 and 33.027 H–K. EV0 used 7.711 and 7.776 nits, reaching 35.545 and 35.758 H–K. With the shared half stops and no bends, the two mapped values agreed to three decimals on both grades.

#### Shadow Slope Transition and local bends

The first loss column compares complete refits on the original anchors with no bends. Freeing the transition improved six grades and changed average loss by +0.12%. The two-bend columns show settings from the recommended fits. The final column resets only their transition to 60, keeping all other settings frozen.

| Grade | Free vs 60 loss Δ | Free baseline J_A | Two-bend J_A | Compression Slope | Black–shadow | White–peak | Two-bend loss Δ vs free | Freeze at 60 Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5219 XYZ | −0.06% | 14.69 | 33.81 | −0.353 | −0.493 | +0.260 | −3.44% | +0.12% |
| 5219 + 2383 EV0 | −0.38% | 63.77 | 65.01 | +0.097 | −0.757 | +0.319 | −2.54% | +0.24% |
| 5219 + 2383 EV−1 | −1.58% | 79.41 | 77.27 | +0.256 | −1.250 | +0.081 | −2.02% | +6.65% |
| 5219 + 2383 EV−2 | +6.30% | 1093.00 | 100.48 | +0.380 | −1.998 | +0.177 | −9.42% | +3.86% |
| 8547 XYZ | −0.04% | 50.71 | 62.18 | +0.115 | −0.572 | −0.597 | −8.32% | +0.01% |
| 8547 + 2383 EV0 | +2.29% | 280.87 | 723.42 | +0.037 | −0.541 | −1.237 | −5.28% | +0.85% |
| 8547 + 2383 EV−1 | −3.42% | 119.47 | 98.40 | +0.365 | −0.819 | −0.445 | +1.00% | +17.83% |
| 8547 + 2383 EV−2 | −2.18% | 151.46 | 47.94 | +0.030 | −1.468 | +0.231 | −12.29% | −0.01% |

The large 723.42 value coincides with a small Compression Slope. Freezing that transition at 60 cost under 1%, while moving 98.40 to 60 on 8547 EV−1 cost almost 18%. A fixed value needs its own refits on the eventual curve. The frozen sweeps measure sensitivity only.

**What the two bends buy.** Holding the black–shadow bend at zero cost 6.59% after refitting. Holding the white–peak bend at zero cost 3.67%, Shadow Contrast 7.91% and Remap Fit 20.12%. All eight fits darkened the lower interval. The upper bend changed sign across grades. Black Level alone reproduced a median 50.2% of the local squared effect of the lower bend. The three source sliders together reproduced 46.3% of the upper bend. Much of the overall improvement occurred at 0 < Y < 0.05, which fell from 21.82 to 17.33 points per 100 baseline loss. Samples at Y ≥ 1 barely changed (26.65 to 26.68). The six-rise probe on the revised layout brought these groups to 14.81 and 23.37 points respectively.

**Solver sensitivity.** Of 960 runs across 40 designs, 931 reached the 1,500-iteration limit. The fixed-60 baseline beat the free baseline on training for 5219 EV−2 and 8547 EV0. Against the lower training loss of the two baselines on each grade, the recommended bends still improved holdout loss by 4.31%. Against the free baseline, leaving out one start at a time gave gains of 5.17% to 9.81%. Excluding exact black gave a 5.07% gain. All Toning screens passed. These estimates describe the eight grades used to choose the design.

### Three anchors below white

Compare three placements of an additional anchor with the original two-anchor mapping, the shared half-stop pair and the previous two-bend winner. Each fit uses the eight-grade shadow chart dataset and the same photographic weights as the preceding study. All designs keep H–K, Transition editing, Shadow Contrast, Remap Fit in [−2, 4], Toning after Merged Black Level and the temporary Shadow Slope Transition fit variable. The 203-nit white and 1,000-nit peak stay at their original nominal locations.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:three-anchor-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/three-anchors
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:three_anchor_tests \
  //libraries/perceptual-grade-lut-fit:three_anchor_selection_tests \
  //libraries/perceptual-grade-lut-fit:three_anchor_report_tests
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:three_anchor_study_browser_tests
```

The offline `index.html` compares nominal locations, fitted source nits, actual H–K mapping, Toning influence and start sensitivity. It links to the complete `report.json`, fitted XYZ EXRs and signed J′a′b′ residuals. The browser test depends on the full study.

| New layout | Lower Tone levels | Lower Toning levels | New sliders | XYZ / display |
| --- | ---: | ---: | --- | ---: |
| Tone only | 3 | 2 | Low midtones source nits | 61 / 68 |
| Toning only | 2 | 3 | Low midtones a and b | 62 / 69 |
| Shared | 3 | 3 | All three | 63 / 70 |

Tone uses the neutral J_A values as H–K destinations. Its source sliders start at the corresponding nits. The outer inputs retain their original domains. A third source sits between them with at least 0.1 J_A on each side. Toning interpolates four or five a/b pairs linearly by mapped |J_A|, including white and peak. It fades to neutral at black.

For each layout, learn all locations across the eight grades. The shared layout uses one triple. The other layouts learn a triple and a separate pair, so their differences also reflect placement. For each three-level Tone grid, compare Shadow Contrast at the lowest and middle landmarks. Average both positions equally during location selection and give each its own grade settings.

Placement uses only the supported training pixels after the original baseline winner’s Linear and Warp stages. Run eight location seeds for up to 350 iterations. Try neighboring ordered half stops relative to white, with up to 55 iterations to refit downstream settings. Take the best continuous and rounded grids to independent full fits with all stages unlocked. The three references and ten candidates give 13 designs, 104 grade fits and 832 solver runs.

Use four local and four wide starts with a 1,500-iteration limit per start. The original subset is rows 0, 1 and 4. Reselect by training loss against exact reset when comparing three and eight starts or omitting a single start. These comparisons hold each learned grid fixed. Report within-grade percentage changes of holdout squared ΔE with equal weight per grade. Prefer the fewest controls within 1% of the lowest eligible normalized loss, with a passing Toning screen on every grade and no grade more than 5% worse than the fresh original reference. The 63 / 70 slider budget excludes Shadow Slope Transition.

#### Three-anchor results

**Add a low-midtones a/b pair to Toning and keep two adjustable Tone sources below white.** The half-stop layout (`toning3-half`) reduced photo-weighted squared modCAM16 UCS ΔE on all eight grades against the original Shadow Contrast reference. The mean reduction was 10.97% overall, 10.76% on 5219 and 11.19% on 8547. Excluding exact black gave a 10.76% overall reduction. The new pair’s mean absolute interpolation weight was 33.91% on the holdout colors.

The shared triple with Shadow Contrast at the lowest anchor had the best normalized loss. The recommended layout was 0.22% above it with one fewer slider. The rounded shared triple had the lowest mean ΔE. Those rankings differ because the selection score averages relative changes in squared error across grades. All Toning screens passed. The continuous Toning triple exceeded the 5% regression limit on 8547 EV−2.

| Design | Shadow Contrast | XYZ / display | Mean ΔE | Holdout loss Δ | Worst grade Δ |
| --- | --- | ---: | ---: | ---: | ---: |
| Original pair | Lowest | 60 / 67 | 1.372 | 0.00% | 0.00% |
| Shared half-stop pair | Lowest | 60 / 67 | 1.320 | −4.78% | +2.19% |
| Original pair and two bends | Lowest | 62 / 69 | 1.300 | −5.61% | −2.31% |
| Tone triple | Lowest | 61 / 68 | 1.285 | −6.75% | +1.97% |
| Tone triple | Middle | 61 / 68 | 1.316 | −5.02% | +2.10% |
| Tone triple, half stops | Lowest | 61 / 68 | 1.283 | −6.61% | +2.31% |
| Tone triple, half stops | Middle | 61 / 68 | 1.303 | −5.84% | +2.37% |
| Toning triple | Lowest | 62 / 69 | 1.257 | −9.44% | +7.05% |
| **Toning triple, half stops** | **Lowest** | **62 / 69** | **1.238** | **−10.97%** | **−0.50%** |
| Shared triple | Lowest | 63 / 70 | 1.230 | −11.17% | +3.09% |
| Shared triple | Middle | 63 / 70 | 1.247 | −9.23% | +2.22% |
| Shared triple, half stops | Lowest | 63 / 70 | 1.221 | −10.67% | −1.18% |
| Shared triple, half stops | Middle | 63 / 70 | 1.248 | −8.99% | +1.43% |

**Placement.** Each row gives nominal levels below white in neutral-equivalent nits. The recommended Tone sources reset to −8 and −2.5 stops relative to 203 nits, with destinations at 11.374 and 50.990 on the H–K axis. The three lower Toning pairs reach full weight at mapped |J_A| of 17.147, 38.867 and 58.382 after Black Level. These correspond to −6.5, −3.5 and −2 stops. Since each layout learned its own locations, the comparisons include the effect of moving the existing anchors.

| Layout | Tone reset nits | Toning nits |
| --- | ---: | ---: |
| Tone triple | 0.748 / 15.623 / 36.871 | 2.777 / 43.855 |
| Tone triple, half stops | 0.561 / 12.688 / 35.886 | 3.172 / 50.750 |
| Toning triple | 0.940 / 37.530 | 2.454 / 18.408 / 48.877 |
| **Toning triple, half stops** | **0.793 / 35.886** | **2.243 / 17.943 / 50.750** |
| Shared triple | 0.670 / 17.114 / 38.555 | 0.670 / 17.114 / 38.555 |
| Shared triple, half stops | 0.561 / 17.943 / 35.886 | 0.561 / 17.943 / 35.886 |

**Keep Shadow Contrast at the lowest anchor.** Moving the tangent to the middle on identical grids increased loss in 25 of 32 comparisons. Average increases were 1.92% and 0.93% for the continuous and rounded Tone triples, and 2.19% and 1.90% for the shared triples.

**Source spacing.** The two fitted sources in the recommended layout were just 0.0027 stops apart on 8547 XYZ and 0.0064 stops apart on 8547 EV0. The best shared triple still placed all three sources within 0.053 and 0.029 stops respectively. Their mapped H–K values spanned only 0.642 and 0.499 units. A third source gave little independent control on these two grades.

#### Toning gains by grade

The recommended layout lowered loss by 6.27% against the shared half-stop pair and by 5.51% against the two bends at the same slider count. The latter comparison favored Toning on six grades. The two bends retained an advantage on 5219 EV0 and 8547 EV−2. Both loss columns compare the recommended fit with the named eight-start reference. The final columns give its new a/b settings and the freely fitted Shadow Slope Transition.

| Grade | Original ΔE | Recommended ΔE | Loss Δ vs original | Loss Δ vs bends | Low midtones a | Low midtones b | Transition J_A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5219 XYZ | 1.589 | 1.424 | −16.09% | −13.67% | +1.67 | −3.86 | 34.96 |
| 5219 + 2383 EV0 | 1.801 | 1.771 | −0.50% | +2.85% | −9.19 | +0.70 | 65.27 |
| 5219 + 2383 EV−1 | 1.807 | 1.724 | −3.88% | −1.61% | −5.72 | +4.91 | 138.86 |
| 5219 + 2383 EV−2 | 2.025 | 1.725 | −22.55% | −19.54% | −5.58 | +5.72 | 33.38 |
| 8547 XYZ | 1.100 | 0.904 | −18.30% | −11.14% | +1.90 | +0.26 | 68.37 |
| 8547 + 2383 EV0 | 0.973 | 0.834 | −14.52% | −9.75% | +2.01 | +2.97 | 4.53 |
| 8547 + 2383 EV−1 | 0.818 | 0.724 | −10.13% | −3.26% | +5.70 | +1.92 | 118.82 |
| 8547 + 2383 EV−2 | 0.861 | 0.799 | −1.82% | +12.05% | +14.22 | −0.48 | 53.64 |

**Where the gains came from.** Per 100 points of original loss, the contribution from 0 < Y < 0.05 fell from 21.98 to 16.77. The contribution from Y ≥ 1 fell from 26.56 to 25.11. Saturated blues remained difficult at 17.92 points, up from 17.74. Across all colors, J′ error fell from 25.55 to 21.42 points, chroma from 37.14 to 33.96 and hue from 37.31 to 33.65.

**Start sensitivity.** Across 104 fits, 76 training winners came from the five additional starts. Holdout loss improved in 70 fits, averaging a 3.96% reduction over all 104. The four local starts won 4, 24, 19 and 57 times respectively. No wide start won. For the recommended layout the two additional local starts won all eight fits, reducing average loss by 5.52% against its own three-start subset. Omitting one start at a time and reselecting both sides retained a 6.88% to 11.62% gain against the original.

Of 832 runs, 796 reached the 1,500-iteration limit. Even rounding differences near machine precision can coincide with different solver paths, as seen on the shared half-stop pair for 8547 EV−2. The start comparison uses matched rows from this run. These eight grades also informed the final design choice, so the estimates describe this dataset.

### Convergence benchmark for the anchor study

This opt-in experiment measures how quickly a solver reaches the reference fit. Each method fits the same eight grades with both the current rational protection curve and a free Shadow Slope Transition in [1, 100] J_A, and Smoothstep with the transition fixed at 60. The five Tone and Toning locations are the baseline locations below. Each design uses the same 16 local and 16 wide starts. Exact reset competes with all 32 starts on training loss.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:convergence-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/convergence
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:convergence_tests \
  //libraries/perceptual-grade-lut-fit:convergence_report_tests
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:convergence_study_browser_tests
```

| Method | Maximum accepted steps | Curvature |
| --- | ---: | --- |
| Projected L-BFGS reference | 1,500 | Original scalar initial inverse Hessian and 25 correction pairs |
| Sensitivity-scaled L-BFGS | 1,000 | Refresh the diagonal of the weighted Gauss–Newton matrix every 50 accepted steps, preserving valid pairs |
| Damped Gauss–Newton | 400 | Recompute the weighted residual Jacobian before each step and adjust damping from the actual and predicted loss reductions |

The curvature sample contains 1,024 distinct supported training pixels. Systematic sampling uses the photo weights on the shuffled chart. High-mass pixels enter once with their original mass. Other pixels share the remaining mass equally across draws. Every loss, gradient and acceptance decision uses the entire supported training split. The two new solvers enforce the slider box and the six ordered destination hue gaps. All three check the existing Warp certificate before evaluating a trial.

Training locks one budget per solver at the earliest recorded checkpoint where both designs meet the loss thresholds. A method with no qualifying checkpoint is shown at its cap. Replay checks all locked solutions against full-chart rendering and scores the training winners on holdout. Each design must stay within **+0.5% mean and +2% worst-grade** relative squared modCAM16 UCS ΔE on each split. Grades count equally. A candidate also needs fewer total accepted steps, finite fits and at least **1.5× speedup** over the reference across all 512 solves.

Open `index.html` offline to compare losses, box-projected gradients and solver work by grade, design and start. `report.json` includes checkpoint traces, winner settings, timing and per-grade changes. `choice.json` records the fastest passing solver and budget or `null` if neither passes. The timing comparison sums individual solve wall times, including curvature and rejected steps. Worker compilation and warmup are reported separately. Each grade and design uses the same CPU partition for all three methods. Buck can reuse cached trials, so a cached build's duration does not measure solver speed.

#### Convergence results on eight grades

**Neither candidate qualified.** The 1,536 solves used 29,521 supported training colors per full gradient. Every locked solution replayed successfully and there were no nonfinite trials. The reference needed 1,173,447 full gradients and 751,816 accepted steps. All 16 reference winners reached the cap, including both Fuji 8547 EV−2 winners from wide start 26.

| Method | Step cap | Accepted steps | Full gradients | Total solver hours | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 1,500 | 751,816 | 1,173,447 | 52.49 | 1.00× |
| Scaled L-BFGS | 250 | 88,282 | 140,494 | 5.92 | 8.87× |
| Damped Gauss–Newton | 400 | 161,900 | 213,891 | 10.18 | 5.16× |

| Method | Design | Training mean | Training worst | Holdout mean | Holdout worst |
| --- | --- | ---: | ---: | ---: | ---: |
| Scaled L-BFGS | Rational, free | −0.57% | +1.91% | −0.32% | +2.27% |
| Scaled L-BFGS | Smoothstep, 60 | −1.40% | +1.59% | −1.19% | +2.78% |
| Damped Gauss–Newton | Rational, free | +0.81% | +6.30% | +1.40% | +6.69% |
| Damped Gauss–Newton | Smoothstep, 60 | −1.17% | +7.94% | −0.71% | +9.26% |

Scaled L-BFGS first passed training at 250 steps. On holdout, Fuji 8547 + 2383 EV0 exceeded the limit with the rational curve and Fuji 8547 XYZ exceeded it with Smoothstep. The speedup includes 276 starts that stopped early without finding a descent step, 209 of them wide. All 16 winning starts reached 250 steps. The ordered gap projection reduced certificate refusals from 4,636,093 to zero. Damped Gauss–Newton missed the training limit at every checkpoint.

The 400-step scaled L-BFGS checkpoint showed a 6.76× speedup and a worst training increase of 0.87% across the two designs. Its holdout quality remains untested. The benchmark kept the original training-selected budget for holdout scoring.

### Six shared anchors and Warp Neutral Protection

This fit-only study takes the three-Toning-pair winner below white as the baseline. Tone starts at −8 and −2.5 stops and Toning at −6.5, −3.5 and −2 stops relative to 203 nits. Shadow Contrast stays at the lower Tone destination. The previous H–K mapping, Transition editing, Merged Black Level, linear Toning after Black Level and 1,000-nit peak remain in place. The sixth constant is the Shadow Slope Transition of chroma compression, restricted to **1–100 J_A** throughout this study. The reset remains 60.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:anchor-protection-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/anchor-protection
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:protection_tests \
  //libraries/perceptual-grade-lut-fit:protection_selection_tests \
  //libraries/perceptual-grade-lut-fit:protection_report_tests
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:protection_study_browser_tests
```

Open the offline `index.html` to explore the exposure responses, fitted Tone mappings, Toning weights and frozen transition sweeps. The report links to the fitted EXRs and residual arrays. In `report.json`, `constants` records the recommendation in neutral-equivalent nits and J_A, together with the curve name and fixed transition. The browser test depends on the complete study.

#### Protection curves

Each law weights interpolated Warp Exposure in stops. Density and hue retain their normal response. Set x = C / (h × |J_A|) on the incoming Warp chart. The existing Neutral Protection slider h ranges from 0.05 to 1.00 with reset 0.25. At x = 1 each curve gives half influence. Exact neutrals receive zero, including black. Chromatic points at zero J_A receive full influence.

| Curve | Weight |
| --- | --- |
| Current rational | x² / (1 + x²) |
| Gentle rational | x^1.5 / (1 + x^1.5) |
| Steep rational | x⁴ / (1 + x⁴) |
| Gaussian | 1 − 2^(−x²) |
| Smoothstep | t²(3 − 2t), with t = clamp(x − 0.5, 0, 1) |
| Variable exponent probe | x^p / (1 + x^p), with p in [1.25, 6] and reset 2 |

#### Placement and selection

Use the same eight grades, 26-photo profile and shadow chart. Every full fit, including all reference fits, uses **scaled L-BFGS for up to 250 accepted steps** on 16 local and 16 wide starts. Update the sensitivity scaling every 50 steps using 1,024 photo-weighted training colors. Every loss and gradient uses the full supported training split. The eight-start comparison reuses rows 0–3 and 16–19 in the same run. Reselect against exact reset by training loss. All grades have equal weight in the mean percentage change of photo-weighted squared modCAM16 UCS ΔE on holdout.

This is a screening run. The convergence benchmark found two per-grade holdout regressions above 2% at this budget. Treat closely ranked results as candidates for a longer fit. The report separates starts that reached the cap from starts that could no longer find a certified descent step.

Fit each fixed curve on the baseline locations with the transition free and fixed at 60. Test the variable exponent at 60 only. For each fixed curve, cache Linear and Warp output on supported training colors from its own free winners. Jointly fit the five ordered nominal levels and a logarithmic transition with 32 placement seeds and up to 350 iterations. Each grade retains its own downstream settings. Normalize its training loss by its free winner. Try neighboring half stops and neighboring multiples of 5 J_A with up to 55 iterations to readjust downstream settings. Include the lower endpoint of 1. At the best rounded locations, sweep the transition over those simple values and additional powers of two.

Unlock all stages and refit the continuous and rounded winners, both matching free references, the rounded grid at 60 and its simple transition with the smallest worst training increase. Share duplicate fits. The frozen transition plot in the report changes only that one setting. The placement sweep readjusts the downstream settings. Only full refits enter the ranking.

Require passing Warp and Toning screens. Compare each fixed join with the free reference at exactly the same locations and curve. Allow at most 5% higher loss on any grade. Among eligible candidates prefer rounded values within 1% of the lowest normalized loss. If all fixed choices exceed the grade limit, minimize the worst increase first. The exponent probe and free references are diagnostic. Each practical design retains 62 XYZ and 69 display controls.

#### Results at 250 steps

**Shortlist Gaussian protection with Shadow Slope Transition fixed at 60 J_A.** Only the lower Tone destination moved, from −8 to −9 EV. Shadow Contrast follows it. The other Tone destination and all three Toning locations stayed at their baseline levels. The nominal values below use a 203-nit white. Each grade still fits its own Tone input nits.

| Stage | Stops from white | Neutral nits | J_A |
| --- | --- | --- | --- |
| Tone | −9, −2.5 | 0.3965, 35.8857 | 8.649, 50.990 |
| Toning | −6.5, −3.5, −2 | 2.2429, 17.9428, 50.7500 | 17.147, 38.867, 58.382 |

The 37 distinct designs produced 296 grade winners from 9,472 starts. All winners passed both screens. Of 21 fixed designs, 19 met the 5% per-grade limit and 11 were within 1% of the best eligible score. The table compares photo-weighted mean squared modCAM16 UCS ΔE on holdout against the current rational curve at the baseline locations with a free transition. The final column isolates the cost of fixing the transition relative to the free fit at the same locations and curve.

| Curve and locations | Transition J_A | Mean ΔE | Loss change | 5219 | 8547 | Worst cost vs free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current rational, baseline | Free | 1.222 | 0.00% | 0.00% | 0.00% | — |
| Gaussian, rounded | Free | 1.207 | −0.86% | −0.50% | −1.22% | — |
| **Gaussian, rounded** | **60** | **1.209** | **−0.75%** | **−0.23%** | **−1.26%** | **+0.55%** |
| Steep rational, continuous | 60.74 | 1.215 | −0.24% | −1.28% | +0.79% | +1.27% |
| Smoothstep, continuous | 66.60 | 1.217 | −0.18% | −0.32% | −0.05% | +0.89% |
| Current rational, rounded | 60 | 1.216 | −0.01% | −0.01% | −0.01% | +0.72% |
| Gentle rational, continuous | 62.12 | 1.218 | +0.31% | −0.07% | +0.70% | +4.88% |

**What changed the score?** With Gaussian and 60 J_A held fixed, moving the lower Tone destination from −8 to −9 EV reduced loss on all eight grades, averaging −1.01%. At −8 EV and 60 J_A, changing only the curve from current rational to Gaussian increased loss by 0.12% and helped two grades. Fitting the exponent instead increased loss by 0.44% against the same rational reference. The search chose −8.5 EV for the rounded current rational curve. A direct Gaussian versus current rational comparison at −9 EV and 60 J_A remains the most useful follow-up.

#### Gaussian at −9 EV and 60 J_A by grade

The free transition ranged from 1.02 to 74.46 J_A. Fixing it at 60 increased loss by 0.12% on average and at most 0.55%. The training sweep also suggested 70, which exceeded the limit on 8547 XYZ after full refitting (+5.007%). Neutral Protection h remains adjustable.

| Grade | Mean ΔE | P95 ΔE | Loss vs baseline | Loss vs Gaussian at −8 EV, 60 | Free J_A | Loss vs free | h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5219 XYZ | 1.414 | 3.447 | −0.05% | −0.19% | 1.02 | +0.55% | 0.153 |
| 5219 + 2383 EV0 | 1.724 | 4.202 | −1.16% | −1.25% | 64.29 | −0.35% | 0.482 |
| 5219 + 2383 EV−1 | 1.682 | 4.749 | +0.27% | −0.92% | 74.46 | +0.39% | 0.244 |
| 5219 + 2383 EV−2 | 1.726 | 4.019 | +0.01% | −0.13% | 33.34 | +0.50% | 0.344 |
| 8547 XYZ | 0.876 | 2.579 | −3.12% | −0.77% | 1.28 | −0.23% | 0.113 |
| 8547 + 2383 EV0 | 0.805 | 2.142 | −0.99% | −0.78% | 1.95 | −0.20% | 0.114 |
| 8547 + 2383 EV−1 | 0.702 | 1.990 | +0.67% | −1.50% | 24.03 | +0.49% | 0.169 |
| 8547 + 2383 EV−2 | 0.738 | 1.919 | −1.59% | −2.59% | 3.88 | −0.20% | 0.055 |

Per 100 points of baseline loss, the contribution from 0 < Y < 0.05 fell from 17.68 to 16.69. The contribution from Y ≥ 1 rose from 29.42 to 29.58. Excluding exact black still gave a 0.71% overall reduction.

**Start sensitivity.** Moving from the matched eight-start subset to 32 starts improved 214 of 296 holdout scores and reduced loss by 3.02% on average. Local starts won 295 times and wide start 18 won once. The recommended design gained 1.69% over its own eight-start subset. Omitting one start at a time and reselecting both sides gave changes from −1.37% to +0.03% against the baseline.

Of the 9,472 starts, 4,351 reached the cap, 5,093 stalled without finding a certified descent step and 28 met a stopping tolerance. There were no nonfinite trials. Of 296 winners, 287 reached the cap, including all eight winners for the recommendation. The other nine stalled. Small gaps and occasional wins over a matching free fit can reflect incomplete optimization. The same eight grades informed this shortlist and its scores.

### Rational Warp anchor refinement

This fit-only follow-up keeps rational Neutral Protection with exponent 2 and an adjustable half-influence setting. Shadow Contrast follows the lower Tone destination. The two Tone and three Toning locations are shared by the eight grades. Tone still uses H–K brightness and allows each grade to fit its own source nits. Linear Toning follows Merged Black Level.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:anchor-refinement-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/anchor-refinement
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:refinement_selection_tests \
  //libraries/perceptual-grade-lut-fit:refinement_report_tests \
  //libraries/perceptual-grade-lut-fit:refinement_study_browser_tests
```

1. Fit the original layout at 60 J_A with the new budget. Tone uses −8 and −2.5 EV and Toning uses −6.5, −3.5 and −2 EV relative to 203-nit white.
2. Freeze Linear and Warp at each grade’s training winner. At **55, 60 and 65 J_A** separately, optimize the five continuous locations together with independent downstream settings for each grade. Each transition uses the same 64 seeds and up to 600 L-BFGS-B iterations per seed. Minimize the equal-grade mean of training loss divided by each grade’s reference loss.
3. Round the best locations once to the nearest legal half stops by squared distance in EV, keeping both sets strictly ordered. Unlock every stage for each rounded layout. Reuse the reference fit if the same layout returns at 60 J_A.
4. For each full fit use **64 starts and at most 600 accepted steps** of sensitivity-scaled L-BFGS. Starts 0–15 are local, 16–31 wide and 32–63 additional local draws. Every grade competes against exact reset on training loss. The 32-start comparison reselects from the first 32 starts at this same budget.
5. Rank all full fits, including the reference, by the equal-grade mean percentage change in photo-weighted squared modCAM16 UCS ΔE on holdout. Recommend the lowest mean among designs passing the Warp and Toning screens. Flag any grade regressing by more than 5% and list eligible designs within 1% of the best normalized loss.

Open `index.html` offline for the placements, fitted curves, per-grade errors, start comparisons, EXRs and residuals. The transition slider holds all other settings fixed. Only a comparison of independently fitted designs at identical Tone and Toning locations isolates the effect of changing the transition after refitting. The `placements` and `constants` entries in `report.json` give the levels in EV, neutral nits and J_A.

#### Rational refinement results

**Use 65 J_A for Shadow Slope Transition and move the lowest Tone destination from −8 to −9 EV.** All three continuous searches rounded to the same five levels. The other four levels stayed at their original half stops. Keep rational Neutral Protection and attach Shadow Contrast to the −9 EV destination.

| Stage | Stops from 203 nits | Neutral nits | J_A |
| --- | --- | --- | --- |
| Tone | −9, −2.5 | 0.3965, 35.8857 | 8.649, 50.990 |
| Toning | −6.5, −3.5, −2 | 2.2429, 17.9428, 50.7500 | 17.147, 38.867, 58.382 |

The continuous placement that started at the original locations won at all three transitions. All 192 placements reached their iteration limit. The lowest Tone destination landed close to the −8.75 EV rounding boundary. This study evaluated the nearest half stop at each transition.

| Fixed transition J_A | Continuous Tone EV | Continuous Toning EV | Training loss change with Linear and Warp frozen |
| ---: | --- | --- | ---: |
| 55 | −8.799, −2.453 | −6.447, −3.572, −2.077 | −0.592% |
| 60 | −8.768, −2.456 | −6.450, −3.573, −2.075 | −0.787% |
| 65 | −8.788, −2.451 | −6.453, −3.575, −2.077 | −0.779% |

All 32 grade winners passed both screens. Each row below uses independent full fits. Loss changes are relative to the original −8 EV, 60 J_A layout at the same budget. The last column uses the first 32 starts for both sides.

| Lowest Tone EV | Transition J_A | Mean ΔE | Holdout loss | 5219 | 8547 | Worst grade | Holdout loss with 32 starts |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| −8 | 60 | 1.2166 | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% |
| −9 | 55 | 1.2069 | −0.529% | −0.049% | −1.010% | +0.417% | −0.559% |
| −9 | 60 | 1.2034 | −0.597% | −0.260% | −0.933% | +0.094% | −0.620% |
| **−9** | **65** | **1.2051** | **−1.130%** | **−0.436%** | **−1.824%** | **+0.319%** | **−1.354%** |

Moving the lowest Tone anchor at 60 J_A reduced average loss by 0.597%. Raising the transition from 60 to 65 at −9 EV reduced it by a further 0.539% against the −9 EV, 60 J_A fit, with six of eight grades improving. All three refined layouts placed within 1% of the best normalized loss. The 60 J_A design had the lowest mean unsquared ΔE and smallest worst regression. The selection metric gives 65 J_A the lead because it measures each grade’s relative change in photo-weighted squared error.

| Grade | Reference mean ΔE | Recommended mean ΔE | P95 ΔE | Loss vs reference | Loss vs −9 EV, 60 J_A |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5219 XYZ | 1.4227 | 1.4108 | 3.405 | −0.270% | +0.018% |
| 5219 + 2383 EV0 | 1.6962 | 1.7173 | 4.133 | −1.131% | −0.222% |
| 5219 + 2383 EV−1 | 1.6889 | 1.6820 | 4.638 | −0.660% | −0.727% |
| 5219 + 2383 EV−2 | 1.7388 | 1.7328 | 4.064 | +0.319% | +0.225% |
| 8547 XYZ | 0.9026 | 0.8613 | 2.498 | −3.130% | −1.254% |
| 8547 + 2383 EV0 | 0.8235 | 0.8065 | 2.184 | −0.675% | −0.266% |
| 8547 + 2383 EV−1 | 0.7141 | 0.7006 | 1.976 | −0.601% | −0.016% |
| 8547 + 2383 EV−2 | 0.7457 | 0.7292 | 1.880 | −2.891% | −2.070% |

**Sensitivity to starting points.** The added local starts won 13 of 32 fits and lowered average holdout loss by 0.199% across all four designs. The ranking stayed the same with 32 starts. Removing one matched start at a time kept 65 J_A in first place across all 64 omissions, with gains of 0.811% to 1.393% over the reference.

Of 2,048 starts, 806 reached 600 steps, 916 stalled and 326 met a tolerance. No trial produced a nonfinite value. Among the 32 winners, 22 reached the cap, nine met a tolerance and one stalled. The stalled winner was 8547 + 2383 EV−2 at 65 J_A. The eight grades also informed the layout choice, so the scores describe these data.

### Continuous Shadow Slope Transition

This fit-only study fixes the five shared anchors above. Tone uses −9 and −2.5 EV from 203 nits, with Shadow Contrast at −9 EV. Toning uses −6.5, −3.5 and −2 EV after Merged Black Level. H–K Tone, Transition editing and rational Warp Neutral Protection with adjustable half-influence stay in place.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:anchor-slope-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/anchor-slope
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:slope_tests \
  //libraries/perceptual-grade-lut-fit:slope_selection_tests \
  //libraries/perceptual-grade-lut-fit:slope_report_tests \
  //libraries/perceptual-grade-lut-fit:slope_study_browser_tests
```

Let `j = |J_A|`, `A` be the transition and `s` be Compression Slope. As the shoulder changes chroma `C`, preserve `F(j) − s C`. Below the join, `F(j) = j − b (A − j)² / j`. At and above the join, `F(j) = j`. The value and first derivative agree at the join. Lightness keeps its sign and the zero plane stays at zero.

| Shadow protection | b | Local slope at A / 2 | Square roots per direction for the two axis solves |
| --- | ---: | ---: | ---: |
| Gentle | 0.5 | 40.0% | 2 |
| Current | 1 | 25.0% | 1 |
| Strong | 2 | 14.3% | 2 |

Below the join the local fraction of the slider slope is `1 / (1 + b ((A/j)² − 1))`. Both directions solve `F(j) − r j = P` twice. At the knee, use `r = s × decoded knee`. After the chroma change, use `r = 0`. The upper branch uses `P / (1 − r)` for `P ≥ (1 − r) A`. The lower branch uses `2 b A² / (2 b A − P + sqrt(P² + 4 b A ((1 − r) A − P)))`. The current law keeps its cheaper reciprocal inverse for the second solve. Counts describe the arithmetic, without inferring a runtime difference.

1. Fit the current law at **65 J_A** on all eight grades with the same photo weights and solver budget as the preceding study. Keep the training winners’ Linear and Warp outputs fixed for placement.
2. Optimize one log coordinate from 1 to 100 J_A shared by all grades, with independent downstream settings for each grade. Each law uses the same 64 deterministic seeds and up to 600 L-BFGS-B iterations per seed. Minimize the mean ratio to each grade’s reference training loss.
3. Round each winning transition once to the nearest 5 J_A, clamped to 5–100. Refit all stages at each distinct rounded law. Identical laws reuse the reference. Each grade gets 48 local and 16 wide starts with up to 600 accepted scaled L-BFGS steps. Exact reset also competes on training.
4. Rank by equal-grade mean relative photo-weighted squared modCAM16 UCS ΔE on holdout. Require the Warp and Toning screens and a forward/inverse shoulder round trip on every chart row plus 171 synthetic signed samples per winner. Each component must recover to within `1e−8 × (1 + |input|)`. Prefer the best current-law fit when its normalized loss is within 1% of the lowest eligible loss.

Open `index.html` offline for the slope response, grade errors, winning settings, 32 versus 64 starts and termination counts. Each winner links to its fitted EXR and residual array. The complete `report.json` includes every training placement and the selected constants.

#### Shadow slope results

All 192 training placements reached 600 iterations. The table lists the lowest training loss found for each shape with Linear and Warp frozen. The rounded current law matches the 65 J_A reference, leaving three distinct laws for the full comparison.

| Shadow protection | Winning seed | Continuous A | Rounded A | Training loss vs 65 J_A | Seeds at winning tick |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gentle | 41 | 76.977 | 75 | −0.0599% | 53 / 64 |
| Current | 62 | 66.773 | 65 | −0.0154% | 53 / 64 |
| Strong | 55 | 60.830 | 60 | +0.2599% | 53 / 64 |

Starting once at 65 J_A produced 76.882, 66.881 and 60.776 respectively. These round to the same ticks as the best of 64. In this one-dimensional placement search the extra seeds improved the normalized training loss by less than 0.003 percentage points for each law. The independent full fits still use all 64 starts per grade.

**Keep the current reciprocal curve and set the shared transition to 65 J_A.** It had the lowest holdout loss and the lowest arithmetic cost. The 1% preference rule did not affect the choice. The 26-photo profile supported 29,521 training and 29,530 holdout colors per grade. Each change below compares full fits against the current shape at 65 J_A. The last column reselects both sides using their first 32 starts and reset.

| Shadow protection | A | Mean ΔE | Fit loss | Holdout loss | 5219 holdout | 8547 holdout | Holdout with 32 starts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Current** | **65** | **1.20505** | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% |
| Gentle | 75 | 1.20665 | +0.389% | +0.501% | −0.181% | +1.183% | +0.599% |
| Strong | 60 | 1.21137 | +0.556% | +0.596% | +0.383% | +0.809% | +0.970% |

Gentle had a slight training advantage during continuous placement. After rounding and full refitting it improved three Kodak grades and lost ground on every Fuji grade. Strong improved only Kodak EV0. The largest regressions for both alternatives were on Fuji EV−2. The comparison measures each shape at its own rounded transition, so it combines the effects of shape and location.

| Grade | Current mean ΔE | Current P95 ΔE | Current Compression Slope | Gentle loss vs current | Strong loss vs current |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5219 XYZ | 1.4108 | 3.405 | −0.7697 | −0.017% | +0.029% |
| 5219 + 2383 EV0 | 1.7173 | 4.133 | +0.2034 | +0.138% | −0.132% |
| 5219 + 2383 EV−1 | 1.6820 | 4.638 | +0.2937 | −0.439% | +0.572% |
| 5219 + 2383 EV−2 | 1.7328 | 4.064 | +0.4624 | −0.408% | +1.063% |
| 8547 XYZ | 0.8613 | 2.498 | +0.3418 | +1.250% | +0.948% |
| 8547 + 2383 EV0 | 0.8065 | 2.184 | +0.7851 | +0.976% | +0.053% |
| 8547 + 2383 EV−1 | 0.7005 | 1.983 | +0.1457 | +0.171% | +0.003% |
| 8547 + 2383 EV−2 | 0.7292 | 1.880 | +0.4872 | +2.336% | +2.232% |

The fresh reference reproduced the preceding study’s eight winning start IDs. Fuji EV−1 had a 0.00031% lower training loss. The other seven matched to floating-point precision. The extra 32 local starts won 14 of 24 full fits. Removing any single matched start kept Current in first place. Gentle’s holdout gap ranged from +0.174% to +0.620% and Strong’s from +0.269% to +0.660%.

All 24 winners passed the Warp, Toning and inverse checks. The largest normalized round-trip error over 1,576,968 chart and synthetic samples was 3.68 × 10⁻¹³ or smaller. Of 1,536 full starts, 635 reached the iteration limit, 676 stalled without a certified descent step and 225 met a stopping tolerance. There were no nonfinite trials. Of the 24 winners, 14 reached the limit, two stalled and eight met a tolerance. The differences are small and the same eight grades informed the design choice.

### Appearance and Color Follows Contrast

This fit-only screen asks whether a simpler saturation adjustment can replace Contrast and Pivot, whether the current response or its range limits the fit, and how much color should follow local Tone contrast. The baseline keeps the five settled anchors, Shadow Contrast at −9 EV, rational Warp Neutral Protection with adjustable half-influence, H–K Tone, Toning after Merged Black Level and the current reciprocal shadow transition at **65 J_A**. Compression Slope stays adjustable throughout.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:appearance-follow-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/appearance-follow
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:appearance_follow_tests \
  //libraries/perceptual-grade-lut-fit:appearance_follow_selection_tests \
  //libraries/perceptual-grade-lut-fit:appearance_follow_report_tests \
  //libraries/perceptual-grade-lut-fit:appearance_follow_study_browser_tests
```

#### Responses

Appearance first scales the opponent radius `C` at fixed lightness. Let `P` be `|J_A|` times the decoded Saturation Pivot, `a` Saturation Contrast and `q` Compression Strength. The shoulder changes excess chroma `x` measured from the knee intersection on the same slope path. The intersection’s unsigned lightness `j₀` is invariant along that path, so forward and inverse use the same scale. All new gain sliders span ±2 stops.

| Appearance | Sliders | Change from current |
| --- | ---: | --- |
| Current | 5 | Contrast and Pivot, then Strength, Knee and Slope with compressed excess `x / (1 + q x / 100)` |
| Contrast to 8 | 5 | Raise the contrast ceiling from 4 to 8 |
| Strength to 8 | 5 | Raise the strength ceiling from 4 to 8 |
| Smooth contrast | 5 | Map `C` to `C (P + a C) / (a P + C)` |
| Muted and vivid | 5 | Replace Contrast and Pivot with two gains `L` and `H`. Map `C` to `C (L P + H C) / (P + C)` at compressed pivot 0.5 |
| Algebraic shoulder | 5 | Map excess to `x / sqrt(1 + (q x / 100)²)`. Fit `q²` in [0, 16] so the derivative at reset is usable |
| Scaled shoulder | 5 | Replace 100 in the rational shoulder by `50 + j₀ / 2` |
| Shared pivot and knee | 4 | One compressed saturation position for both |
| Gain with knee | 4 | Replace Contrast and Pivot with uniform Saturation Gain |
| Gain from zero | 3 | Use uniform Saturation Gain and start compression at zero |

Color Follows Contrast acts immediately after Tone. Let `e` be Tone’s local logarithmic slope in H–K brightness and `t = (e − 1) / (e + 1)`. Follow multiplies the opponent pair by a gain and restores the original H–K brightness on the new ray. The current gain is `2^(k t)` with amount `k` in [−1, 1]. The alternatives extend that amount to ±2, replace `e` by `e²`, or use `(1 + r t) / (1 − r t)` with `r = (2^k − 1) / (2^k + 1)`. A diagnostic gives compression and expansion separate amounts, switching at `e = 1`.

#### Quick screen protocol

1. Refit all stages of each design on all eight shadow-chart grades. Use four local and four wide matched Sobol starts and up to 250 accepted scaled L-BFGS steps per start. Extended ranges keep the same physical initial values. Each grade’s minimum photo-weighted training loss wins, with exact reset also competing.
2. Pair all ten Appearance choices with current Follow. Pair current Appearance with the four other Follow responses. Using training data alone, average each loss divided by that grade’s freshly fitted current loss. Pick the lowest alternative in each Appearance slider count and the two best alternative single-slider Follow responses. Refit all six crosses from the original starts.
3. Rank the 20 designs by the equal-grade mean relative holdout loss, using squared modCAM16 UCS ΔE. Exclude the split diagnostic, any regression over 5% on one grade, and any failed Warp, Toning or inverse screen from the recommendation. Among eligible designs within 1% of the lowest eligible normalized loss, prefer fewer sliders, then lower loss.
4. Screen Follow at the measured contrast and the whole Appearance stage at the post-Toning colors. Require each component to round-trip within `1e−8 × (1 + |input|)` over the full chart and 171 signed probes per winner. These finite checks cover the two responses individually. They give no guarantee for the inverse of the full grade.

Open `index.html` offline to compare the fitted curves with the fresh baseline by grade and input lightness. The report includes per-grade errors, source groups, settings and bounds, local slider overlap, matched starts, solver stops, fitted XYZ EXRs and residual arrays. `report.json` also records the training selection. The stability check omits one matched start at a time and reselects both training winners with the shortlist fixed.

#### Appearance and Follow results

**The quick screen favors raising Compression Strength’s maximum from 4 to 8 and using squared local contrast in Color Follows Contrast.** Keep the five Appearance sliders and one Follow slider. This was both the lowest normalized holdout loss and the recommendation. Replace the Follow exponent’s contrast factor by `(e² − 1) / (e² + 1)` and retain the amount range [−1, 1]. This doubles the response slope near `e = 1` while preserving the two limiting gains and unity at `e = 1`.

The 26-photo profile supported 29,521 training and 29,530 holdout colors per grade. Training selected Strength to 8, Shared pivot and knee, and Gain from zero for the six crosses with ±2 and Squared contrast Follow. Each percentage compares against the fresh eight-start current fit. The two stock columns and worst grade use holdout loss. Display fits add seven sliders to the XYZ count.

| Appearance | Follow | XYZ | Mean ΔE | Fit loss | Holdout loss | 5219 | 8547 | Worst grade |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Strength to 8** | **Squared contrast** | **62** | **1.22876** | **−3.493%** | **−3.714%** | **−2.953%** | **−4.475%** | **−0.097%** |
| Current | Split diagnostic | 63 | 1.22585 | −3.669% | −3.392% | −5.299% | −1.484% | −0.057% |
| Strength to 8 | ±2 | 62 | 1.23178 | −3.406% | −3.295% | −2.835% | −3.755% | +0.018% |
| Current | Squared contrast | 62 | 1.23096 | −3.029% | −3.201% | −2.830% | −3.573% | −0.097% |
| Current | ±2 | 62 | 1.23539 | −3.163% | −3.000% | −3.026% | −2.974% | +0.018% |
| Strength to 8 | Current | 62 | 1.23626 | −2.094% | −2.075% | −2.896% | −1.253% | +0.120% |
| Scaled shoulder | Current | 62 | 1.24674 | −1.367% | −1.281% | −1.238% | −1.323% | +3.201% |
| Contrast to 8 | Current | 62 | 1.25378 | −0.126% | −0.125% | −0.691% | +0.441% | +1.669% |
| Current | Current | 62 | 1.25409 | 0.000% | 0.000% | 0.000% | 0.000% | 0.000% |
| Smooth contrast | Current | 62 | 1.26716 | +0.580% | +0.531% | −0.443% | +1.505% | +4.072% |
| Muted and vivid | Current | 62 | 1.26549 | +0.573% | +0.923% | +1.832% | +0.014% | +5.822% |
| Algebraic shoulder | Current | 62 | 1.26439 | +0.966% | +1.248% | +2.632% | −0.136% | +16.508% |
| Current | Rational | 62 | 1.26090 | +1.336% | +1.509% | −0.700% | +3.717% | +13.344% |
| Shared pivot and knee | ±2 | 61 | 1.28593 | +2.051% | +2.717% | +4.437% | +0.997% | +14.612% |
| Shared pivot and knee | Current | 61 | 1.26815 | +3.328% | +3.866% | +5.521% | +2.210% | +17.451% |
| Shared pivot and knee | Squared contrast | 61 | 1.28848 | +3.096% | +3.931% | +4.294% | +3.569% | +18.621% |
| Gain with knee | Current | 61 | 1.29609 | +6.997% | +7.502% | +10.931% | +4.073% | +20.872% |
| Gain from zero | Current | 60 | 1.29298 | +8.217% | +8.686% | +9.578% | +7.794% | +20.824% |
| Gain from zero | Squared contrast | 60 | 1.28868 | +8.118% | +8.812% | +11.038% | +6.585% | +19.383% |
| Gain from zero | ±2 | 60 | 1.30003 | +8.255% | +8.848% | +10.707% | +6.989% | +21.538% |

**Follow accounts for most of the gain.** Alone, squared contrast improved holdout loss on all eight grades and won 37 of 64 matched starts. Extending the amount to ±2 came close, with four fitted amounts above +1. Both these alternatives, with either strength ceiling, fell within 1% of the best eligible normalized score. The split diagnostic had the lowest arithmetic mean ΔE. Its gain was concentrated on Kodak, particularly EV−2, where compression fitted +0.631 and expansion −1.000. It ranked second on the specified relative squared loss.

**All seven smaller designs exceeded the 5% limit on at least one grade.** The strongest tied Pivot and Knee and used ±2 Follow. It lost 2.72% overall and up to 14.61% on one grade. The winning five-control design used very different positions on Kodak EV0, with Pivot 0.723 and Knee 0.000, and Fuji XYZ, with Pivot 0.042 and Knee 0.584. Across its eight fits the other Appearance controls could reproduce a median 82% of a small Strength edit and 86% of a Knee edit locally, but only 22% of a Slope edit and 6% of a Follow edit. Local overlap alone is a poor reason to remove a slider.

| Grade | Current mean ΔE | Winner mean ΔE | Current P95 | Winner P95 | Holdout loss | Winner Strength | Winner Follow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5219 XYZ | 1.4180 | 1.4142 | 3.496 | 3.431 | −0.554% | 1.373 | 0.594 |
| 5219 + 2383 EV0 | 1.7311 | 1.7314 | 4.187 | 4.280 | −0.097% | 1.442 | 0.390 |
| 5219 + 2383 EV−1 | 1.8493 | 1.8424 | 4.468 | 4.458 | −0.692% | 1.518 | 0.204 |
| 5219 + 2383 EV−2 | 1.8243 | 1.7265 | 4.236 | 4.096 | −10.467% | 1.196 | −0.131 |
| 8547 XYZ | 0.9384 | 0.8723 | 2.645 | 2.611 | −5.144% | 6.950 | 0.751 |
| 8547 + 2383 EV0 | 0.8189 | 0.8018 | 2.362 | 2.371 | −7.552% | 4.236 | 0.763 |
| 8547 + 2383 EV−1 | 0.6999 | 0.6961 | 2.011 | 1.870 | −3.046% | 6.587 | 0.711 |
| 8547 + 2383 EV−2 | 0.7529 | 0.7456 | 1.986 | 1.936 | −2.156% | 8.000 | −0.268 |

With squared contrast already enabled, raising the strength ceiling lowered holdout loss by another 0.536% on average relative to that fit. All four Fuji winners used Strength above 4 and Fuji EV−2 reached 8. The three Fuji display grades improved by 2.09%, 1.25% and 0.69% respectively, while Fuji XYZ lost 0.28%. Kodak EV−2 also improved despite its modest Strength, showing that the optimizer’s path matters. Across both stocks, mean grade P95 fell from 3.174 to 3.132, with small increases at EV0 on both stocks.

On a scale where baseline holdout loss totals 100, the lightness, chroma and hue contributions changed from 24.93, 37.40 and 37.67 to 23.84, 36.94 and 35.51. Saturated blues (240–300°, S ≥ 0.5) fell from 20.25 to 18.84 and highlights (Y ≥ 1) from 29.80 to 28.35. These source groups overlap. The change includes reoptimization of every stage.

All 160 winners passed Warp, Toning and both round-trip screens. Maximum normalized recovery errors were 6.08 × 10⁻¹² for Appearance and 1.10 × 10⁻¹⁵ for Follow or smaller. Of 1,280 starts, 621 reached the cap, 654 stalled without a certified descent step and five met a stopping tolerance. No trial was nonfinite. Of the 160 winners, 149 reached the cap and 11 stalled. Omitting any one matched start kept the recommended design ahead of current by 0.47–4.60%, but it placed first overall in only four of eight omissions. The split diagnostic won three omissions and ±2 Follow with current Appearance won one. This is a provisional ranking at 250 steps. It gives no comparison at the previous 64-start, 600-step budget.

### Warp hue anchor placement

The new fit baseline uses **Squared Follow** with gain `2^(k (e² − 1) / (e² + 1))`, amount `k` in [−1, 1] and Compression Strength up to 8. Keep H–K Tone, the settled Tone and Toning locations, Toning after Merged Black Level, rational Neutral Protection and the reciprocal shoulder at 65 J_A.

This study tests whether some parts of the hue circle need more control points than others. All eight grades share six fixed **input** hues, measured in modCAM16 after Linear and before Warp. Each grade gets its own Exposure, Density and Hue at Red, Yellow, Green, Cyan, Blue and Magenta. Each halfway point still has Midpoint Hue and Midpoint Density, identified by its neighbors, including Magenta–Red across the wrap. There are 62 adjustable settings in XYZ and 69 with ACES output. The six input locations add no sliders.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:hue-anchor-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/hue-anchor
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:hue_anchor_tests \
  //libraries/perceptual-grade-lut-fit:hue_anchor_selection_tests \
  //libraries/perceptual-grade-lut-fit:hue_anchor_report_tests \
  //libraries/perceptual-grade-lut-fit:hue_anchor_study_browser_tests
```

#### Layouts and selection

| Starting layout | Red | Yellow | Green | Cyan | Blue | Magenta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 30° | 90° | 150° | 210° | 270° | 330° |
| Blue focus | 32° | 92° | 152° | 232° | 272° | 312° |
| Warm focus | 48° | 88° | 128° | 208° | 268° | 328° |

1. Fit these three layouts and twelve uniform rotations with Red at 8°, 12°, …, 52°. Use the 26-photo weights on all eight shadow charts. For each layout and grade, run four local and four wide matched Sobol starts with up to 250 accepted scaled L-BFGS steps each. Exact reset also competes for the lowest training loss. If a draw could reverse the order of anchors 30° apart, contract the initial rotations about their mean equally for every layout. This gives a fresh matched reference for the study.
2. Start continuous placement from the three layouts above and the five best uniform rotations on training. Freeze only the winning Linear transform for each grade and seed. Optimize the six shared input angles together with each grade’s Warp and downstream settings for up to 250 L-BFGS-B iterations. Minimize the mean of the eight training losses divided by their corresponding original-layout losses.
3. Allow each named primary to move up to 25° from its original position with a minimum circular separation of 30°. Use the actual input arc width for Exposure, Density, hue interpolation and the local ratio of output to input degrees. Constrain the six positive destination gaps to sum to one turn. Choose up to three distinct new uneven layouts by training score. **Retain the continuous angles at full precision** and independently refit all stages from the same eight starts.
4. Rank by equal-grade mean relative holdout loss, using photo-weighted squared modCAM16 UCS ΔE. A regression over 5% on any grade or a failed numerical screen excludes a layout. Within 1% of the best eligible normalized loss, prefer Original, then the lowest-loss eligible uniform rotation. Otherwise choose the best eligible uneven layout.

Each winning Warp must preserve order and make one turn. Replay measures the rate on a 0.05° mesh and checks the named destinations at the knots. It also runs the preceding Toning and Appearance and Follow screens. The stability comparison omits one matched start at a time, reselecting each training winner with the layouts held fixed.

Open `index.html` offline to overlay two layouts, inspect a grade’s Warp maps and destinations, or compare error in fixed 15° source hue bins at compressed saturation ≥ 0.2. The tables show three decimals for angles. Hover for the full values or read `report.json`, which includes all placement results, winning settings and per-grade scores. Each winning fit links to its EXR and residual array.

#### Hue anchor results

**Keep the original six hue positions.** The +6° rotation (Red at 36°) had the lowest relative holdout loss, improving by 0.799% across all eight grades. The original was only 0.806% above that minimum and stays within the 1% preference band. The best uneven layout, Learned 2, lost 0.219% against Original and 1.027% against +6°. Its source arcs stayed close to uniform, spanning 57.24° to 62.63°. The 26-photo profile reached 29,521 training and 29,530 holdout colors per grade.

| Layout | Red | Yellow | Green | Cyan | Blue | Magenta | Arc widths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 30° | 90° | 150° | 210° | 270° | 330° | 60.00° |
| Uniform +6° | 36° | 96° | 156° | 216° | 276° | 336° | 60.00° |
| Learned 2 | 28.824° | 91.450° | 152.276° | 211.076° | 268.318° | 330.614° | 57.24–62.63° |

The full refits use the exact learned angles in `report.json`. Changes below use each grade's original loss as the reference before averaging across grades. “Worst grade” is the largest of the eight changes. “Start wins” counts matched starts with lower holdout loss out of 64. Only the first two layouts fell within the 1% band.

| Layout | Mean ΔE | Training loss | Holdout loss | vs best uniform | 5219 holdout | 8547 holdout | Worst grade | Start wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform +6° | 1.23235 | −1.082% | −0.799% | 0.000% | −0.239% | −1.359% | +1.475% | 31 |
| **Original** | **1.23356** | **0.000%** | **0.000%** | **+0.806%** | **0.000%** | **0.000%** | **0.000%** | **—** |
| Learned 2 | 1.23588 | −0.166% | +0.219% | +1.027% | +0.233% | +0.205% | +1.917% | 37 |
| Uniform +18° | 1.23268 | +0.243% | +0.394% | +1.203% | +1.324% | −0.536% | +3.497% | 40 |
| Uniform −2° | 1.23305 | −0.100% | +0.445% | +1.254% | −0.185% | +1.075% | +2.263% | 30 |
| Learned 1 | 1.23533 | +0.333% | +0.718% | +1.530% | +0.849% | +0.587% | +5.958% | 35 |
| Uniform +14° | 1.24242 | +0.640% | +0.832% | +1.644% | +1.243% | +0.421% | +2.812% | 30 |
| Uniform +2° | 1.23841 | +0.619% | +0.851% | +1.663% | +2.978% | −1.276% | +13.083% | 36 |
| Blue focus | 1.24279 | +1.032% | +1.038% | +1.852% | +2.285% | −0.209% | +7.104% | 31 |
| Uniform −18° | 1.23940 | +0.637% | +1.177% | +1.993% | +0.764% | +1.590% | +5.185% | 27 |
| Uniform +22° | 1.23958 | +1.048% | +1.222% | +2.038% | +0.817% | +1.628% | +6.338% | 37 |
| Warm focus | 1.25287 | +1.624% | +1.351% | +2.168% | +1.099% | +1.604% | +8.429% | 30 |
| Uniform −6° | 1.24305 | +0.900% | +1.522% | +2.340% | +4.252% | −1.208% | +11.241% | 30 |
| Learned 3 | 1.25364 | +1.515% | +1.712% | +2.532% | +3.501% | −0.077% | +8.599% | 37 |
| Uniform −14° | 1.24931 | +1.164% | +1.742% | +2.562% | +4.412% | −0.928% | +19.514% | 34 |
| Uniform −22° | 1.26154 | +1.793% | +1.965% | +2.787% | +5.429% | −1.498% | +17.268% | 28 |
| Uniform −10° | 1.24533 | +1.710% | +2.059% | +2.881% | +2.172% | +1.946% | +10.076% | 33 |
| Uniform +10° | 1.24989 | +2.414% | +2.649% | +3.476% | +3.023% | +2.274% | +8.992% | 30 |

The +6° rotation improved five grades. Its largest gain was −4.881% on Fuji XYZ. Its largest regression was +1.475% on Kodak EV−1. Learned 2 improved only Kodak EV0 and Fuji XYZ, with a worst regression of +1.917% on Fuji EV0. Blue focus exceeded the 5% limit on Kodak EV−1 and Warm focus exceeded it on Fuji XYZ. On the scale where original total holdout loss is 100, the saturated blue source group (240–300°, S ≥ 0.5) contributed 19.13 for Original, 19.30 for +6° and 19.68 for Learned 2. Most of the modest overall gain from +6° came from reducing lightness error.

| Grade | Original mean ΔE | +6° mean ΔE | Learned 2 mean ΔE | +6° holdout loss | Learned 2 holdout loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5219 XYZ | 1.4137 | 1.4137 | 1.4171 | +0.515% | +1.672% |
| 5219 + 2383 EV0 | 1.7777 | 1.7404 | 1.7322 | −1.738% | −2.690% |
| 5219 + 2383 EV−1 | 1.8188 | 1.8627 | 1.8282 | +1.475% | +0.075% |
| 5219 + 2383 EV−2 | 1.7431 | 1.7267 | 1.7542 | −1.209% | +1.876% |
| 8547 XYZ | 0.8700 | 0.8679 | 0.8884 | −4.881% | −1.918% |
| 8547 + 2383 EV0 | 0.8070 | 0.8093 | 0.8227 | −0.483% | +1.917% |
| 8547 + 2383 EV−1 | 0.6936 | 0.6932 | 0.6987 | −0.140% | +0.471% |
| 8547 + 2383 EV−2 | 0.7446 | 0.7447 | 0.7455 | +0.066% | +0.350% |

The three learned layouts improved the joint placement training objective. After the full refit, none improved holdout loss over Original. Learned 1 placed first during the joint search and then lost 5.958% on Kodak EV−1 in the independent refit. The table shows joint training losses with each seed's Linear transform fixed. The last column gives the name used in the full comparison.

| Placement seed | Joint training loss vs original | Iterations | Full refit |
| --- | ---: | ---: | --- |
| Original | −0.846% | 250 | Learned 2 |
| Blue focus | +0.474% | 250 | — |
| Warm focus | +0.342% | 250 | — |
| Uniform +6° | −1.410% | 250 | Learned 1 |
| Uniform −2° | −0.689% | 234 | Learned 3 |
| Uniform +18° | −0.544% | 250 | — |
| Uniform +2° | −0.220% | 250 | — |
| Uniform −18° | +0.031% | 250 | — |

All 144 winning fits passed the numerical screens. The largest normalized round-trip errors were 1.81 × 10⁻¹² for Appearance and 1.26 × 10⁻¹⁵ for Follow or smaller. Of 1,152 full starts, 549 reached the step limit and 603 stopped without a certified descent step. There were no nonfinite trials. All winners came from the four local starts and 137 reached the cap. Omitting one matched start changed the top-ranked layout in two of eight comparisons. The +6° holdout change ranged from −3.696% to +13.689% when one start was omitted. These small differences are sensitive to the search budget. The held-out colors come from the same eight grades used to learn layouts, so this does not measure transfer to other looks.

### First study controls

- **Tonal chroma** varies all four existing controls or fixes Shadow Chroma, Highlight Chroma, Tone Crossover and Width at their defaults. Saturation Contrast and Pivot always remain adjustable.
- **Shadow lightness** leaves Tone unchanged, applies Toe Lift, or applies Black Level. Both lifts modify signed J_A after Tone and before Adaptance while preserving the opponent pair. Let M be the 18% gray target in J_A units and x = min(|J_A|/M, 1). Toe Lift adds `sign(J_A) × L × f(x)` with `f = 8x(1−2x)` through x = ⅓ and `2(1−x)²` thereafter. Black Level adds `B × f(x)` with `f = 1−2x²` through x = ½ and the same upper tail. L ranges from 0 to 0.25M and B from 0 to 0.45M. Each defaults to zero.
- **Chroma Retention** is fixed at zero or adjustable from 0 to 1. For excess chroma e above the existing shoulder intersection and strength q, the new excess is `r e + (1−r) e/(1+q e/100)`. Compression Slope follows the actual amount removed. At r = 1 the shoulder leaves chroma and lightness unchanged.

The revised chart uses the same 26 photographs and weighting recipe. Only profile regeneration needs the private photographs.

```sh
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:weights-shadow-chart[profile]' \
  --out libraries/perceptual-grade-lut-fit/shadow_chart_photo_weights.npz
buck2 test --remote-only //libraries/grading-image-study:cube_chart_tests \
  //libraries/perceptual-grade-lut-fit:control_study_tests
```

### Initial 5219 results on the shadow chart

The table compares the current controls with one added Black Level control. Each entry uses the best training start for that target. Loss is photo-weighted mean squared modCAM16 UCS ΔE on held-out colors. The last column measures mean ΔE for 0 < Y < 0.01 only.

| Target | Black Level (J_A) | Loss, current → added | Loss change | Mean ΔE | P95 ΔE | Dark mean ΔE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5219 XYZ | 11.21 | 12.429 → 5.003 | −59.7% | 2.651 → 1.841 | 5.185 → 3.937 | 3.608 → 1.573 |
| 2383 EV0 | 14.83 | 11.597 → 5.551 | −52.1% | 2.894 → 2.031 | 6.297 → 4.011 | 3.951 → 1.602 |
| 2383 EV−1 | 18.41 | 17.974 → 6.965 | −61.2% | 3.521 → 2.250 | 7.457 → 4.651 | 4.973 → 1.868 |
| 2383 EV−2 | 19.28 | 21.388 → 9.804 | −54.2% | 3.667 → 2.558 | 6.766 → 5.430 | 4.528 → 2.189 |

All four grades lift black. Black Level can move J_A at the origin, which also lets Adaptance tint that output. Toe Lift preserves the origin. Exact black has 0.49% of the photo weight and accounts for up to 26.2% of current holdout loss. Dropping that point still gives a 50.7% average reduction for Black Level. Some errors remain large on EV−2. At black, ΔE falls from 33.82 to 14.32. Above reference white (Y ≥ 1), mean ΔE rises from 3.48 to 3.90.

Black Level improved all 16 paired comparisons of training winners. Removing the four tonal chroma controls worsened all 24 comparisons. These group comparisons cannot identify the value of each individual slider. A smaller design with Black Level and the four controls fixed saves three sliders overall and still lowers mean relative loss by 45.4% against the current model. Its largest penalty against Black Level with tonal chroma is 44.7% on EV−2.

Adding Chroma Retention to Black Level and tonal chroma moves the average improvement from 56.8% to 57.0%. Excluding exact black reverses that small advantage. Across 192 paired starts with all other choices held fixed, its median relative change was −0.04%. The eight-start budget limits interpretation of small gaps. Of the 384 searches on this chart, 319 reached the 1,500-iteration cap. These four related looks only measure behavior within one family of grades.

### Optional 5219 diagnostics

The independent `audit-grades-shadow` and `audit-fits-shadow` targets describe the four 5219 grades. Neither study uses their findings to exclude samples or change the weights.

### Control alternatives

This fit-model study keeps the full nine-control Linear matrix first and Output last. The original six named Warp anchors, H–K Tone with Shadow Contrast at the lowest anchor, Squared Follow, a 65 J_A slope transition and maximum Compression Strength 8 remain fixed. The reference puts Toning after Black Level and uses seven Output controls. It is refitted on the same nine grades and masks at each comparison budget.

All Tone variants use the same H–K brightness √(J_A² + 66 C). Three isolated Warp experiments measure the effects of changing Density compensation. They are diagnostic only and cannot enter combinations or recommendations.

Use the [eight shadow grades](#shadow-lightness-and-chroma-studies) plus `grades/shadow-256/ev0-2383fix.exr`, a direct 2383fix display return without a negative stock. The two open grades compare scene-linear XYZ. The seven display comparisons use AP1 limiting and the ACES 2.0 Rec.709 BT.1886 output on the candidate. A display pixel is eligible only when all three **graded** linear Rec.709 channels are in [0, 1]. Convert the graded XYZ D65 to RGB before this test. Source XYZ may be negative or HDR. No value is clipped to pass the test. Keep the original photo weights for eligible pixels and renormalize each half independently. The two open grades retain their original photo weights.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:alternatives-coverage \
  --out libraries/perceptual-grade-lut-fit/results/control-study/alternatives-coverage
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:alternatives-study-shadow \
  --out libraries/perceptual-grade-lut-fit/results/control-study/alternatives
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:alternatives-refined \
  --out libraries/perceptual-grade-lut-fit/results/control-study/alternatives-refined
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:alt_study_browser_tests \
  //libraries/perceptual-grade-lut-fit:alt_refined_browser_tests
```

| Stage | Initial comparisons | Changes |
| --- | ---: | --- |
| Warp | 19 | Exposure interpolation and range, Density gains and midpoint influence, hue splines and derivatives, brightness compensation, shared Neutral Protection |
| Warp controls | 10 | Destination-hue lookup for Exposure, Density or both. Remove any nonempty subset of Exposure with Neutral Protection, Midpoint Hue and Midpoint Density |
| Warp interpolation | 26 | Six Exposure kernels, five primary Density kernels, four Midpoint Density weights, three interleaved Density curves and eight angular maps |
| Tone | 22 | Soft windows, exact rational and cubic interpolation, tangents, widths, slope floors, tails, peak luminance and minimum source gaps |
| Tone sources | 2 | Shift both source anchors in EV with variable spacing of 0.125–14 EV or fixed spacing of 6.5 EV |
| Black Level | 14 | Fade endpoints, join fractions, slope bounds, positive and negative branches |
| Toning | 12 | Lightness coordinates, cubic interpolation, black fades, highlight continuation, cone opponents and reduced highlight controls |
| Saturation and joint curves | 23 | Contrast laws, fixed and shared pivots, one-sided edits, global gain, two-gain alternatives, no Saturation controls and a unified curve |
| Compression | 14 | Eight alternative shoulders, three fixed knees, zero Slope, Strength only and no Compression |
| Appearance order | 1 | Apply Compression first, also covered by the order search as `WTBNCS` |
| Output | 14 | Smooth reference, coupled deficits, fixed and extended shoulders, shared thresholds and limits, three-control layouts |
| Output controls | 10 | Diagnostic hard clip and nine ACES-inspired fixed or linked layouts with zero to three controls |

The simplified Output presets adapt the ACES 1.3 reference thresholds (0.815, 0.803, 0.880) and limits (1.147, 1.264, 1.312) to AP1 with a zero floor. The original preset power is 1.2. The other trials fix power at 0.5 or 1 and test preset distances, a master distance scale, shared threshold and limit, and C/M/Y scales. The separate ACES 2.0 display transform remains the same for every display candidate.

The expanded Warp tests keep the six named primary anchors and the same slider units. Exposure can interpolate stops or the positive factor 2^EV before applying Neutral Protection. Density compares gain, reciprocal gain and log gain. Midpoint Density can act as a weighted log trim or as a knot at the geometric mean of its two neighbors times 2^trim. The latter uses the same six existing interval edits. For data-dependent cubic slopes the graph shows the response to one isolated +1 stop trim on neutral neighbors. The angle trials check piecewise linear, rational and cubic interpolation, different knot velocities and wider or narrower Midpoint Hue influence. Signed probes test the inverse, including the 360° seam.

Within Warp, refit the best compatible interpolation changes at each combination of input and destination lookup for Exposure and Density. Test the strongest individual changes in those two gains, the midpoint weight and the angular map with both lookups at the destination. Also remove either midpoint group at the destination. Interleaved orders recompute hue and Neutral Protection locally with the original interpolation laws.

#### Saturation and Compression

The reference uses Saturation Contrast and Pivot, followed by Compression Strength, Knee and Slope. Fix Pivot at 0.02, 0.05, 0.10, 0.25, 0.50 or 0.75 on the compressed saturation scale, tie it to Knee or replace the pair with uniform gain or one-sided slope control. The two-slider replacements compare muted and vivid gains, independent end slopes at a fixed crossing and global gain paired with contrast or either end slope. Other curves work in log or compressed saturation, reflect a rational quadratic around the pivot or join the contrast and shoulder directly. The extra independent slope test uses a sixth control and is diagnostic.

At the same signed 65 J_A transition, test shoulders with powers 0.5, 1.5 and 2, a lightness-dependent scale, square-root, logarithmic and asinh tails, and a rational shoulder retaining 10% of excess chroma. The physical Strength range stays at 0–8. Where the first departure from identity is proportional to Strength raised to a power, fit that power directly for a finite nonzero gradient at reset. Settings names identify the transformed value. Reduced versions of the reference shoulder fix Knee at 0, 0.25 or 0.65, fix Slope at zero, retain only Strength or bypass Compression.

Use training loss to pick three alternative Saturation laws and three shoulders, including a full and a reduced slider set on each side. Cross compatible pairs and compare both orders, including reversing each selected law with its reference counterpart. Also remove all five sliders together. Compare with the isolated changes to distinguish a better curve from a better pairing. The 512 chart takes no part in these choices.

The main comparison uses eight matched starts, four local and four wide, with up to 250 scaled L-BFGS iterations each. Choose a grade's winner by training loss including the design's own reset. Output-only changes reuse the open reference. Estimate a shared Tone peak and the Black Level endpoint, join fraction and both together from eight initial placements each. Placement fixes Linear and Warp at the reference training winners and jointly fits downstream settings. Refit the complete models independently once the constants are fixed.

#### Stage order search

The reference sequence between Linear and Output is `WTBNA`. Split operations use the hue, saturation and lightness at their own inputs.

| Code | Operation |
| --- | --- |
| W | Whole Warp, including Exposure computed from the original Warp input |
| X | Warp Hue and Density together, with Exposure moved elsewhere |
| H, D, E | Individual Warp Hue, Density and protected Exposure |
| T | H–K Tone and Squared Follow using the same local elasticity |
| B, N | Black Level and Toning |
| A | Appearance with Saturation followed by Compression |
| S, C | Separate Saturation and Compression |

1. Score every permutation of `WTBNSC` and `HDETBNSC` at the reference training winners on 512 training rows sampled in proportion to photo mass. These 720 + 40,320 schedules include all 120 whole-stage orders. Adjacent `DH` uses `X` and adjacent `SC` uses `A`. Multiple schedules can be mathematically equivalent. A pure hue rotation commutes with Tone, Black Level, Saturation and Compression.
2. Take 768 orders, retaining all whole-stage arrangements, explicit reversals, separated Exposure placements, leaders from each family and individual-grade leaders. Use two starts per order and grade, the reference winner and reset, with 40 scaled iterations on the same sample and initial scales from the reference. Compare the fitted settings on the full supported training split.
3. Promote 48 orders alongside the reference to eight-start full fits. Inspect `alternatives-order-short[selection]` for the 768 training loss vectors and the promoted orders. None of the screening scores enters the holdout ranking.

The training shortlist tests five reduced Output layouts with the best alternative fixed shoulder alongside the square-root versions. It also combines compatible improvements within stages, then combines the best and simpler stage choices and drops one stage at a time from the best combination. The strongest two orders for each Warp grouping are crossed with compatible controls. Shared locations and all of these proposals use training data only.

Open `index.html` for per-grade comparisons, paired starts, active controls, response curves, numerical checks and regional errors. `report.json` records all search settings, coverage, relative losses, contributions and sensitivity to omitting each start. Warp Exposure values in winner settings are physical stops. Trial vectors retain the normalized exposure range used by the Warp certificate. The full-resolution EXRs and residual arrays retain pixel order. Apply the per-display-grade `included.npy` when inspecting residuals.

Rank by the equal-grade mean ratio of photo-weighted mean squared modCAM16 UCS ΔE to the reference on holdout. Extra per-grade controls are diagnostic only. A failed numerical screen or more than 5% regression on any grade excludes a design from recommendation. Within 3% of the best eligible normalized loss, prefer fewer display sliders, then fewer open sliders, lower estimated arithmetic cost and lower error. Cost is an ordinal estimate. No Blender kernel timing is inferred. The numerical checks cover measured settings and synthetic probes and do not establish a global inverse.

The 256-chart holdout guides refinement. Refit up to nine models including the reference with 32 matched starts and up to 750 iterations. The shortlist includes the lowest eligible loss, the recommendation, isolated and combined order changes, Appearance alternatives and competitive control reductions when eligible. Compare models within each budget. Both rounds reuse the 256 holdout, so use the independent validation chart to assess generalization.

The larger comparisons distribute solve batches over 32 CPU groups. Grades in one batch share a compiled transform and separate optimization states. The scheduler assigns jobs by the estimated work remaining in each group. CPU times attached to each grade describe the entire batch and include its grade count.

### Stage order under photo and uniform weighting

The second order study measures how much of a gain depends on the 26 weighting photos. Uniform means one vote for every eligible chart pixel, including colors that have no photo mass. Pixel density still depends on the chart design. The two objectives use the same train/holdout split and the same graded Rec.709 mask. Neither filters the source. Both minimize squared modCAM16 UCS ΔE.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:alternatives-uniform \
  --out libraries/perceptual-grade-lut-fit/results/control-study/alternatives-uniform
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:alternatives-uniform-refined \
  --out libraries/perceptual-grade-lut-fit/results/control-study/alternatives-uniform-refined
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:alternatives-final \
  --out libraries/perceptual-grade-lut-fit/results/control-study/alternatives-final
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:alternatives-paired \
  --out libraries/perceptual-grade-lut-fit/results/control-study/alternatives-paired
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:alternatives-paired-refined \
  --out libraries/perceptual-grade-lut-fit/results/control-study/alternatives-paired-refined
```

The two `uniform` reports remeasure every frozen photo winner in the original study. The `final` report also refits the nine original finalists with equal pixel weights at the same 32-start, 750-step budget. This comparison holds the photo-selected curves and constants fixed. The two `paired` reports separately fit each order with both objectives and learn a continuous layout per order. P→U means photo training followed by uniform scoring. U→P reverses those roles. Each cell compares the candidate with the original order trained and scored the same way. The joint score averages P→P and U→U with equal weight per grade. The maximum regression across all four cells measures sensitivity to changing the distribution after fitting.

1. Fit the uniform reference and score all 41,040 ordinary orders at its training winners. Include every whole-stage order, the earlier 48 full fits plus reference, changes that move one operation around the five leading photo orders, and uniform and photo leaders in a 1,024-order shortlist.
2. Add 512 schedules that split one or two operations across the pipeline. Include 46 schedules per split type and ten per compatible pairing. For each objective, fit from its reference training winner and reset on 512 sampled training colors for up to 40 steps. Rescore on the full training half. Identical photo trials from the first search are reused.
3. Retain 36 ordinary orders including the reference and at least 18 new orders, plus 12 split schedules covering all seven types. Count orders that differ only by moving Hue across a radial operation or swapping Density with Tone as one alternative. Density scales saturation at fixed H–K brightness. Tone and Squared Follow use that brightness independently of Density. Run eight starts with a 250-step limit on each full training distribution. Reuse the earlier photo fits when the schedule and settings match.
4. Learn a separate continuous layout for each of the 48 orders. Start from its own training winners. Share locations across the nine grades and both weighting schemes for that order. Fit the other downstream controls independently for each grade and weighting, holding Linear and Warp settings at their initial winners during this joint optimization. Minimize the mean of the 18 training losses divided by their respective starting losses. Keep full precision.
5. Use the 256 holdout and signed numerical checks to shortlist eight orders, including the original. With each learned layout fixed, refit all active controls including Linear and Warp from 16 starts with up to 500 steps. Use the first eight local and first eight wide draws of the 32-start sequence. Evaluate the frozen settings on the independent 512 chart. `summary.md` lists relative losses and landmarks. `report.json` retains the full-precision positions, training losses, fitted controls, stage checks and all four comparisons per grade.

In addition to the original order codes, lowercase letters repeat an operation with the same controls. The first pass uses a learned fraction of its strength and the second the remainder. At adjacent positions the pair recovers the original transform. When separated, each pass acts on its current inputs.

| Codes | Meaning |
| --- | --- |
| e, d | Divide Exposure in stops or Density in log gain, including midpoint trims |
| s, c | Divide log Saturation Contrast or rational Compression Strength |
| n | Divide the a/b Toning offsets |
| P, R | Separate the primary Density gains and the six midpoint trims |
| L, U | Separate the lower three Toning pairs from White and Highlights |

Each order learns eleven continuous constants. These include two nominal Tone destinations, three sub-white Toning anchors, Shadow Slope Transition (1–100 J_A), Black Level fade endpoint (35–80 J_A), Tone peak (500–2,500 nits), Toning Highlights (105–300 J_A) and independent Black Level join fractions on the positive and negative sides (0.25–0.75 each). Each repeated operation also learns its own division of strength (0–1). These are design constants. They add no per-grade sliders. Source nits remain adjustable per grade. Shadow Contrast follows the lowest Tone destination. The Black Level amplitude range scales with the fitted endpoint and positive join to preserve its minimum slope of 0.1. The negative join has no effect on pixels entering Black Level at nonnegative lightness or with zero lift. The numerical report includes the count on the active negative interval.

The joint optimization has a 100-step budget. Inspect the placement ratios and stopping reasons before interpreting any location as settled. Both objectives influence the common locations and the shortlist. The uniform fits give equal weight to each eligible training pixel within that shared design.

#### Comparison results

The original study compared 283 designs including the reference. The paired order study tested 48 orders with their own learned locations, including 12 split schedules. Nineteen orders passed every numerical screen and seven also met the +5% per-grade holdout limit for both matched objectives. The 37 failed screens across the other orders involved Hue, Hue with Density, or the complete Warp. Some winning settings nearly collapsed a hue interval. Keep the 1e−8 round-trip tolerance when comparing alternatives.

**The strongest order was `TDBLHUCSE`.** Apply the full Linear matrix, Tone with Squared Follow, Density, Black Level, the three sub-white Toning pairs, Hue, the White and Highlights Toning pairs, Compression, Saturation, protected Exposure and finally display Output. Both Toning groups interpolate on the same grid, with the other group's offsets set to zero. Hue rotates the lower offsets with the color. The upper offsets act in the destination hue space. The two Toning contributions can share interpolation weights because Hue leaves J_A unchanged. No slider is duplicated.

The next tables use equal-grade percentage changes in mean squared modCAM16 UCS ΔE. Each model and its reference were fitted separately under both objectives. The 256 holdout selected the models and the independent 512 chart evaluated their frozen settings. The worst columns cover the 18 matched comparisons. Negative values mean the loss decreased. Each listed candidate passed the numerical screens.

| Learned layout, 16 starts × 500 | 256 joint | 256 worst | 512 photo | 512 uniform | 512 joint | 512 worst |
|---|---:|---:|---:|---:|---:|---:|
| `TDBLHUCSE` with Hue between Toning groups | −15.78% | +0.90% | −21.02% | −14.61% | −17.81% | −1.34% |
| `TDBNHCSE` with all Toning before Hue | −14.34% | +0.80% | −18.10% | −11.71% | −14.90% | +14.92% |
| `DTHBCNSE` with Compression before Toning | −12.64% | +5.74% | −17.52% | −14.58% | −16.05% | +1.20% |
| `HTDBNAE` with Hue first after Linear | −8.29% | +3.10% | −15.24% | −4.69% | −9.96% | +8.48% |

The leading order improved every matched comparison on the 512 chart. Mean ΔE fell from 1.166 to 1.035 under photo weights and from 5.322 to 4.975 under uniform weights. Its largest measured hue round-trip error was 4.43e−13. Moving all of Toning before Hue simplifies the order but raised uniform error on direct 2383 by 14.92%.

| Learned constant for `TDBLHUCSE` | Fitted value |
|---|---|
| Nominal Tone landmarks relative to white | −10.385, −2.436 EV |
| Toning landmarks relative to white | −7.364, −3.731, −2.113 EV |
| Tone peak | 1,091.46 nits |
| Toning Highlights | 184.57 J_A |
| Shadow Slope Transition | 65.14 J_A |
| Black Level fade | 58.37 J_A |
| Positive and negative Black Level join fractions | 0.2884 and 0.5000 |

The report keeps full precision. All 48 placements improved training loss and reached the 100-step cap. The positive Black Level join reached the lower bound in 19 orders. The negative join stayed at its initial fraction in 20. The leading order had just one pixel occurrence on the negative branch across the 18 evaluations immediately after placement. That join remains poorly constrained. The two per-grade Tone source values can still nearly coincide in the photo fits for open Fuji (1.347 and 1.371 nits) and Fuji EV0 (5.619 and 5.655 nits).

The original control combinations use their own 32-start reference and the original photo-selected constants. Compare rows within each table. The different budgets and layouts change the reference itself.

| Original finalists, 32 starts × 750 | XYZ / display sliders | 256 joint | 256 worst | 512 photo | 512 uniform | 512 joint | 512 worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| F4, `DTHBCNSE`, order change alone | 62 / 69 | −11.94% | +4.76% | −18.44% | −13.28% | −15.86% | −0.35% |
| F9, `XTBNAE`, revised curves and one Output Limit | 62 / 66 | −16.26% | +6.47% | −29.79% | −13.01% | −21.40% | +4.88% |
| F8, `TBNWA`, no Midpoint Density, zero Knee, three Output thresholds | 55 / 58 | −7.62% | +20.82% | −19.05% | −3.53% | −11.29% | +8.64% |

F4 alone passed the matched holdout guard among the original alternatives. F9 retained the largest photo gain among numerically passing combinations. Its uniform holdout loss rose 6.47% on Kodak EV0 and 5.08% on Kodak EV−1. F8 saved eleven display sliders, with the largest regression on direct 2383. In the initial eight-start photo study removing Saturation Contrast and Pivot cost 10.20%, dropping Compression cost 21.68%, and removing both cost 24.98%.

No refined alternative passed the +5% guard when also switching weights **after** fitting. For `TDBLHUCSE`, photo-trained settings scored 11.43% better on average under uniform 512 scoring. Uniform-trained settings scored 2.64% worse under photo scoring, reaching +27.51% on direct 2383. The original order failed Warp inverse probes in both refinement studies on open Kodak under uniform training and Kodak EV−2 under photo training. It remains the common forward-loss denominator in each study. See `alternatives-paired-refined/summary.md` and `alternatives-final/summary.md` for the failures and the complete comparisons.

### Late Exposure and Warp arithmetic

This opt-in study compares five model families using the same nine private target pairs. The first and last operations are always full Linear and Output. The six named hue anchors remain 60° apart, starting at 30°. Hue uses rational quadratic half-sectors with harmonic derivatives. Density restores H–K brightness. Late Exposure reads the hue and rational Neutral Protection weight at its own input.

| Family | Order between Linear and Output | Curves |
|---|---|---|
| `split` | `TDBLHUCSE` | Published paired-study winner and common denominator |
| `together` | `TDBNHCSE` | Same stage laws, all five Toning pairs before Hue |
| `f9` | `XTBNAE` | Original F9, including its four-control display limiter |
| `hybrid-split` | `TDBLHUCSE` | F9 curves with split Toning |
| `hybrid-together` | `TDBNHCSE` | F9 curves with all Toning before Hue |

Two additional controls, `exact-split` and `exact-together`, replace only the corresponding paired model's Tone with F9's rational quadratic spline. All seven controls keep their starting design constants. The two hybrids start with F9's constants. Every model keeps Squared Follow.

Each main family has eight Exposure choices and 24 Density choices, giving 960 combinations including five controls. Exposure interpolates linear EV, smoothstep EV, periodic monotone cubic EV or periodic monotone cubic gain with a ±0.5 or ±1 EV range. For gain interpolation, take the logarithm before applying Neutral Protection in stops.

* Four Density choices interpolate log gain with linear or smoothstep weights and add a midpoint trim in stops with a quartic or triangular weight.
* Sixteen interpolate direct gain with linear, smoothstep, rational or periodic monotone cubic weights. For each midpoint weight B and trim m, multiply by either `2^(m B)` or `1 + B (2^m − 1)`. The latter permits precomputation of the trim factor.
* Four more interpolate the twelve interleaved gains with those same direct laws. A midpoint is the geometric mean of its adjacent primary gains times `2^m`. This keeps the six existing interval controls.

The short screen fits two starts for 40 scaled L-BFGS steps on 512 sampled **training** colors under each weighting, then rescores on the full supported training split. Keep twelve distinct challengers per family covering joint, worst-grade, photo and uniform leaders, each Exposure law, interleaved gains, multiplicative trim and low CPU and GPU work. The 67 full models use eight matched starts of up to 250 steps. For each challenger, jointly fit continuous landmarks for up to 100 steps on the 18 normalized training losses with Linear and Warp frozen. The F9 curve families learn the compressed Saturation crossing in place of the unused negative Black Level join. Every model shares its design constants across grades and objectives.

Use the 256 holdout to select four challengers per family. Refit them and the seven controls from 32 matched starts of up to 750 steps. The independent 512 chart evaluates frozen finalists. Compare results within each budget. Both photo and uniform scores use mean squared modCAM16 UCS ΔE with equal grade weight. Display fits filter only graded pixels, requiring all three linear Rec.709 channels in [0, 1].

#### Operation counts and inverse checks

Trace one AP1 pixel through Grade, including both chart conversions. Count the arithmetic in the JAX program before platform-specific compilation. Separate work that depends only on settings. Expand dot products, reductions and fixed loops, count both calculated sides of a selection, and omit unused outputs and shape-only views. Include the AP1 limiter only for display. ACES 2.0, EXR conversion, error measurement and optimizer derivatives are outside these counts.

| Scalar operation | CPU weight | GPU weight |
|---|---:|---:|
| Basic arithmetic, comparisons and selects | 1 | 1 |
| Indexed reads and writes | 2 | 4 |
| Division, reciprocal and remainder | 6 | 4 |
| Square root | 4 | 4 |
| Exponential and logarithm | 12 | 4 |
| General power | 24 | 10 |
| Trigonometric | 16 | 8 |
| Inverse trigonometric | 24 | 16 |

The cost is the dot product of scalar counts and weights. These portable estimates describe arithmetic work. Actual throughput depends on hardware and compilation. The report also halves and doubles all non-unit weights. It shows four independent quality–cost frontiers for CPU and GPU, each for a display forward pass and an open forward plus inverse pass. The +5% worst matched grade limit rises to +10% only when that view saves **more than 20%** against `split`. Cross-weight scoring is diagnostic.

The AP1 round trip excludes the clipping limiter. Integrated-window Tone alone uses root search, with all 62 bisection steps charged. Exact Tone and Hue invert quadratic segments analytically. Cubic Exposure and Density need only evaluate at a known or recovered hue. Both Black Level laws have closed-form inverses, including the increasing root of F9's negative cubic. Numerical checks include signed stage probes and the whole open AP1 round trip from the rendered result at a relative tolerance of `1e-8` using `|recovered − input| / (1 + |input|)`. A failed check excludes a model from every frontier.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:warp-arithmetic \
  --out libraries/perceptual-grade-lut-fit/results/control-study/warp-arithmetic
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:warp-screen \
  --out libraries/perceptual-grade-lut-fit/results/control-study/warp-screen
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:warp-placed \
  --out libraries/perceptual-grade-lut-fit/results/control-study/warp-placed
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:warp-study \
  --out libraries/perceptual-grade-lut-fit/results/control-study/warp-study
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:warp-study-browser[html]' \
  --out libraries/perceptual-grade-lut-fit/results/control-study/warp-study/index.html
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:warp_study_browser_tests
```

The arithmetic target runs without private images. The fitting targets require the same local files as the paired study. Keep all generated results in the ignored results directory. The `warp-screen/summary.md` table pairs the short training fits by Exposure interpolation, EV bound and Density recipe. Open `warp-study/index.html` offline to adjust the arithmetic weights, inspect each quality–cost frontier and compare fitted curves by grade. The raw counts, fitted settings and all four scoring combinations are in `report.json`. See `summary.md` for the default weight profiles, model definitions, numerical checks and placements.

By default Buck2 derives the shortlist from the current fits. To resume a completed placement in a separate Buck2 isolation directory, use `-c lut_fit.warp_frozen_selection=true` on the final three commands. This reads only the 27 designs and their placements from `results/control-study/warp-placed/selection.json`. Use that option only with the same code and input data that generated the file.

#### Warp results at 32 starts and 750 steps

All four holdout frontiers contained the same two models, `split-163` and `split-044`. Halving or doubling the non-unit operation weights preserved both choices. Only `split`, `split-020`, `split-044`, `split-064` and `split-163` passed the numerical and matched-grade limits. None of the challengers kept every regression inside those same limits on independent validation. The independent chart did not change eligibility.

| Model | 256 joint | 256 worst | 512 joint | 512 worst | Display operations | Display CPU / GPU | Open round trip CPU / GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `split` | 0% | 0% | 0% | 0% | 1,502 | 3,120 / 2,338 | 32,035 / 22,819 |
| `split-163` | −2.20% | +0.14% | +3.64% | +69.32% | 1,522 | 3,144 / 2,370 | 32,083 / 22,883 |
| `split-044` | −1.00% | +1.41% | +0.68% | +12.40% | 1,492 | 3,098 / 2,322 | 31,991 / 22,787 |
| `exact-split` | +0.56% | +10.14% | +4.03% | +34.28% | 1,216 | 2,330 / 1,860 | 4,147 / 3,499 |
| `f9` | +4.72% | +24.36% | +3.09% | +46.74% | 1,292 | 2,169 / 1,843 | 4,254 / 3,614 |
| `hybrid-split-111` | −3.36% | +21.00% | −5.28% | +37.27% | 1,479 | 2,445 / 2,099 | 4,806 / 4,126 |

`split-163` uses cubic gain Exposure within ±0.5 EV, cubic direct Density and triangular multiplicative trim. `split-044` uses linear EV within ±1 EV and linear interpolation between twelve interleaved Density gains. Both improve photo-weighted validation by about 2%, but uniform validation regresses. Signed AP1 colors account for 68.66 of the 69.32 percentage points lost by `split-163` on uniform open Kodak and 13.35 points of the 12.40% loss by `split-044` on uniform direct print. Other regions together offset part of the direct print regression. Each matched evaluation's `validation_regions` records the retained count, mass and additive contribution to the full-grade loss.

The 40-step screen favored cubic EV over linear EV in 152 of 240 paired refits. Increasing the range to ±1 EV won only 2 of 480 comparisons at that budget. The later success of `split-044` illustrates how short runs can miss slower-converging models. The two finalists also have different fitted landmarks, so their final scores describe whole models.

Only `hybrid-split-096` failed the final round-trip checks. One of 64,469 retained direct print colors reached 1.38e−8 under uniform training. Inverse checks cover the 256 chart and synthetic stage probes. The 512 scores measure forward error. For `exact-split`, the largest holdout regression was uniform open Kodak at +10.136%, just above the relaxed limit. Its much lower round-trip work reflects the current integrated Tone implementation evaluating the entire curve, including Shadow Contrast, on every bisection step.

**Open Kodak 5219** had different winners under the two training objectives. The following rows give mean squared modCAM16 UCS ΔE for the best holdout fit per objective and replay the same settings on the 512 chart.

| Training and scoring | Model | Training | Holdout | Independent | Mean holdout ΔE |
|---|---|---:|---:|---:|---:|
| Photo | `hybrid-split-111` | 2.1195 | 2.1745 | 2.1743 | 1.1741 |
| Uniform | `together-020` | 37.1720 | 36.4658 | 755.4071 | 3.9411 |

Both exceed the all-grade holdout limits on other targets. Among eligible models, `split-163` gave the lowest photo holdout loss at 2.7107 and `split-020` the lowest uniform holdout loss at 54.3930.

### One-pass Toning and reversible Tone

The `balance` study compares simpler models with the full-precision `f9-044` layout. It keeps the 3×3 Linear stage first, Output last, six named hue anchors, H–K brightness, rational Neutral Protection and Squared Follow. Exposure interpolates linearly over ±1 EV. Density interpolates gain linearly through six primary knots and six editable midpoints. Hue compares rational and piecewise linear interpolation. The report measures the angular velocity jump at every knot, including Red at the wrap.

Each Tone family starts with 24 designs. Combine each of `XTBN`, `HDTBN`, `TDBNH`, `TBHDN`, `TBXN` and `TBDNH` with `SC` or `CS`, followed by `E`, and both Hue laws. X applies Density and Hue together. H and D apply them separately. T is Tone with Follow, B Black Level, N one Toning pass, S Saturation, C Compression and E late protected Exposure. Adjacent Tone and Density commute.

1. Fit every design to the same nine grades under both photographic and uniform training. Allow signed and HDR source pixels. On the seven ACES display grades, exclude only graded colors outside the linear Rec.709 unit cube. Optimize mean squared modCAM16 UCS ΔE on the 256 training half using eight starts of up to 250 scaled L-BFGS iterations. Keep the published landmarks for the exact reference. Learn a continuous shared layout for every challenger using up to 100 joint steps on its 18 relative training losses with Linear and Warp frozen.
2. Select four parents independently per family. Refit all 22 reductions per parent. The reductions cover removing Exposure, either or both midpoint groups, simplifying Tone, Black Level, Toning, Saturation, Compression and the ACES-inspired limiter. Removing the Tone shape slider fixes Remap Fit at reset for the original curve. Try successful changes cumulatively in order of display sliders saved, relative arithmetic saved and joint loss. Retain a cumulative change only if it qualifies. Also test the compatible union independently, reusing duplicate measurements.
3. Freeze 12 distinct designs per family and refit each from 32 starts of up to 750 iterations. Diagnostic selections fill spare slots when too few qualify. The 256 holdout determines the ranking and choices. The independent 512 chart measures forward generalization with the frozen settings. The historical split Toning model is a separate comparison.

The exact family uses a rational quadratic Tone spline with an algebraic inverse. The integrated family trains the original analytic logistic-window mapping with extended Remap Fit and independent Shadow Contrast. Replay each integrated fit twice with unchanged settings. The inverse-only table preserves the analytic forward and recomputes the original slope for Follow. The paired table uses the same interpolant and derivative in both directions. Each deployment counts as one implementation, so the final report contains 36 ranked rows.

Tabulate the integrated remap before Shadow Contrast. Each uniform input cell shares its endpoint values and positive slopes with its neighbors. A rational quadratic interpolates each cell. The inverse uses a directory of output bins no wider than the smallest output interval, one boundary comparison and a quadratic root. Construct the directory by counting boundaries and taking a prefix sum. Shadow Contrast has its own arithmetic inverse. Neither setup nor evaluation requires a root search. The linear tail continues above the table domain.

Test powers of two from 256 through 16,384 cells. Pick the smallest passing size per implementation across all 18 fitted settings. Check scalar error divided by max(1, |reference|) against 1e−5 in FP32, full open round trips against 1e−8 in FP64, monotonicity, joins, zero, signed rays and tails. Measure elasticity separately. Paired forward scores use the FP32 table with the rest of the model in FP64. The report also measures a forward-only Blender-style quintic interpolant. The historical bisection estimate is excluded from selection.

The joint loss ratio averages equally over the nine grades and both matched training and scoring weights. Each of four views must stay within 105% of the reference’s cached per-pixel work. These are CPU and GPU estimates for display forward and open forward plus inverse. A matched grade may regress by at most 5% in each view, relaxed to 10% only where work drops by more than 20%. The balanced choice minimizes display sliders within 3% of the best qualifying joint loss ratio. Inspect setup cost, table bytes, lookup weight sensitivity and amortized work separately. The operation weights estimate arithmetic and memory work without predicting device timings.

The arithmetic matrix is public. All fits and the offline browser require the local private inputs used by the paired study. Buck2 builds the intermediate reports automatically. Use the same isolation directory for all stages to reuse the work.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:balance-arithmetic \
  --out libraries/perceptual-grade-lut-fit/results/control-study/balance-arithmetic
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:balance-study \
  --out libraries/perceptual-grade-lut-fit/results/control-study/balance-study
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:balance-study-browser[html]' \
  --out libraries/perceptual-grade-lut-fit/results/control-study/balance-study/index.html
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:balance_curves_tests \
  //libraries/perceptual-grade-lut-fit:balance_html_tests \
  //libraries/perceptual-grade-lut-fit:balance_study_browser_tests
```

Open `index.html` locally for per-grade scores, interpolation curves and CPU/GPU comparisons. Read `summary.md` for the recommendations, worst regressions and cost tables. The JSON includes stage checks, learned constants, fitted settings, per-start losses and validation contributions. The intermediate targets `balance-orders`, `balance-singles`, `balance-finalists` and their `balance-integrated-*` counterparts retain the earlier comparisons and combination decisions.

**Fitted Tone** opens with the balanced exact spline and the original integrated fit with the lowest joint holdout loss, including ineligible fits. Select either curve independently or choose a row in the ranking. Select a worst holdout result to see its grade and training objective. Changing just the scoring weights or chart leaves the fitted curves unchanged.

The `:balance-study-curves` target samples the Tone stage with Shadow Contrast from the completed report. Both lookup implementations use the same analytical curve for this plot. Compare input and output H–K brightness in J<sub>HK</sub> or switch to EV for neutral-equivalent stops relative to 203 nits. The EV view starts at −16 stops. Each line ends at its own fitted peak, or at white in the detail view. The landmark table gives requested and actual destinations in J<sub>HK</sub>. The original integrated mapping can miss interior targets. The fits also differ in learned landmarks and other stages, so the loss comparisons measure the complete models.

**Hue rate** measures output degrees per input degree. A rate of 1 preserves local hue spacing. The balanced fit connects primaries and midpoints with straight lines, so the rate stays constant within each 30° interval. At a corner the cursor reports both adjacent rates in order. Hue itself remains continuous.

The browser target uses the pinned Chromium build to capture the default recommendations, Tone and Warp diagrams, landmarks and grade errors. This read-only view appears at the start of the HTML and remains readable if scripting is unavailable or startup fails. Once the interactive comparison is ready, it replaces the preview and reads the selected curve blocks on demand. Everything stays in one offline file. If a chart cannot load, its panel reports the failure and the other chart remains usable.

#### Publish the study explorer

Run these commands from the repository root to refresh the local Pages snapshot at
`~/workspace/rei277hz.github.io/lut-fit/index.html`. Use the isolation directory
that built the fits to reuse cached results. The completed study used `balance`.

```sh
buck2 --isolation-dir balance test --remote-only //libraries/perceptual-grade-lut-fit:publish_test
buck2 --isolation-dir balance run --remote-only //libraries/perceptual-grade-lut-fit:publish
```

The `:site` archive takes its single page from `:a02-combined-browser[html]`.
It opens on the concluding A02 comparison and keeps the F9 landmarks,
Shadow Slope Transition study and original Tone comparison available.
Like the study itself, these targets require the private study inputs. A cold
build can run the full fit. The page embeds the fitted settings, curves and
comparison metrics. The publisher verifies the archive and its manifest before
replacing only the `lut-fit/` directory. Source images, LUTs, photos and the
full JSON report stay out of the publication. The command leaves the website
checkout uncommitted. To publish into another Git worktree, append
`-- --destination /path/to/checkout/lut-fit`.

#### One-pass results at 32 starts and 750 iterations

The search measured 48 parent designs, 176 individual reductions and five new combinations. No individual reduction of the integrated family passed all the initial guards, so there were no qualifying edits to combine for those four parents. Both families advanced twelve distinct fits to the longer run. Eight exact implementations including the reference qualified. All eight have 62 open and 66 display sliders. Every finalist with fewer sliders missed the matched-grade limit.

The table shows changes in mean squared modCAM16 UCS ΔE relative to the matched `f9-044` fit. Negative changes improve on the reference. The last two columns give cached per-pixel estimates.

| Model | 256 joint | 256 worst | 512 joint | 512 worst | Display CPU / GPU | Open round trip CPU / GPU |
|---|---:|---:|---:|---:|---:|---:|
| `f9-044` | 0% | 0% | 0% | 0% | 2,147 / 1,827 | 4,210 / 3,582 |
| `XTBNSCE-linear-tint-linear-fade` | −1.03% | +1.70% | −0.21% | +5.06% | 2,065 / 1,733 | 4,009 / 3,355 |
| `TDBNHSCE-rational-tint-linear` | −3.82% | +3.94% | +2.23% | +46.45% | 2,187 / 1,857 | 4,290 / 3,642 |
| `TBDNHSCE-linear-threshold-only` | −3.85% | +5.99% | +0.27% | +47.35% | 2,125 / 1,781 | 4,129 / 3,451 |
| `integrated-TBDNHCSE-rational-comp-rational-paired-table` | −5.75% | +11.73% | −2.01% | +42.37% | 2,229 / 1,883 | 4,321 / 3,637 |

**Balanced and simplest** is `XTBNSCE-linear-tint-linear-fade`. It keeps the order and exact Tone of F9-044, interpolates Hue linearly and removes the smoothstep from the first Toning interval in √|J_A|. The largest angular speed jump at a hue knot was 3.94. All four work estimates fall by 3.8–6.3%. On uniform Kodak EV−1, signed AP1 inputs contributed +5.16 percentage points to its +5.06% validation regression. No qualifying challenger stayed within 5% on every independent grade.

**Lowest qualifying holdout loss** went to `TDBNHSCE-rational-tint-linear`, which uses |J_A| to interpolate Toning and retains the smooth black fade. Its validation regression on uniform open Fuji came mainly from signed AP1 inputs. The 65-slider threshold-only model missed the holdout limit on uniform Fuji EV−2.

**Original Tone** reached the lowest joint holdout loss with rational Compression. Photo-weighted Kodak EV−2 regressed 11.73% and direct print regressed 5.07%. Its paired table used 1,024 cells and at most 61,800 bytes including the reverse directory. The single-precision lookup changed joint holdout loss by +0.000023% against the analytic forward and changed validation colors by 0.0000124 ΔE on average, with a maximum of 0.00760. The estimated setup break-even against analytic forward was 1,087 CPU or 1,096 GPU pixels. Inverse-only lookup took 4,096 cells and up to 247,104 bytes for this fit. The analytic slope for Follow raised the open round trip to 5,919 / 4,633 units.

Across the twelve integrated fits, ten passed with 1,024 paired cells and one needed 2,048. Inverse-only lookup needed 4,096 cells for ten fits and 8,192 for one. Both deployments of `integrated-f9-044-comp-rational` failed full open round trips on uniform open Kodak even at 16,384 cells. The exact `XTBNSCE-linear` model also failed round trips at a nearly collapsed hue interval on photo-weighted Kodak EV−2. These rows remain visible as diagnostics.

### Grading the independent validation chart

Use [the 512×512 validation source](../grading-image-study/README.md#independent-validation-chart) for all nine returns. Generate it and its coverage audit with the following commands. The audit regenerates photo weights from the local photos.

```sh
buck2 build --remote-only //libraries/grading-image-study:validation_chart_512 \
  --out libraries/perceptual-grade-lut-fit/results/validation-512
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:validation-chart-audit \
  --out libraries/perceptual-grade-lut-fit/results/validation-audit
```

Read `results/validation-512/appearance-space-volume.exr` as linear XYZ D65, R = X, G = Y, B = Z, with Y = 1 at 203 nits. Preserve the full signed range through import. Process pixels independently without scaling the image, neighborhood operations, grain, dithering or automatic exposure. Use the same grade transforms as on the 256×256 source. Return finite, 32-bit float 512×512 EXRs in `grades/validation-512/` with the original orientation and pixel order.

| Grade | Return filename |
| --- | --- |
| Direct print, no stock simulation | `ev0-2383fix.exr` |
| Open Kodak and Fuji | `ev0-rgc-5219.exr`, `ev0-rgc-8547.exr` |
| Print at EV0 | `ev0-rgc-5219-ev0-rgc-2383fix.exr`, `ev0-rgc-8547-ev0-rgc-2383fix.exr` |
| −1 EV before stock, +1 EV before print | `evm1-rgc-5219-evp1-rgc-2383fix.exr`, `evm1-rgc-8547-evp1-rgc-2383fix.exr` |
| −2 EV before stock, +2 EV before print | `evm2-rgc-5219-evp2-rgc-2383fix.exr`, `evm2-rgc-8547-evp2-rgc-2383fix.exr` |

Open grades return scene-linear XYZ D65. Print grades return display-linear XYZ D65. Omit any additional display transform or final clamp. Only the candidate goes through the ACES output view. The display masks are recomputed for the new graded pixels. Both validation halves are reserved for frozen evaluation.

With all nine local returns present, check the file layout and compare the looks with the earlier chart. The audit records each file's channel types, pixel counts, black and white probes, and median ΔE on nearest input colors in the AP1 unit cube. The nearest-color comparison helps spot switched filenames or a changed pixel order. Only the two canonical probes are exact repeats.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:validation-grade-audit \
  --out libraries/perceptual-grade-lut-fit/results/validation-grade-audit
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:alternatives-validation \
  --out libraries/perceptual-grade-lut-fit/results/control-study/alternatives-validation
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:alternatives-refined-validation \
  --out libraries/perceptual-grade-lut-fit/results/control-study/alternatives-refined-validation
```

The 26-photo validation profile gives positive weight to 204,137 of 262,144 samples before the per-grade masks. The full-chart effective sample size is 9,927. Separate unweighted results cover every retained stress sample, including ramps with no photo weight. The validation targets replay the reference, the overall and eligible winners, the recommendation, each eligible stage winner and all refined finalists. They use the winning starts and settings from the smaller chart without refitting. Read `validation.md` for the comparison and `validation.json` for the split scores, per-region statistics, file fingerprints and masks.

## Historical Full Grade controls

Both modes optimize 14 Linear and Tone controls, 31 Warp controls, and 17 Adaptance and Appearance controls. The display fit adds seven Output controls. Peak Nits is fixed at 1000, reference white at 203 nits, Tone H–K influence at 1, Tone Input White at 203 nits, Adaptance Saturation Gain at 1, and direction at Forward.

Each Warp anchor is at 30°, 90°, 150°, 210°, 270°, or 330° in the modCAM16 opponent plane. Hue interpolation wraps between 330° and 30°. The Warp fit includes Exposure, radial Spread and Hue Offset, perpendicular Spread and Hue Offset at every anchor, plus a shared Neutral Protection for Exposure.

| Warp control | Count | Range | Default |
| --- | ---: | --- | ---: |
| Exposure | 6 | −0.5 to +0.5 stops | 0 |
| Radial Spread | 6 | −100% to +150% | 0% |
| Radial Hue Offset | 6 | −180° to +180° | 0° |
| Perpendicular Spread | 6 | −95% to +150% | 0% |
| Perpendicular Hue Offset | 6 | −90° to +90° | 0° |
| Neutral Protection | 1 | 0.05 to 1.00 | 0.25 |

For incoming saturation S = C / |J_A| and shared Neutral Protection h, the exposure weight follows these equations.

    F(x) = S² / (S² + x²)
    w    = F(h)
    gain = 2^(Exposure × w)

At zero lightness, chromatic colors receive full exposure effectiveness. At exact neutral, the gain is one. The curve approaches one as saturation increases.

The report stores Neutral Protection as `warp_neutral_protection`. Raising it protects more low-saturation colors from Warp Exposure. Adaptance fits eight controls, the a/b pairs for Shadows, Midtones, White and Highlights. It adds the same interpolated offset at every saturation for a given absolute post-Tone lightness.

The solver uses JAX float64 gradients and projected limited-memory BFGS with backtracking. It admits only Warp settings that pass the reference model's six-sector invertibility certificate. Tone landmarks remain strictly increasing. The selected RGB space and the Limit to Gamut switch stay fixed throughout each fit.

The **Rational Chroma Slope** family finishes Appearance. Chroma Compression Strength defaults to 0, Saturation Knee to 0.65 on the compressed Appearance Distribution scale (maximum 0.95), and Compression Slope to 0. The slope eases to zero toward black below `|J_A| = 60` and stays constant through highlights. The unit-box mapping keeps the absolute slope times the decoded knee at or below 0.90.

### Historical Full Grade Output behavior

The scene fit preserves signed output. The display fit applies Output in
linear ACEScg (AP1) before the ACES display transform.

Cyan, Magenta and Yellow control the red, green and blue deficits from the
brightest channel. Threshold defaults to 0.8 in [0, 1], Limit to 1 in [1, 2],
and shared Roll-off to 1.2 in [0.5, 4]. A Limit or Threshold of 1 clips
negative channels. Raising Limit above 1 with Threshold below 1 enables
a smooth shoulder. The positive peak remains unchanged, with no upper cap.
The seven controls form one optimized family. Earlier study results are
historical measurements and should not be used as current replay targets.

## Kodak 2383 research

The contribution study and CPU timing benchmark use the private [140lab](https://140lab.top) repair of the Kodak 2383 print-look LUT. Place `Rec709_Kodak_2383_D65_repaired.cube` in this directory. Buck sends this ignored input to the configured Linux x86-64 remote executor. The tracked `photo_weights.npz` supplies the weights for its 35,937 lattice vertices.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:contribution-study --show-output
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:cpu-timing --show-output
```

The study decodes Cineon inputs to scene-linear Rec.709 and converts through XYZ D65 to ACEScg. The LUT supplies encoded Rec.709 display targets. The study compares them with the rendered candidate using squared Euclidean Hellwig 2022 J′a′b′ distance. Independent replay uses NumPy reference Grade math and the pinned OCIO 2.5 ACEScg display processor.

The study fits all 64 subsets of the six stages and measures each control family's contribution with the other families adjustable. The report includes stage Shapley credit, family knockouts, paired marginal costs, four matched starts, and off-grid diagnostics against tetrahedral interpolation of the encoded Kodak LUT. Locked controls use the current product's reset values. The separate CPU benchmark measures steady-state throughput on 16 vCPUs.

### Kodak photo weights

To regenerate the Kodak profile, place scene-linear Rec.2020 D65 OpenEXRs with HALF R, G, and B channels in the ignored `photos/` directory. Each photograph contributes equal total weight across five exposure samples. Tetrahedral interpolation distributes sample mass among the four surrounding lattice vertices. Unvisited vertices retain zero weight.

```sh
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:weights-all-photos[profile]' \
  --out libraries/perceptual-grade-lut-fit/photo_weights.npz
```

### Historical output comparison

The tracked `kodak-2383-study-67.json` records scores and provenance for an earlier study. The report compares those scores only when the target, photo weights, display transform, metric and off-grid sampling match. Current fits must also match the fitter’s control order and fixed settings.

### F9-044 landmark refinement

This fit-only study keeps the full 3×3 Linear stage, six evenly spaced Warp
anchors, rational-quadratic Hue, linear Density and Exposure, exact Tone with
H–K brightness and Squared Follow, and one Toning pass with smoothstep from
black. The order between Linear and Output is `XTBNSCE`. Open XYZ has 62 sliders
and an analytic inverse. Display has 66 sliders including the AP1 limiter and
uses ACES 2.0 Rec.709 BT.1886 for scoring.

Each of the nine grades has separate photo-weighted and uniform fits. Only
graded display pixels outside the closed linear Rec.709 unit cube are excluded.
Signed and HDR source samples are allowed in both modes. Training, placement
and rounding read only the training half of the 256 chart for optimization.
The mean objective gives equal weight to all 18 ratios of matched modCAM16 UCS
ΔE². Crossed weights are available for diagnosis. The 512 chart first enters
the pipeline after the full-budget candidates and their grade settings freeze.

| Step | Budget and decision |
|---|---|
| Calibration | Refit the fixed F9-044 model with 32 starts and up to 750 steps per cell to establish the training denominators and warm starts. |
| Isolated comparisons | Use 8 starts × 250 steps for 16 Black formula and slope-floor pairs, 10 arithmetic shape changes and 15 individual slider-range expansions. The 16 pairs include the unchanged reference. |
| Placement | Optimize the per-grade settings including Linear and Warp together with the shared values. Try eight seeds × 350 steps and continue the best two for up to 1,200 more steps each. Compare a fixed placement control, a continuous shape probe, the four Black laws, all meaningful midtone, fade and high ties, and combinations. |
| Rounding | Keep up to 12 interior families. Move related knots together with a width-16 beam for up to three sweeps. Screen moves and readjust the leading proposals for 55 steps on 1,024 training samples per cell drawn in proportion to mass. Refit both the direct snap and grouped choice, plus every immediate one-coordinate neighbor, for 55 steps on the full training split. |
| Shortlist | Start fresh with 32 starts × 750 steps. Select up to 12 distinct models by 256 holdout with representation across families, including the reference and an interior continuous comparison where available. |
| Final | Refit with 64 starts × 1,500 steps. Also refit each change back to the original slider range or 0.1 floor individually, with the same frozen placement. Measure first-32 versus all-64 sensitivity at the same step cap. |

The seven neutral Tone and Toning positions use half stops relative to 203 nits.
Black fade and Shadow Slope Transition use 5 Jₐ increments. A shared Black fade
inherits the chosen midtone. The positive linear fraction uses eighths and the
compressed Saturation pivot uses 0.05 increments. The shared estimates must be
interior to both the search box and the effective intervals after ordering and
ties, with normalized tolerance 10⁻⁶. An artificial limit triggers a wider fit.
An unresolved limit excludes the placement, including the hard 100 Jₐ ceiling
for Shadow Slope Transition. Every independent rounded coordinate must have a
successful measurement one grid tick below and above. Per-grade slider hits
are reported separately.

Black Level compares the linear-to-quadratic curve, a quadratic with no linear
section, a rational lift and a two-segment rational quadratic spline with unit
tangents. Each competes at minimum slopes 0.025, 0.05, 0.1 and 0.2. Removing a
join is a separate formula choice. The Toning power, Tone tangent power and
Compression shape are also fitted continuously for diagnosis. Recommendations
use specialized arithmetic choices only.

The recommendation requires passing signed numerical probes, open round trips
and the control budget. The mean error can increase by at most 1% and each
matched grade by at most 5% on **each** chart versus fresh F9-044. Each wider
range and each floor below 0.1 needs a gain of at least 0.5% on both charts
against its own reverted fit. All four work measures must stay within 105% of
F9-044. These measures estimate CPU and GPU work for display forward and for
open forward plus inverse. Among models within 1% of the best eligible
normalized holdout ratio, prefer fewer independent shared values, fewer signed
Black curve segments, lower average normalized work and then lower loss.
Rounding is mandatory. Continuous fits are diagnostic only. If no candidate
passes all checks, retain the numerically sound rounded alternative with the
lowest normalized 256 holdout loss for research. Both leaderboards exclude
boundary fits and include matched reversions that share a tested rounded grid.
The 512 validation minimum is reported separately and never determines retention.
The reports also show raw mean ΔE² across the 18 matched fits. Larger errors
have more influence on that statistic than on the normalized comparison.

Build from the repository root with the private charts, grades and photo set
available. A cold run requires many hours. Outputs stay under the ignored
`results/control-study/` directory.

```sh
buck2 --isolation-dir balance build --remote-only //libraries/perceptual-grade-lut-fit:f9-landmark-study \
  --out libraries/perceptual-grade-lut-fit/results/control-study/f9-landmark-study
buck2 --isolation-dir balance build --remote-only '//libraries/perceptual-grade-lut-fit:f9-landmark-browser[html]' \
  --out libraries/perceptual-grade-lut-fit/results/control-study/f9-landmark-study/index.html
buck2 --isolation-dir balance test --remote-only //libraries/perceptual-grade-lut-fit:f9_browser_tests \
  //libraries/perceptual-grade-lut-fit:publish_test
```

Read `summary.md` for the decision, `retained.json` for the rounded grid and
native design values, `leaders.json` for both relative minima, and `report.json` for screening, placement,
grid sensitivity, final controls, error breakdowns and numerical checks.
The offline page plots the actual fitted curves, including the Black Level
derivative and inverse gain. The combined publication also keeps the earlier
Tone comparison available.


#### Separate Shadow Slope Transition comparison

This comparison varies the Compression slope axis on otherwise unchanged
F9-044 landmarks. For positive `j = |J_A|`, Compression preserves
`F(j) − Slope × C`. The local slope response is `1 / F′(j)`. Zero remains
zero and the sign is preserved.

- **Smooth** uses one formula for all positive lightness,
  `F(j) = j − A (A/j)^p / p`. The response is
  `1 / (1 + (A/j)^(p+1))`. A sets half response. At p = 1 both solves are
  quadratic. At p = ½ and 2 the inverse uses the unique positive solution of a
  cubic. The evaluation selects a stable closed form according to the
  discriminant. None of these curves needs iterative inversion.
- **Reciprocal**, **gentle** and **strong** use the earlier family
  `F(j) = j − b max(A−j, 0)²/j` for b = 1, ½ and 2. A marks full response.
- **Bridge** joins a reciprocal toe to a quadratic middle segment at A/2.
  The axis derivative falls linearly from d at A/2 to 1 at A, then stays at
  1. The middle response is 1/d with d chosen from 2, 3, 4 and 6.

Start at 30, 65 and 90 Jₐ. Fit A jointly with each grade’s three Compression
sliders for up to 350 steps, keeping its other controls at their calibration
values. Exclude boundary solutions. Refit the three sliders for 55 steps at
the nearest 5 Jₐ tick and both immediate neighbors. Each supported curve
then receives a fresh 32 × 750 fit of **all** active per-grade controls.
The 256 holdout and frozen 512 validation scores compare with the same-budget
F9-044 calibration. The separate highlight column measures matched relative
error on 512 source pixels with Y ≥ 1. The explorer plots the fraction of the
slider slope applied from black to Jₐ 200.

```sh
buck2 --isolation-dir balance build --remote-only //libraries/perceptual-grade-lut-fit:f9-transition-study \
  --out libraries/perceptual-grade-lut-fit/results/control-study/f9-transition-study
buck2 --isolation-dir balance test --remote-only //libraries/perceptual-grade-lut-fit:f9_axis_tests \
  //libraries/perceptual-grade-lut-fit:f9_transition_tests
```


#### Slope results at 32 starts and 750 iterations

All ten axes had interior estimates and two measured grid neighbors.
The reciprocal law at 70 Jₐ and the bridge with d = 6 at 60 Jₐ passed every
check. The reciprocal law had the lowest relative validation error among
numerically sound alternatives and kept the reference work estimates.

| Curve | A in Jₐ | 256 mean | 512 mean | 512 worst | Checks |
|---|---:|---:|---:|---:|---|
| Smooth, p = ½ | 65 | −0.781% | +1.658% | +18.164% | Validation and cost |
| Smooth, p = 1 | 55 | −0.769% | +1.679% | +15.350% | Validation |
| Reciprocal | 70 | +0.126% | −0.277% | +2.774% | Pass |
| Bridge, d = 6 | 60 | +0.822% | +0.043% | +4.377% | Pass |

The smooth p = ½ law led the numerically sound alternatives on relative
holdout error. It needs cubic solves and exceeded all four work budgets.
The quadratic p = 1 law came within 0.012 percentage points on holdout.
The smooth p = 2 law failed the numerical checks. The original F9-044
landmarks were fixed throughout this comparison apart from A. The joint
landmark study below supplies its own rounded A.

#### Landmark results at 64 starts and 1,500 iterations

**Retain R01 for research.** The 41-case screen led to
25 placement jobs. Of 22 interior arithmetic candidates, 12 went through grid
search. Nineteen distinct settings entered the 32-start comparison. The final
run covered the reference, one continuous control, ten rounded designs and
six matched reversions. Six of the 16 rounded alternatives passed the
numerical checks. None met the 5% worst-cell limit on validation.

| Layout | 256 mean | 256 worst | 512 mean | 512 worst |
|---|---:|---:|---:|---:|
| R01, lowest relative 256 mean | **−3.793%** | +4.218% | +5.141% | +40.754% |
| A02, lowest relative 512 mean | −3.503% | +1.563% | **+1.133%** | +25.749% |
| A05, lowest raw 512 mean | +0.004% | +7.323% | +2.116% | +24.758% |
| R02, numerical failures | −3.935% | +1.559% | +3.003% | +37.976% |
| Continuous arithmetic control, diagnostic | −4.172% | +2.680% | +2.947% | +39.519% |

R01 uses the original slider ranges, rational Black Level with minimum slope
0.1, linear Toning in Jₐ with the smoothstep fade from black, first-power Tone
tangent response and the reciprocal Compression law. Its ten independent
coordinates have measured neighbors on each side. Neither R01 nor A02 had
a fitted constant at a search boundary. The continuous placements underlying
both reached their iteration limits.

| Rounded landmarks | R01 | A02 |
|---|---|---|
| Tone shadows, midtones and peak in EV relative to 203 nits | −10, −2, +3 | −10, −2, +2.5 |
| Toning below white and highlights in EV relative to 203 nits | −7.5, −3.5, −2, +1 | −7, −3.5, −2, +2.5 |
| Shadow Slope Transition | 90 Jₐ | 80 Jₐ |
| Black Level fade endpoint | 60 Jₐ | Tied to Tone midtones at −2 EV |
| Compressed Saturation Pivot | 0.50 | 0.50 |

On the 512 chart, R01 improved photo-weighted error by 3.099% and increased
uniform error by 13.382%. The largest increase was uniform direct 2383.
The signed AP1 samples accounted for 11.39% of that grade's uniform mass.
Their contribution rose from 32.95 to 51.82 ΔE² as the full grade rose
from 44.45 to 62.57. A02 improved photo-weighted error by 3.601% and
increased uniform error by 5.867%. Its largest regression was uniform open
Fuji. A02 refitted the R02 layout with standard Linear Exposure and a wider
Tone tangent. It kept R02's seven independent rounded constants.

Among the sound rounded fits, R01 also had the lowest raw 256 mean ΔE²
(11.2638). A05 had the lowest raw 512 mean (81.2605). The fresh F9-044
reference scored 12.0702 and 78.8918 respectively.

R02 used rational Black Level and a common −2 EV point for both midtones and
the Black fade. Tone and Toning shared +2.5 EV for their high points. The
transition was 80 Jₐ. Validation improved 3.59% with photo weights and worsened
9.59% under uniform weights. Uniform open Fuji accounted for the largest
regression. Its signed AP1 contribution to ΔE² grew from 197.97 to 284.87
while the full score grew from 219.69 to 303.12. Neither wider Linear Exposure
nor wider Tone tangent passed its matched reversion check.

The fixed reference remains a comparison point. Its fresh photo-weighted
Fuji EV−1 display winner failed the open round-trip check on 4 of 65,261
samples, reaching 6.79 × 10⁻⁸ against the 10⁻⁸ tolerance. All four misses were
finite. This report leaves the threshold unchanged.

### Concluding A02 optimization

The A02 layout in the landmark study came from a placement with extended
Linear Exposure. This study optimizes the placement again with the standard
Linear Exposure range. It keeps the entire Linear matrix, the six-anchor
Warp, exact H–K Tone with Squared Follow, rational Black Level with a 0.1
minimum slope, linear Toning in Jₐ with the smoothstep fade, first-power
Tone tangent response, reciprocal Compression and the `XTBNSCE` order.
Each design has 62 open and 66 display controls.

| Family | Tone peak and Toning highlights | Independent constants | Tone tangent range |
|---|---|---:|---|
| A02-S2, S3, S4 | Shared | 7 | ±2, ±3, ±4 stops |
| A02-I2, I3, I4 | Independent | 8 | ±2, ±3, ±4 stops |

Tone Midtones, Toning Midtones and the Black Level fade share one value.
White stays at 203 nits. Each family starts at the original A02 placement
and seven deterministic perturbations. After 350 steps per seed, continue
the best two for up to 2,400 more steps each. Expand artificial search limits
once where possible. Exclude any refinement with a remaining boundary hit,
including the hard 100 Jₐ Shadow Slope Transition ceiling.

Use the same training-only grouped search, grid increments and two-sided
neighbor requirement as the F9 landmark study. Also remeasure the original
A02 and R01 grids. Compare the grouped and directly rounded choices with
32 starts × 750 steps on the 256 chart. Advance the lower relative holdout
loss in each family. The final comparison uses 64 starts × 1,500 steps on
each grade and weighting with matched starts. Fit every narrower tangent
range on the same grid. Identical designs share a full-budget fit. A narrower
control can compete only if the independent search also selected it.

Only the original A02 and the optimized A02 families compete. F9-044 and
R01 provide benchmarks. Apply the F9 numerical, error and work limits above.
Wider tangent ranges must improve on ±2 by at least 0.5% on each chart.
The ±4 versus ±3 comparison is descriptive. Among passing fits within 1%
of the best 256 holdout loss ratio, prefer fewer constants, a narrower
tangent range, lower relative work and then lower loss. If none qualify,
retain the numerically sound rounded A02 candidate with the lowest relative
256 holdout error for research. Report the 512 minimum and both raw ΔE²
minima separately. The signed AP1 breakdown explains the change in validation
loss. All supported samples count in the decision.

```sh
buck2 --isolation-dir balance build --remote-only //libraries/perceptual-grade-lut-fit:a02-final-study \
  --out libraries/perceptual-grade-lut-fit/results/control-study/a02-final-study
buck2 --isolation-dir balance build --remote-only '//libraries/perceptual-grade-lut-fit:a02-final-browser[html]' \
  --out libraries/perceptual-grade-lut-fit/results/control-study/a02-final-study/index.html
buck2 --isolation-dir balance test --remote-only //libraries/perceptual-grade-lut-fit:a02_portfolio_tests \
  //libraries/perceptual-grade-lut-fit:a02_report_tests //libraries/perceptual-grade-lut-fit:a02_final_tests \
  //libraries/perceptual-grade-lut-fit:a02_browser_tests \
  //libraries/perceptual-grade-lut-fit:publish_test
```

The local `selected.json` records the decision, rounded landmarks, native
coordinates and settings for all 18 fits. Read `leaders.json` for both charts,
`summary.md` for the comparisons and `report.json` for per-grade results,
search history, convergence and numerical checks. The A02 explorer supports
direct comparisons against any fitted model. The combined page can reuse
both completed F9 reports by adding `-c lut_fit.f9_frozen_reports=true` to
the browser, test and publication commands. This reads the historical
`report.json` files in `results/control-study/f9-{landmark,transition}-study/`
only when building the historical page. Add `-c lut_fit.a02_frozen_report=true`
to reuse the completed A02 report and selection for the historical browser
and integration test. Building `:a02-final-study` itself still uses the
original search.

#### Historical A02 decision at +2.5 EV

The original optimization retained `a02_model.A02` with shared highlights
at +2.5 EV (1,148.34 nits). Its integration test checks the historical
design and all 18 decoded settings against that study. The results in
this section belong to that placement.

The 48 placement seeds produced 12 refinements. Both shared ±2 refinements
needed a wider peak search. One stopped without taking a step and the other
won on training loss. Four of the six chosen refinements reached 2,400 steps.
The grid search screened 4,175 proposals and refitted 708 on sampled colors.
Five direct snaps lacked two-sided support, including one that reached the
100 Jₐ ceiling. For S2 the supported direct snap and grouped grid agreed.
Six rounded choices and F9-044 reached the 32-start comparison.
The 17 full-budget designs used 19,584 starts across all grades and objectives.

| Competing model | 256 mean | 512 mean | Worst 512 | Numerical checks |
|---|---:|---:|---:|---|
| **A02** | **−3.503%** | **+1.133%** | +25.749% | Pass |
| A02-S2 | −2.682% | +1.967% | +28.305% | Pass |
| A02-S3 | −3.218% | +0.123% | +12.997% | Hue and Density |
| A02-S4 | −3.804% | +5.086% | +61.259% | Round trip, Hue and Density |
| A02-I2 | −3.682% | +1.695% | +26.819% | Round trip |
| A02-I3 | −4.384% | +1.390% | +16.170% | Round trip, Hue and Density |
| A02-I4 | −4.601% | +2.046% | +15.159% | Round trip, Hue and Density |

No candidate passed every gate. A02 led the two numerically sound candidates
in relative and raw mean ΔE² on both charts. Its raw scores were 11.54806
on 256 and 84.84792 on 512. It passed all 1,172,356 open round trips, with
a maximum error of 5.06 × 10⁻⁹. F9-044 repeated its four round-trip misses.
A02 improved on R01 by 3.168% in the direct 512 comparison and gave up
0.420% on 256. Independent highlights helped on the holdout, but all three
fits failed open round trips. S3 missed five synthetic Hue and Density probes
on uniform open Fuji, with maximum error 2.26 × 10⁻⁸.

The selected Tone destinations are −10, −2 and +2.5 EV relative to 203 nits.
Toning uses −7, −3.5, −2, 0 and +2.5 EV. Black Level fades at the common
−2 EV midtone (58.38229 Jₐ). Shadow Slope Transition is 80 Jₐ and compressed
Saturation Pivot is 0.50. All seven independent coordinates have two measured
neighbors. The ±4 tangent avoided slider hits, compared with one hit at ±3
and seven at ±2 on the same grid. Both narrower fits failed the Hue and
Density check. The ±4 range only improved on ±2 by 0.081% on 256 and
0.364% on 512, below the 0.5% requirement on each chart.

The 512 mean exceeded the 1% limit. Photo weighting improved 3.601% and
uniform weighting regressed 5.867%. The largest regression was uniform open
Fuji, above the 5% limit. Its signed AP1 contribution rose from 197.97 to
255.78 ΔE² while the full score rose from 219.69 to 276.26. Across all nine
grades the uniform comparison improved 4.196% if signed AP1 was excluded.
The official scores keep those pixels.

Two narrower controls illustrate why the decision distinguishes comparison
fits from independently selected grids. S4 refitted at ±3 had the best sound
relative 256 score across all 17 rows (−3.911%) but regressed 2.228% on 512.
S3 refitted at ±2 had the lowest sound raw 512 mean (83.97579), with a
69.926% regression on uniform direct 2383. Neither grid won the search at
that narrower range.

#### Scale of the control studies through the historical A02 comparison

| Study entries | Screened | Optimized | Fitted on the full training split |
|---|---:|---:|---:|
| Early controls through hue placement | 258 | 258 | 258 |
| Stage orders, including split passes | 41,552 | 1,798 | 85 |
| Other control alternatives | 234 | 234 | 234 |
| Warp interpolation and two exact Tone controls | 962 | 962 | 67 |
| One-pass Toning and Tone families | 229 | 229 | 229 |
| F9 landmarks and slope study | 75 | 75 | 75 |
| A02 final comparison | 17 | 17 | 17 |
| **Total** | **43,327** | **3,573** | **965** |

These are entries in the main comparisons. Benchmarks can recur across
studies and distinct orderings can be mathematically equivalent. Each
entry counts once across grades, weighting schemes, starts, budget increases
and lookup-table deployments within its study. The early count combines
the two source charts. The stage-order count takes the union of schedule
IDs in the two searches. Of 768 initial and 1,536 paired short fits, 506
IDs overlap. Of 49 initial and 48 paired full fits, 12 overlap. The other
control alternatives exclude the 49 pure order entries in the 283-design
comparison. The tally excludes solver comparisons, ad hoc runs and internal
grid searches. The F9 and A02 rounding passes alone screened another
25,796 grid proposals.

## A02 with 1,000-nit Shared Highlights

The standard model `A02_FINAL = A02_1000` fixes the Tone peak and Toning Highlights to the same
neutral lightness at 1,000 nits, about +2.30045 EV relative to 203 nits.
The value is specified in nits and bypasses the half-stop placement search.
The Highlights source remains adjustable and resets to 1,000 nits.
The standard keeps A02's ±4-stop Tone Tangent range and 80 Jₐ Shadow
Slope Transition. All other landmarks, ranges and curves also follow A02.

The nine grades each have two independent fits. Scaled L-BFGS uses 64
starts and up to 1,500 iterations for each fit. The photo and uniform fits
both use only the 256 training split. All 18 winners are frozen before
scoring the 512 validation chart. The comparison reports the raw mean ΔE²
and the mean of the 18 within-fit percentage changes separately.

### Numerical soundness

The standard model uses a round-trip tolerance of 2 × 10⁻⁸. The original
landmark studies retain their 10⁻⁸ tolerance. The FP64 checks run on every retained 256
chart color, including holdout pixels and those with zero photo weight.
Each reversible stage also receives signed stress probes near joins,
boundaries and neutral colors. The numerical verdict requires all 18 fits
to pass every check. Model adoption and fit quality are separate decisions.

| Check | Requirement |
|---|---|
| Open AP1 grade and each reversible stage | Maximum component error `abs(recovered − input) / (1 + abs(input))` at most 2 × 10⁻⁸, with finite results and an analytic inverse |
| Warp | Certified geometry, one positive hue winding, positive gains and bounded exposure |
| Hue and Density, Exposure | Relative H–K brightness drift and normalized direction drift respectively at most 10⁻¹⁰ |
| Tone | Exact signed landmarks and terminal continuation within 10⁻⁸, finite positive slopes |
| Black Level | Measured minimum slope agrees with the analytic bound and stays at or above 0.1 |
| Display Output | Nonnegative channels, preserved positive peak and neutral axis within 10⁻¹⁰, finite gradients |

Output limits the gamut and has no unique inverse. It is checked only in
the forward direction. Passing these checks establishes numerical evidence
for the tested settings and samples. Other settings can still fail.

At 2 × 10⁻⁸, 17 of the 18 winners pass. The uniformly weighted open Fuji
8547 fit exceeds the limit on 38 of 1,172,356 AP1 round trips across the
study and on 10 synthetic Hue/Density probes. Maximum normalized errors
are 4.006 × 10⁻⁷ and 9.390 × 10⁻⁸ respectively. The strict numerical
gate therefore fails. `A02_1000` remains the selected standard.

### Reproduce the validation

The validation uses the [nine returns on each chart](#grading-the-independent-validation-chart)
and the local photos for the 512 weight profile. The preset library itself
requires no private data.

```sh
buck2 --isolation-dir balance build --remote-only \
  //libraries/perceptual-grade-lut-fit:a02-1000-validation \
  --out libraries/perceptual-grade-lut-fit/results/control-study/a02-1000-validation
buck2 --isolation-dir balance test --remote-only //libraries/perceptual-grade-lut-fit:a02_validation_tests
```

Add `-c lut_fit.a02_frozen_report=true` to the build to include the
historical +2.5 EV results from `results/control-study/a02-final-study/report.json`.
The comparison replays all 18 archived settings on the current inputs and
checks that their original scores reproduce. The 1,000-nit fits and
numerical tests run independently of that archive. Read `summary.md` for
per-stage maximum errors, failures and per-grade scores. The accompanying
`report.json` includes exact optimizer coordinates, native settings and
the complete numerical diagnostics.

To recheck numerical tolerances without fitting again, save the full
scoring output first. The replay verifies the chart and fitted losses
and recomputes all numerical screens from the saved coordinates.

```sh
buck2 --isolation-dir balance build --remote-only \
  '//libraries/perceptual-grade-lut-fit:a02-1000-final-0-score[result]' \
  --out libraries/perceptual-grade-lut-fit/results/control-study/a02-1000-fits.json
buck2 --isolation-dir balance build --remote-only -c lut_fit.a02_frozen_1000=true \
  //libraries/perceptual-grade-lut-fit:a02-1000-validation \
  --out libraries/perceptual-grade-lut-fit/results/control-study/a02-1000-validation
```

The optional `:a02_1000_gate` test enforces the numerical verdict and
fails if any winner exceeds its tolerance. It accepts the same replay flags.

### Recheck all six A02 refinements

The numerical review replays all 144 winners across the standard,
the original +2.5 EV model and the six refinements. It applies the
standard's current round-trip tolerance to all eight models. It verifies
the original scores, keeps the previous rankings intact and reports
matched quality changes against both F9-044 and the standard.

```sh
buck2 --isolation-dir balance build --remote-only \
  -c lut_fit.a02_frozen_report=true -c lut_fit.a02_frozen_1000=true \
  //libraries/perceptual-grade-lut-fit:a02-numerical-review \
  --out libraries/perceptual-grade-lut-fit/results/control-study/a02-numerical-review
```

### Historical review at 10⁻⁷

This earlier review used a looser tolerance than the current standard.
At 10⁻⁷ all individual stages passed for all eight models. The remaining
failures occurred in the complete open AP1 round trip. The two score columns
give the mean matched modCAM16 UCS ΔE² over the 18 frozen winners.

| Model | Passing fits | Failed AP1 samples | 256 holdout | 512 validation |
|---|---:|---:|---:|---:|
| A02-1000 (standard) | 17/18 | 12 | 11.52838 | 87.01642 |
| A02 (+2.5 EV) | 18/18 | 0 | 11.54806 | 84.84792 |
| S2 | 18/18 | 0 | 11.71511 | 86.04372 |
| S3 | 18/18 | 0 | 11.54914 | 83.60721 |
| S4 | 17/18 | 44 | 11.34912 | 90.27963 |
| I2 | 17/18 | 1 | 11.33968 | 86.17276 |
| I3 | 16/18 | 114 | 11.06927 | 83.98632 |
| I4 | 17/18 | 115 | 10.98145 | 85.46886 |

S3 was the only refinement that gained a numerical pass at 10⁻⁷. Its maximum
Hue/Density error of 2.262 × 10⁻⁸ exceeds the current tolerance.
Among the three models that passed at 10⁻⁷,
the original A02 has the lowest 256 loss and S3 has the lowest 512 loss.
S3 uses 812-nit Shared Highlights, a ±3 tangent range and a 75 Jₐ Shadow
Slope Transition. Its mean matched 512 change against F9-044 is +0.123%.
Its worst regression is +12.997% on uniform Kodak 5219 EV−2 with 2383.
Every model exceeds the +5% per-fit limit on at least one validation fit.

