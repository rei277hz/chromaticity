# Perceptual Grade LUT fitter

Fit Perceptual Grade to a per-pixel grade made in another application. Choose the mode that matches the returned EXR. Both modes use the same source chart, photographic weights and modCAM16 UCS error metric. Run Buck2 commands from the repository root.

## Grade a chart in another application

Generate one reusable 256×256 chart. Buck2 builds the same source, metadata and pixel split for each fit using the [grading image study](../grading-image-study/README.md#generate-a-chart) generator.

```sh
buck2 build --remote-only '//libraries/grading-image-study:appearance_space_volume_256[image]' \
  --out /tmp/grade-source.exr
```

1. Open the EXR as raw data. R stores X, G stores Y and B stores Z in scene-linear CIE XYZ D65. White has Y = 1 at 203 nits. If the grading tool needs another working space, convert explicitly and return to XYZ D65 before writing.
2. Apply a deterministic per-pixel grade. Disable automatic color conversions, spatial filters, grain, resizing and flips. Preserve the pixel order. Each position identifies an input color.
3. Choose the comparison domain below. Save the finished target in that domain as `libraries/perceptual-grade-lut-fit/grades/<look>.exr`. Use a short name suitable for a Buck target. The ignored `grades/` directory can hold many looks. Only the selected file goes to the configured remote executor.

| Mode | Returned EXR and fitted EXR | Perceptual Grade candidate |
| --- | --- | --- |
| `xyz` | Scene-linear XYZ D65, including signed and above-one values | Fit 64 sliders through Appearance. Leave Limit to Gamut off and skip the display transform. |
| `aces` | Finished display-linear XYZ D65 with white Y = 1 | Fit all 71 sliders including CMY Output limited to AP1. Apply the ACES 2.0 SDR 100-nit Rec.709 BT.1886 view. |

The fitter reads the target XYZ values directly, with no gamut limiting, clipping or display transform. For a display look, include the intended display rendering in the grade. If starting with normalized BT.1886 codes, decode them to linear light and convert linear Rec.709 to XYZ D65 before writing the target. The candidate takes the source XYZ through Bradford adaptation to ACEScg and Perceptual Grade. In `aces` mode only, independent replay uses the pinned OCIO ACES view on that candidate, clamps the display codes to [0, 1], raises them to 2.4 and converts the resulting linear Rec.709 to XYZ D65. The exported EXR contains that final signal.

Use a single-part EXR with lossless FLOAT RGB where possible. HALF also works with less precision. Optional alpha is ignored. Both windows must match the source, all RGB values must be finite and every channel must cover the full image. Stripped color tags are accepted. Conflicting tags produce a warning and never trigger conversion. The fitter cannot infer the comparison domain or detect a change in pixel order.

For example, use `film.exr` for a scene look and `print.exr` for a display look. If you bracket the exposure during grading, return each variant as its own target. Each fit starts from the same unmodified source chart. These commands put the outputs under the ignored `results/` directory.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-xyz-film \
  --out libraries/perceptual-grade-lut-fit/results/film
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-aces-print \
  --out libraries/perceptual-grade-lut-fit/results/print
```

### Read a fit

Each sampling region splits evenly into fitting and holdout colors. Each half has 16,384 AP1 reference colors, 13,107 extended AP1 colors and 3,277 extended AP0 colors. Only positive-weight pixels among the 32,768 fitting colors influence the search and selection. Holdout results are computed after selection.

The objective is the photo-weighted mean squared Euclidean ΔE in J′a′b′. Both modes use D65 with a 203-nit reference, full adaptation, dark surround, L_A = 20.3 and Y_b = 10. Lightness is compressed as `J′ = 1.7 J_A / (1 + 0.007 |J_A|)` and chroma as `C′ = (2.4 / 0.098) log1p(0.098 C)`, preserving hue.

Independent replay on the fitting half chooses among 32 deterministic starts and exact reset. The first 16 starts are local, including reset and, for `aces`, a smooth Output shoulder with all three Limits at 1.25. The other 16 use wide Sobol samples with certified Warp geometry. Add `-c perceptual-grade-lut-fit.starts=128` to use 64 local and 64 wide starts, or `-c perceptual-grade-lut-fit.starts=1` to optimize from reset alone.

| Buck subtarget | File | Contents |
| --- | --- | --- |
| `[report]` | `report.json` | Native sliders in `best.settings`, fixed settings, solver diagnostics, scoring and weight provenance |
| `[image]` | `fitted.exr` | All 65,536 fitted XYZ colors in the target domain, in the original pixel order as FLOAT RGB |
| `[residuals]` | `residuals.npy` | Float64 array of shape (256, 256, 3) with independent replay minus target in J′, a′, b′ |

Start with `best.holdout.weighted` to judge the match on unseen colors. Compare it with `best.fit.weighted` and `reset.holdout.weighted`. Each reports squared loss, mean, p95 and maximum ΔE. A null `best.start` means reset won. The `exported_exr` section measures the effect of float32 rounding on replay.

Check `unweighted` for the full split, including colors with zero photo weight. The `unweighted_by_region` groups describe the source sampling regions. The `unweighted_by_target_region` groups describe the graded colors, using the same bins as the Kodak contribution study. Each reports count, mean and p95 ΔE, and mean signed ΔJ′ and ΔC′ (candidate minus target). Empty groups have count zero and null errors.

- Lightness bands split at J′ = 25, 50 and 75. Chroma bands split at C′ = 5 and 25. Each boundary belongs to the higher band.
- Hue sectors span 60° starting at 0°. Near neutrals with C′ < 5 have no hue assignment.
- Combined groups partition the split by lightness and chroma, plus hue for chromatic colors. Their labels contain commas, for example `J<25, C<5` and `0<=h<60, 25<=J<50, C>=25`.

### Standalone 2383 EV0 DCTL

With `grades/ev0-rgc-5219-ev0-rgc-2383fix.exr` in place, build the single-file Resolve grade from the EV0 display fit. Buck takes `best.settings` directly from the fit report. A cached fit can be reused. Changing the target or the search configuration can change the winning settings.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:dctl-2383-ev0 \
  --out libraries/perceptual-grade-lut-fit/results/Perceptual-Grade-2383-EV0.dctl
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:dctl-2383-ev0-test
```

Install only the generated `.dctl` in Resolve’s LUT folder and update the LUT list. It takes and returns **scene-linear XYZ D65** with white Y = 1 at 203 nits. It bakes all 71 fitted controls, including fractional Remap Fit and the CMY Output shoulder in AP1. There are no sliders or external includes.

The exporter checks Warp invertibility at full precision and after rounding to float32. If rounding crosses a sector boundary, it scales only Warp spreads and hue offsets toward identity by about 3.8 parts per million and checks again. The DCTL records the scale used. Export fails if the rounded controls still fail the check. The report and fitted EXR retain the original fit.

For the display match, follow this DCTL with the ACES 2.0 SDR 100-nit Rec.709 BT.1886 view. If the next node expects ACEScg, convert XYZ D65 to ACEScg with Bradford white adaptation first. The test checks the compiled DCTL against scene replay and applies the view separately to compare all 65,536 pixels with the fitted display EXR.

### Chart photo weights

The tracked `chart_photo_weights.npz` uses all 26 linear Rec.2020 D65 photographs. Each image has equal mass, divided equally among pixels. Exposures at −2, −1, 0, +1 and +2 stops get 10%, 20%, 40%, 20% and 10%. Each exposed color contributes to the four nearest source colors by inverse squared signed modCAM16 UCS distance, separately in each half. Exact hits get the entire mass. Both modes share this distribution. Unvisited colors have zero weight. A missing profile or chart fingerprint mismatch fails the fit.

The current profile reaches 25,663 fitting and 25,633 holdout pixels. Mass concentrates on a small subset. Effective sample counts, computed as `1 / sum(w²)` for normalized weights, are 50.0 and 36.2 respectively. The mean distances from exposed photos to the nearest chart colors are 8.16 and 6.43 ΔE. These measure source coverage, independent of any grading result.

Only regeneration needs the original photos under `photos/`. To rebuild the chart profile or run the fitter and chart tests, use the following targets.

```sh
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:weights-chart[profile]' \
  --out libraries/perceptual-grade-lut-fit/chart_photo_weights.npz
buck2 test --remote-only //libraries/grading-image-study:cube_chart_tests \
  //libraries/perceptual-grade-lut-fit:chart_tests //libraries/perceptual-grade-lut-fit:tests
```

## Full Grade controls

Both modes optimize 14 Linear and Tone controls, 31 Warp controls, and 19 Adaptance and Appearance controls. The display fit adds seven Output controls. Peak Nits is fixed at 1000, reference white at 203 nits, Tone H–K influence at 1, Tone Input White at 203 nits, Adaptance Saturation Gain at 1, and direction at Forward.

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

The **Rational Chroma Slope** family finishes Appearance. Chroma Compression Strength defaults to 0, Saturation Knee to 0.65 on the compressed Appearance Distribution scale (maximum 0.95), Compression Slope to 0, and Shadow and Highlight Slope Transition to 10 and 985. The unit-box mapping keeps the absolute slope times the decoded knee at or below 0.90 and separates the transitions by at least one lightness unit.

## Output behavior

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
