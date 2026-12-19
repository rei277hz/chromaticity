# Perceptual Grade LUT fitter

Fit Perceptual Grade to a scene-linear XYZ D65 chart graded in another application or to the Kodak 2383 display LUT. Both workflows use photographic weights. Run Buck2 commands from the repository root.

## Grade a chart in another application

Generate one reusable 256×256 chart. Buck2 builds the same source, metadata and pixel split for each fit using the [grading image study](../grading-image-study/README.md#generate-a-chart) generator.

```sh
buck2 build --remote-only '//libraries/grading-image-study:appearance_space_volume_256[image]' \
  --out /tmp/grade-source.exr
```

1. Open the EXR as raw data. R stores X, G stores Y and B stores Z in scene-linear CIE XYZ D65. White has Y = 1 at 203 nits. If the grading tool needs another working space, convert explicitly and return to XYZ D65 before writing.
2. Apply a deterministic per-pixel grade. Preserve negative and above-one values throughout exchange. Disable automatic color conversions, display transforms, spatial filters, grain, resizing and flips. Pixel position identifies each input color. An EXR with the correct dimensions can still have the wrong pixel order or color encoding.
3. Export a single-part EXR to `libraries/perceptual-grade-lut-fit/grades/film.exr`. Choose a short filename suitable for a Buck target. Use lossless FLOAT RGB where possible. HALF also works, with less precision. Optional alpha is ignored. Both windows must match the source, all RGB values must be finite and every channel must cover the full image. Stripped color tags are accepted. Conflicting tags produce a warning and never trigger conversion.
4. Fit that look in either mode using the same returned scene-linear EXR. Leave ACES off when exporting. The ignored `grades/` directory can hold many looks. Only the selected file goes to the configured remote executor.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-xyz-film --show-output
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-aces-film --show-output
```

| Mode | Optimized sliders | Signal compared in modCAM16 UCS |
| --- | --- | --- |
| `xyz` | 65 through Appearance, Limit to Gamut off | Signed linear XYZ D65 from Grade and the returned EXR |
| `aces` | All 72, including CMY Output in AP1 | Both scenes through the ACES 2.0 SDR 100-nit Rec.709 view, then display-linear Rec.709 |

The fitter converts XYZ D65 to ACEScg with Bradford adaptation. Only the candidate runs through Perceptual Grade. ACES scoring uses the pinned OCIO processor for the target and independent replay. Open scoring uses the signed physical modCAM16 response. Both use D65 with a 203-nit reference, full adaptation, dark surround, L_A = 20.3 and Y_b = 10. Lightness is compressed as `J′ = 1.7 J_A / (1 + 0.007 |J_A|)` and chroma as `C′ = (2.4 / 0.098) log1p(0.098 C)`, preserving hue.

### Read a fit

One half of each sampling region goes to the optimizer and the other half stays unseen until selection finishes. Each half has 16,384 AP1 reference colors, 13,107 extended AP1 colors and 3,277 extended AP0 colors. The objective is the photo-weighted mean squared Euclidean ΔE in J′a′b′. Independent replay on the fitting half chooses among 128 deterministic starts and exact reset. For a quick trial add `-c perceptual-grade-lut-fit.starts=1` to the build command. Use the default search for comparisons.

| Buck subtarget | File | Contents |
| --- | --- | --- |
| `[report]` | `report.json` | Native sliders in `best.settings`, fixed settings, solver diagnostics, scoring and weight provenance |
| `[image]` | `fitted.exr` | All 65,536 fitted scene XYZ colors in the original pixel order. ACES mode includes Grade Output and stops before the display transform |
| `[residuals]` | `residuals.npy` | Float64 array of shape (256, 256, 3) with independent replay minus target in J′, a′, b′ |

Start with `best.holdout.weighted` to judge the match on unseen colors. Compare it with `best.fit.weighted` and `reset.holdout.weighted`. Each reports squared loss, mean, p95 and maximum ΔE. A null `best.start` means reset won. Check the unweighted and per-region scores for errors on rare colors, including those with zero photo weight. `exported_exr` records the effect of float32 rounding on replay.

### Chart photo weights

The tracked `chart_photo_weights.npz` uses all 26 linear Rec.2020 D65 photographs. Each image has equal mass, divided equally among pixels. Exposures at −2, −1, 0, +1 and +2 stops get 10%, 20%, 40%, 20% and 10%. Each exposed color contributes to the four nearest source colors by inverse squared signed modCAM16 UCS distance, separately in each half. Exact hits get the entire mass. Both modes share this distribution. Unvisited colors have zero weight. A missing profile or chart fingerprint mismatch fails the fit.

The current profile reaches 25,663 fitting and 25,633 holdout pixels. Mass concentrates on a small subset. Effective sample counts, computed as `1 / sum(w²)` for normalized weights, are 50.0 and 36.2 respectively. The mean distances from exposed photos to the nearest chart colors are 8.16 and 6.43 ΔE. These measure source coverage, independent of any grading result.

Only regeneration needs the original photos under `photos/`. To rebuild the chart profile or run the chart tests, use the following targets.

```sh
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:weights-chart[profile]' \
  --out libraries/perceptual-grade-lut-fit/chart_photo_weights.npz
buck2 test --remote-only //libraries/grading-image-study:cube_chart_tests \
  //libraries/perceptual-grade-lut-fit:chart_tests
```

## Fit Kodak 2383

The private [140lab](https://140lab.top) repair of the Kodak 2383 print-look LUT already supplies display codes. Its default objective weights the 35,937 vertices of the Cineon / Rec.709 D65 lattice by their use in photographs. The tracked photo_weights.npz supplies those weights.

Place Rec709_Kodak_2383_D65_repaired.cube in this directory. Buck sends this ignored input to the configured Linux x86-64 remote executor and records its SHA-256. The fitter also uses the packaged photo profile, so the source photographs are not needed for a fit.

    buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit --show-output
    buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-linear-tone --show-output
    buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-full --show-output
    buck2 test --remote-only //libraries/perceptual-grade-lut-fit:tests

The targets fit Linear, Linear plus Tone, and the full 72-control Grade respectively. A fit writes a private output directory containing the generated .cube, report.json, and residuals.npy. The report records each start, native settings and gradients, fixed settings, independent replay scores, solver termination, ΔE statistics, and transform provenance. Residuals contain 35,937 float64 triples in cube row order, with candidate-minus-target J′, a′, b′. Their weighted mean squared norm is the replay loss.

The full fit uses RGB deficit compression by default, with ACEScg AP1 selected. Its fixed run-level options can also be selected directly through the runner.

    buck2 run --remote-only //libraries/perceptual-grade-lut-fit:runner --       --cube libraries/perceptual-grade-lut-fit/Rec709_Kodak_2383_D65_repaired.cube       --output-dir /tmp/grade-fit       --variant full --limit-to-gamut --gamut rec2020

Use --no-limit-to-gamut to preserve signed output values, or select ap1, rec2020, or rec709. Gamut options affect only the full fit. --profile uniform selects equal vertex weights instead of the packaged photographic profile. --starts and --workers can reduce or distribute a run.

## Full Grade controls

The fit optimizes 72 controls. Linear and Tone contribute 14, Warp contributes 31, Adaptance and Appearance contribute 20, and Output contributes seven. Peak Nits is fixed at 1000, reference white at 203 nits, Tone H–K influence at 1, Tone Input White at 203 nits, Adaptance Saturation Gain at 1, and direction at Forward.

Each Warp anchor is at 30°, 90°, 150°, 210°, 270°, or 330° in the modCAM16 opponent plane. Hue interpolation wraps between 330° and 30°. The Warp fit includes Exposure, radial Spread and Hue Offset, perpendicular Spread and Hue Offset at every anchor, plus a shared Half-Influence Saturation for Exposure.

| Warp control | Count | Range | Default |
| --- | ---: | --- | ---: |
| Exposure | 6 | −0.5 to +0.5 stops | 0 |
| Radial Spread | 6 | −100% to +150% | 0% |
| Radial Hue Offset | 6 | −180° to +180° | 0° |
| Perpendicular Spread | 6 | −95% to +150% | 0% |
| Perpendicular Hue Offset | 6 | −90° to +90° | 0° |
| Half-Influence Saturation | 1 | 0.05 to 1.00 | 0.25 |

For incoming saturation S = C / |J_A| and shared half-influence saturation h, the exposure weight follows these equations.

    F(x) = S² / (S² + x²)
    w    = F(h)
    gain = 2^(Exposure × w)

At zero lightness, chromatic colors receive full exposure effectiveness. At exact neutral, the gain is one. The curve approaches one as saturation increases.

The fitter optimizes a differentiable full-lattice objective and admits only Warp settings that pass the reference model's six-sector invertibility certificate. Tone landmarks remain strictly increasing. The selected RGB space and the Limit to Gamut switch stay fixed throughout each fit.

The **Rational Chroma Slope** family finishes Appearance. Chroma Compression Strength defaults to 0, Saturation Knee to 0.65 on the compressed Appearance Distribution scale (maximum 0.95), Compression Slope to 0, and Shadow and Highlight Slope Transition to 10 and 985. The unit-box mapping keeps the absolute slope times the decoded knee at or below 0.90 and separates the transitions by at least one lightness unit.

## Output behavior

The full fit decodes the physical chart once and applies Output in the selected
linear RGB space. ACEScg AP1 is the default. Rec.2020 and Rec.709 use D65.
The Linear + Tone variant uses reset AP1 Output. Linear alone stays open.

Cyan, Magenta and Yellow control the red, green and blue deficits from the
brightest channel. Threshold defaults to 0.8 in [0, 1], Limit to 1 in [1, 2],
and shared Roll-off to 1.2 in [0.5, 4]. A Limit or Threshold of 1 clips
negative channels. Raising Limit above 1 with Threshold below 1 enables
a smooth shoulder. The positive peak remains unchanged, with no upper cap.
The seven controls form one optimized family. Earlier study results are
historical measurements and should not be used as current replay targets.

## Contribution study

    buck2 build --remote-only //libraries/perceptual-grade-lut-fit:contribution-study --show-output

The private target fits all 64 subsets of the six stages and measures each control family's contribution with the other families adjustable. The report includes stage Shapley credit, family knockouts, paired marginal costs, four matched starts, and off-grid diagnostics against tetrahedral interpolation of the encoded Kodak LUT. Locked controls use the current product's reset values.

## Signal path and objective

Input triples are standard Kodak Cineon values on a Rec.709 D65 lattice. They are decoded to scene-linear Rec.709 and converted through XYZ D65 to ACEScg. Linear applies its XYZ matrix, Warp deforms the opened grading chart and applies hue-dependent saturation-weighted exposure, Tone applies black compression and its four-landmark remap, Adaptance interpolates tonal a/b targets, Appearance applies saturation contrast, tonal chroma and the rational shoulder, and Output applies optional gamut compression and limiting.

The objective compares the full fit with the encoded LUT using squared Euclidean Hellwig 2022 J′a′b′ distance. Independent replay uses NumPy reference Grade math and the pinned OCIO 2.5 ACEScg display processor. Each exported cube is read back and checked against its replay loss.

The solver uses JAX float64 gradients and a certificate-constrained projected limited-memory BFGS search for the full fit. It records rejected uncertified proposals and the best finite replay result. The Linear and Linear-plus-Tone fits use bounded L-BFGS-B.

## Kodak photo weights

Place scene-linear Rec.2020 D65 OpenEXRs with HALF R, G, and B channels in the ignored photos/ directory. Each photograph contributes equal total weight across five exposure samples. Tetrahedral interpolation distributes sample mass among the four surrounding lattice vertices. Unvisited vertices retain zero weight.

Regenerate the tracked profile from all source photographs by running the following command.

    buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:weights-all-photos[profile]'       --out libraries/perceptual-grade-lut-fit/photo_weights.npz

The fitter normalizes profile weights in float64. The fit runner accepts --profile uniform for equal weights or --profile PATH for a supplied profile.

## Historical output comparison

The tracked `kodak-2383-study-67.json` records scores and provenance for an earlier study. The report compares those scores only when the target, photo weights, display transform, metric and off-grid sampling match. Current fits must also match the fitter’s control order and fixed settings.
