# Perceptual Grade LUT fitter

Fit Perceptual Grade controls to a private 140lab repair of the Kodak 2383 print-look LUT. The default objective weights the 35,937 vertices of the Cineon / Rec.709 D65 lattice by their use in photographs. The tracked photo_weights.npz supplies those weights. [140lab](https://140lab.top)

## Run a fit

Place Rec709_Kodak_2383_D65_repaired.cube in this directory. Buck sends this ignored input to the configured Linux x86-64 remote executor and records its SHA-256. The fitter also uses the packaged photo profile, so the source photographs are not needed for a fit.

    buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit --show-output
    buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-linear-tone --show-output
    buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit-full --show-output
    buck2 test --remote-only //libraries/perceptual-grade-lut-fit:tests

The targets fit Linear, Linear plus Tone, and the full 66-control Grade respectively. A fit writes a private output directory containing the generated .cube, report.json, and residuals.npy. The report records each start, native settings and gradients, fixed settings, independent replay scores, solver termination, ΔE statistics, and transform provenance. Residuals contain 35,937 float64 triples in cube row order, with candidate-minus-target J′, a′, b′. Their weighted mean squared norm is the replay loss.

The full fit uses horizontal output gamut limiting by default, with ACEScg AP1 selected. Its fixed run-level options can also be selected directly through the runner.

    buck2 run --remote-only //libraries/perceptual-grade-lut-fit:runner --       --cube libraries/perceptual-grade-lut-fit/Rec709_Kodak_2383_D65_repaired.cube       --output-dir /tmp/grade-fit       --variant full --limit-to-gamut --gamut rec2020

Use --no-limit-to-gamut to preserve signed output values, or select ap1, rec2020, or rec709. Gamut options affect only the full fit. The chosen boundary remains fixed throughout each fit. --profile uniform selects equal vertex weights instead of the packaged photographic profile. --starts and --workers can reduce or distribute a run.

## Full Grade controls

The fit optimizes 66 controls. Linear and Tone contribute 14, Warp contributes 37, and Adaptance and Appearance contribute 15. Peak Nits is fixed at 1000, reference white at 203 nits, Tone H–K influence at 1, Tone Input White at 203 nits, Adaptance Saturation Gain at 1, and direction at Forward.

Each Warp anchor is at 30°, 90°, 150°, 210°, 270°, or 330° in the modCAM16 opponent plane. Hue interpolation wraps between 330° and 30°. The Warp fit includes Exposure, Exposure Bend, radial Spread and Hue Offset, perpendicular Spread and Hue Offset at every anchor, plus a shared Half-Influence Saturation for Exposure.

| Warp control | Count | Range | Default |
| --- | ---: | --- | ---: |
| Exposure | 6 | −0.5 to +0.5 stops | 0 |
| Exposure Bend | 6 | 0.35 to 1.00 saturation | 0.50 |
| Radial Spread | 6 | −100% to +150% | 0% |
| Radial Hue Offset | 6 | −180° to +180° | 0° |
| Perpendicular Spread | 6 | −95% to +150% | 0% |
| Perpendicular Hue Offset | 6 | −90° to +90° | 0° |
| Half-Influence Saturation | 1 | 0.05 to 1.00 | 0.25 |

At each input hue, Exposure Bend sets the modCAM16 saturation where the change in exposure effectiveness is strongest. At 0.50 the base curve is unchanged. Moving the pivot inward increases the middle-saturation exposure influence. Moving it outward reduces influence and can reverse it. The effective exposure weight is zero at neutral and approaches one at high saturation. Exposure and Bend interpolate separately between adjacent hue anchors. Bend has no effect when Exposure is zero.

For incoming saturation S = C / |J_A|, shared half-influence saturation h, and interpolated Bend pivot r, the exposure weight follows these equations.

    F(x) = S² / (S² + x²)
    w    = F(h) + 8 × (0.50 − r) × F(r) × (1 − F(r))
    gain = 2^(Exposure × w)

At zero lightness, chromatic colors receive full exposure effectiveness. At exact neutral, the gain is one. The curve approaches one as saturation increases, while Bend changes its middle shape.

The fitter optimizes a differentiable full-lattice objective and admits only Warp settings that pass the reference model's six-sector invertibility certificate. Tone landmarks remain strictly increasing. The fitted output gamut is a run-level boundary option, not an optimized control.

## Output behavior

The full-fit Output stage converts physical cone responses to linear XYZ D65 and optionally limits them horizontally to the selected RGB cube. The selected RGB channels use a [0,1024]³ boundary. ACEScg AP1 is the default. Rec.2020 and Rec.709 use D65. With limiting enabled, nonpositive lightness maps to black, lightness at or above cube white maps to cube white, and chroma between them is capped at fixed lightness along each hue ray. With limiting disabled, signed values pass through. The fitter does not optimize output chroma compression, output slope, or hue-specific focus controls.

## Contribution study

    buck2 build --remote-only //libraries/perceptual-grade-lut-fit:contribution-study --show-output

The private target fits all 64 subsets of the six stages and measures each control family's contribution with the other families adjustable. The family comparisons include Warp Exposure and Warp Exposure Bend, including a tied-exposure comparison. The report includes stage Shapley credit, family knockouts, paired marginal costs, four matched starts, and off-grid diagnostics against tetrahedral interpolation of the encoded Kodak LUT. Locked controls use the current product's reset values.

## Signal path and objective

Input triples are standard Kodak Cineon values on a Rec.709 D65 lattice. They are decoded to scene-linear Rec.709 and converted through XYZ D65 to ACEScg. Linear applies its XYZ matrix, Warp deforms the opened grading chart and applies hue-dependent saturation-weighted exposure, Tone applies black compression and its four-landmark remap, Adaptance interpolates tonal a/b targets, and Appearance shapes saturation contrast and tonal chroma. Output applies the optional horizontal gamut limiter.

The objective compares the full fit with the encoded LUT using squared Euclidean Hellwig 2022 J′a′b′ distance. Independent replay uses NumPy reference Grade math and the pinned OCIO 2.5 ACEScg display processor. Each exported cube is read back and checked against its replay loss.

The solver uses JAX float64 gradients and a certificate-constrained projected limited-memory BFGS search for the full fit. It records rejected uncertified proposals and the best finite replay result. The Linear and Linear-plus-Tone fits use bounded L-BFGS-B.

## Photo weights

Place scene-linear Rec.2020 D65 OpenEXRs with HALF R, G, and B channels in the ignored photos/ directory. Each photograph contributes equal total weight across five exposure samples. Tetrahedral interpolation distributes sample mass among the four surrounding lattice vertices. Unvisited vertices retain zero weight.

Regenerate the tracked profile from all source photographs by running the following command.

    buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:weights-all-photos[profile]'       --out libraries/perceptual-grade-lut-fit/photo_weights.npz

The fitter normalizes profile weights in float64. The fit runner accepts --profile uniform for equal weights or --profile PATH for a supplied profile.

## Historical output comparison

The earlier fitter explored output compression, slope, and focus controls. That output design has been retired. Its measurements and recipes are not part of the current fit targets or current Output implementation. The full fit now places exposure shaping in Warp and retains only optional horizontal gamut limiting at Output.
