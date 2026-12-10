# Perceptual Grade LUT fit

This benchmark fits the nine continuous controls of the DCTL Linear stage to a Kodak 2383 print-look LUT. Each loss evaluation compares all 35,937 stored vertices of a 33³ red-fastest lattice with equal weight. The benchmark assigns Rec.709 primaries at D65 to the Cineon input, whose gamut is unspecified in the purchased LUT.

## Run

Linux x86-64 with Buck remote execution is the supported environment. Synthetic tests use generated data. For the purchased fit, put the private file `Rec709_Kodak_2383_D65_repaired.cube` in this directory. The named fit target sends the file to the configured remote executor as an input.

```sh
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:tests
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit --show-output
```

The fit writes three files.

- `report.json` — reset and best observed continuous losses, nine physical settings, gradients in native slider units, per-start convergence and independent OCIO replay scores, ΔE statistics, and timing.
- `linear.cube` — the fitted Cineon/Rec.709 to display-encoded Rec.709 gamma 2.4 transform, emitted from the independent replay.
- `residuals.npy` — float64 array with shape `(35937, 3)`. Each row is the fitted minus purchased color in J′, a′, b′. The red input index varies fastest. The squared row norms average to the reported loss.

The input is the private 140lab repair of the Resolve LUT. The fit action records its SHA-256. [140lab](https://140lab.top)

## Signal path

For each input triple `(r,g,b)/32`, decode standard Kodak Cineon (95 black, 685 reference white, 300 ten-bit codes per decade) to scene-linear Rec.709, including signed sub-black and above-white samples. Convert through XYZ D65 with Bradford adaptation to ACEScg, using the ACES white. This is the inverse of the source preparation for the purchased LUT. Its stored output gives the target display code directly.

On the candidate branch, take that ACEScg source into XYZ D65, apply Grade's Linear matrix, and return to ACEScg. A unit scene white at the Grade boundary represents 203 cd/m². Use the ACES 2.0 SDR 100-nit Rec.709 rendering and BT.1886 display. The fixed view clamps AP1 to [0,1024] on entry and rendered linear Rec.709 to [0,1] on output. The differentiable path uses the repository's OCIO-derived Rec.709 profile and computes the loss in display light. Replay uses the NumPy reference matrix and the complete ACEScg display/view processor in the pinned OCIO 2.5 ACES CG config.

Decode target and replay display codes with gamma 2.4. In Hellwig's 2022 appearance model use adopted white D65 at Y=100, adapting luminance 20.3 cd/m², background Y=10, Dark surround and full adaptation. Normalized SDR display white has J=100. Given the standard J, C, h correlates, compute `J′ = 1.7 J/(1 + 0.007 J)` and `C′ = 2.4 log1p(0.098 C)/0.098`. Resolve the latter along the cosine and sine of hue. Loss is the mean per-vertex squared Euclidean distance. Mean, 95th-percentile, and maximum ΔE use the unsquared distances. [Hellwig and Fairchild, Revising CAM16-UCS](https://doi.org/10.2352/CIC.2022.30.1.48)

## Optimization

Use `color_tools.perceptual_grade_lut_fit.objective.shape(theta, scene_ap1)` for display-linear Rec.709 and `slider_gradients(theta, scene_ap1, target_ucs)` for the scalar objective and nine named derivatives. Supply native controls in `linear.NAMES` order. The solver maps a unit box onto the control ranges and admissible white polygon. The settings use the Custom source-white option.

JAX compiles a float64 full-lattice value and reverse-mode gradient. Bounded L-BFGS-B runs from reset, 15 deterministic near-reset points and 16 points distributed over the full legal domain. The CPU launcher gives concurrent processes disjoint CPU sets within the remote worker's budget and reuses compiled code across starts. The report compares a warmed JAX value-and-gradient call with 18 sequential reference-pipeline evaluations at the same interior setting, taking the median wall time of five trials. Rank solutions by independently replayed loss. A multistart minimum is an observed result on this particular lattice and target.

At zero chroma the Hellwig eccentricity has direction-dependent derivatives. The implementation uses its Cartesian limiting Jacobian from hue zero. At clipped black the display response has zero sensitivity on the plateau. The synthetic checks exercise these conventions and compare all nine derivatives with centered differences at smooth interior settings.
