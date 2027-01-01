# Perceptual Grade LUT fitter

**PG 0.1.4** is the standard grading model for new fits, the
[Resolve DCTL](../../products/perceptual-grade-dctl/README.md) and the
[Blender extension](../../products/perceptual-grade-blender/README.md).
The products stay at version 0.2.0. The LUT Editor remains on A02_1000.

The [physical specification](src/pg014_spec.py) defines 60 open Grade
sliders and three forward-only Output sliders. The [fitting model](src/pg014_model.py)
and [public evaluator](#evaluate-the-reference-grade) apply flat H–K
compensation in Warp Density and place Toning Shadows at −9.5 EV.
The evaluator, fixtures and product builds need no private charts or fits.
For new training and replay see [Fit the standard model](#fit-the-standard-model).

## PG 0.1.4 scene gamut compression

PG 0.1.4 keeps the PG 0.1.3 open Grade and all landmarks. Only the final
forward Output changes. Selecting AP1, Rec.2020 or Rec.709 in the evaluator
or DCTL enables compression by default. Blender follows the scene gamut
and enables Gamut Compression on new nodes. Turning it off preserves the
slider values. Open grades have no Output and keep their inverse.

| Physical slider | Range | Reset |
|---|---|---:|
| `protection` | 0 to 0.99 | 0.85 |
| `compression_reach` | 0 to 1 | 1 |
| `compression_density` | −0.6 to +1 | 0 |

Let B be the selected RGB cone capacity at the incoming hue and |J|,
r = M/B, k = Protection and s = Compression Reach. Preserve r ≤ k.
For larger radii the fixed power p = 1.2 gives

```text
w = (1 − k)(1 − s)
a = 1 − (w / (w + 0.2 s))^p
f(r) = k + (r − k) / (1 + a ((r − k)/(1 − k))^p)^(1/p)
u = B f(r)
J′ = J × 2^(4 Density × (u − M) B / ((M + B) (u + B)))
M′ = f(r) B(J′, h)
```

Zero travel is an exact bypass. For 0 < s < 1 the input ratio
1 + 0.2 s/(1 − s) maps to the boundary. Half travel reaches 120%.
Larger radii can still exceed capacity at partial travel. Full approaches
capacity asymptotically and maps the boundary to 93.42% at reset.
Positive travel maps J = 0 to black. Negative J keeps its sign and stays
outside the positive RGB cone. Optional Clip Negative follows compression,
including when compression is off. Capacity precision applies to positive J
through 10,000 neutral equivalent nits. There is no channel peak.

The [blind review](src/pg013_repair/README.md#review-findings) favored
the 1.2-power shoulder at matched Protection (about 86.65%) over High Knee in three
ACES HDR pairs with one tie. The adopted 85% default is a design choice.
The review did not test that exact setting. The PG 0.1.4
[Lean proofs](proofs/PerceptualGrade/Compression.lean) cover bypass, Protection,
relative chroma monotonicity in Compression Reach and the full compression bound at
the moved lightness. The earlier proof about Strength covers the historical
shoulder. See also the [numerical compression checks](tests/pg014_reference_test.py)
and the Blender tests against the compiled DCTL.

### Nine-grade comparison

The [matched replay](src/pg014_compare.py) uses the same charts, normalized
three-metric objective and 100-scene profile for both models. It gives each
grade equal weight. Two starts run 12 pilot and 25 main steps each, with
the standard constrained Linear refit when needed. These numbers describe
the regular fitting budget. The older landmark confirmation used a longer
search. See [Fit the standard model](#fit-the-standard-model) to reproduce
the per-grade errors and controls.

| Grades | Model | Train | Holdout | Photo validation | Uniform validation |
|---|---|---:|---:|---:|---:|
| 2 open XYZ | Both | 0.0735942 | 0.0739190 | 0.0795178 | 7.1384020 |
| 7 display | PG 0.1.3 | 0.0467303 | 0.0476717 | 0.0616615 | 0.6891049 |
| 7 display | PG 0.1.4 | 0.0489607 | 0.0495745 | 0.0680402 | 0.8671110 |
| All 9 | PG 0.1.3 | 0.0527001 | 0.0535044 | 0.0656296 | 2.1222820 |
| All 9 | PG 0.1.4 | 0.0544348 | 0.0549844 | 0.0705908 | 2.2607312 |

Four display grades improved on photographic validation. The other three
raised the display mean by 10.34% overall. The largest relative regression
was 5219 → 2383 at −1/+1 EV (+22.23%), where Density reached −0.6.
That was the only slider endpoint in PG 0.1.4. In PG 0.1.3 Knee and Density
each reached an endpoint once. All seven uniform display scores increased.
The fits measure target matching. The blind review measured visual preference
on visibility-selected HDR images.

PG 0.1.4 had one open inverse miss among 2,949,120 probes. Validation
pixel 253541 on 8547 → 2383 at −2/+2 EV has a negative AP1 red channel
and zero photographic weight. Replaying that fitted open Grade produces
the same 9.80 × 10⁻⁸ error in both versions, above the 2 × 10⁻⁸ threshold.
PG 0.1.3's independently fitted controls had no misses.

## PG 0.1.3 landmarks and controls

The signed ACES JMh chart uses J = 100 at 203 scene nits. After Linear,
the remaining Grade stages operate on J and the two M components. The open
Grade retains color at zero lightness. The lightness and cone-response
extensions below have analytical inverses.

| Stage | Fixed values |
|---|---|
| Warp Density | J² + 50 M, independent of hue |
| Tone outputs | −12.5 EV, 18% grey, 203 nits, 1,000 nits |
| Toning | −9.5 EV, −5.25 EV, −2 EV, 203 nits, 1,000 nits |
| Black Level | 0 to 45(1 − √0.1) J, with the falloff endpoint moving from 35 to 45 J |
| Regional Saturation | 0.075, 0.15, 0.375, 0.5 and 1 on the 1,000 nit lightness axis |
| Saturation Contrast | M = 0.54 × abs(J) |

EV landmarks are relative to 203 nits. **Toe Lift** replaces Input Low
Midtones and Shadow Contrast. The low source is
`203 × 2^(−12.5 − toe_lift_ev)` nits. Positive values lift shadows.
Keep the source at least 0.1 J below Input Midtones. The automatic
[Lift tangent](#initial-slope-and-tangent) keeps the Midtones tangent
fixed through a Toe edit. The study's log slope measurement differs
from this public EV coordinate. The study replay negates the frozen
low input EV. New settings reject both superseded names.

Warp Density evaluates both halves of each sector around the same
midpoint. Shadow Saturation extends through J = 0. The sensitivity of the inverse
to rounding near a zero cone response is documented in [Study 006](#separating-control-response-from-safety).
The reported inverse errors concern open Grade round trips with stored AP1.

The earlier model comparisons below document decisions at the time of
each study. Their PG 0.1 reference, original landmark searches and
archived inputs remain reproducible under the `pg01` targets.

### PG 0.1.3 · Flat H–K compensation in Warp Density

The standard combines the
[Warp Density comparison](#warp-density-matching-study) and the
[hue weighting review](#pg-hk-001-results) with the coefficient audit
and [Toning Shadows review](#pg-toning-001-results).

Use [the reference evaluator](src/pg013_reference.py) with
`JAX_ENABLE_X64=1`. Its `design()` reads the public specification.
The [rounded positions and nine fitted looks](pg013_rounded.json) are
also available as `:pg013-rounded`. Pass named physical
settings to `pg013_reference.evaluate_ap1(rgb, controls)`. Use
`inverse=True` for the open inverse or `gamut="ap1"` for forward
Output. The placement initializer `pg012_chart.design("pg013")` uses
the PG 0.1.2 landmarks for the matched comparison.

Only Warp Density compensates for the perceived brightness of more
colorful pixels. Let `M = hypot(a, b)` before Warp and `M′` be the
radius after applying the native hue and density controls. Scale the
warped `(J, a′, b′)` by the positive solution of

```text
J² s² + 50 M′ s = J² + 50 M
```

The [closed-form scale](src/jmh_density.py) preserves the sign of J.
For a positive J, adding colorfulness lowers J. The coefficient is 50
at every hue, so a pure hue rotation leaves J unchanged. On the J = 0
plane the invariant fixes M, and black stays black. The inverse undoes
the native Warp and applies the same scaling rule. Tone still remaps
`abs(J)`. Regional Saturation, Black Level, Toning, global Saturation,
Exposure and the Relative Chroma Output retain their JMh equations.

#### Why the Warp coefficient is 50

The number is empirical and depends on the JMh units. PG 0.1
preserved `J_A² + 66 C` in a different chart. The [calibration](src/jmh_density_calibrate.py)
replayed the same 48 Density edits at reset, matching the **change**
in color produced by PG 0.1. The linear term alone fitted to
**55.36296809** on the training half of the 256 chart. Rounding to 55
increased that objective by 0.0010%. The nine target grades played
no part in this calibration.

The [coefficient sweep](src/pg013_density.py) varies only the
multiplier of M. All settings use open AP1 with PG Output off. The
original score averages three normalized squared errors in modCAM16-UCS,
Oklch and Oklch+ Cartesian coordinates. The 256 holdout and 512 validation
chart both use the same 100-scene weighting profile as calibration.
Both score every integer from 47 through 61 within 1% of their minimum.

| Original edits | Best tested | Error at 55 above minimum | Change from 55 to 50 | Change from 55 to 45 |
|---|---:|---:|---:|---:|
| 256 holdout | 53 | 0.070% | +0.090% | +1.245% |
| 512 validation | 57 | 0.050% | +0.257% | +0.774% |
| Reserve photos, normalized separately | 57 | 0.054% | +0.559% | +1.853% |

The 18 reserve EXRs are outside the weighting corpus. Each contributes
128 × 128 stratified native pixels. Keeping the chart normalization
gives a pooled minimum at 105. One backlit bar frame
(`ACES_OT_VWG_SampleFrames.0080.exr`) contributes 83.74% of the error
at 55. Leaving it out moves the minimum to 55.36. The last row retains
all frames and divides each metric by its own PG 0.1 response energy
per photo. Resampling 18 whole frames 10,000 times gives a wide central
95% range of 46–80 for this minimum. Switching from squared distance to
mean distance also matters. Both evaluation charts then favor 42.

**Brightness alone favors about 50.** Every candidate exactly preserves
its own `J² + a M`, so that identity cannot validate `a`. Instead,
convert the edited and reset AP1 colors back to PG 0.1 and measure
the RMS change in `sqrt(J_A² + 66 C)`. White is 100 on this scale.
This isolates brightness from differences in how the two charts apply
the same hue and density settings.

| Original H–K brightness | Best tested | RMS at 0 | RMS at 45 | RMS at 50 | RMS at 55 |
|---|---:|---:|---:|---:|---:|
| 256 holdout | 49 | 1.1200 | 0.3556 | 0.3528 | 0.3614 |
| 512 validation | 50 | 1.2489 | 0.4889 | 0.4843 | 0.4885 |
| Reserve photos | 51 | 1.2302 | 0.4492 | 0.4415 | 0.4457 |
| Reserve photos, extra edits | 52 | 1.9641 | 0.7868 | 0.7705 | 0.7713 |

The original 48 edits favor 50 over 55 on 13 of 18 photos for this
measure. Resampling the photos puts the best coefficient between 46 and
58 in the central 95% of draws. Restricting the original edits to
nonnegative AP1 pixels moves the three respective minima to 47, 47 and 48.

**Matching displayed edits favors a lower coefficient.** After ACES 2.0
and OpenDRT v1.1.0 Standard at 100 nits, measure the squared Oklab error
of the edit deltas in floating point before image encoding. The original
edits favor 44 and 45 respectively. Switching from 55 to 45 lowers
this error by 37.4% and 32.7%, with 16 of 18 photos improving under
each transform. The direct RMS distances between 45 and 55 are only
0.00120 and 0.00115 Oklab. A second set of 48 edits uses radial −90%,
−10%, +10%, +125% and midpoint ±0.1 and ±1 stops. Both transforms favor
44, with 45 beating 55 on 17 of 18 frames under each. Increasing Red
Density alone favors 42–44 across the two SDR replays.

The [blind scores](scores/JMh-Density-001-scores.json) favored the
fitted linear term over the combined linear and quadratic terms 11–2,
with three Same and two Tie. That test compared different formulas.
It did not compare 45, 50 and 55. The standard uses 50 as a compromise.
Moving from 55 to 50 raises open error by
at most 0.26% on the two evaluation charts and reduces the original
SDR squared errors by 25.9% and 24.4% relative to 55. The SDR results measure
fidelity to the old model and leave visual preference between these
numbers open. This audit isolates Warp edits at reset and does not
compare refitted looks or HDR displays.

Reproduce the [report](src/pg013_density_report.py) from the repository
root with public inputs. The summary and JSON include the response
curves, paired comparisons, resampling and leave-one-out checks.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 build --remote-only "$fit:pg013-density-audit" --out buck-out/pg-0.1.3/density-audit
buck2 test --remote-only "$fit:pg013_density_tests" "$fit:jmh_density_tests" "$fit:pg012_chart_tests"
```

#### Reproducing the adopted settings

With the nine training and validation chart returns installed, the
following target fits each grade from four starts with up to 500 main
steps and replays the physical settings on holdout and validation.
The landmark positions and Warp coefficient stay fixed.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 build --remote-only "$fit:pg013-standard-export[selected]" --out buck-out/pg-0.1.3/pg013_rounded.json
buck2 test --remote-only "$fit:pg013_reference_tests" "$fit:pg013_frozen_tests"
```

#### Adopted model results

The nine fixed-landmark fits used the 100-scene photographic weights.
Balanced error averages the two group means. The seven display grades
use OpenDRT v1.1.0 Standard.

| Chart | Open XYZ | Display | Balanced |
|---|---:|---:|---:|
| 256 holdout | 0.0412541 | 0.0347796 | 0.0380168 |
| 512 validation | 0.0585783 | 0.0491691 | 0.0538737 |

Against the PG 0.1.2 validation baseline below, display error fell 7.1%,
Open XYZ rose 11.7% and balanced error rose 2.3%. Five Grade settings
and six Output settings reached their limits. No Grade control was blocked.

The open inverse check stores AP1 between passes and takes the maximum
absolute channel error divided by one plus the absolute input channel.
Of 2,359,296 validation round trips, 36 float32 results exceeded 0.01
(maximum 0.348) and one float64 result exceeded 2 × 10⁻⁸ (maximum
4.70 × 10⁻⁸). All involved signed inputs. No reserve-photo result exceeded
either threshold across 2,654,208 round trips per precision.

#### Historical refit and rounding procedure

The search results below describe the earlier 55 M experiment with
Toning Shadows initially selected at −7.5 EV. The standard adopts
−9.5 EV after the photographic review. Re-running the exploratory
`:pg013-study` target uses the current coefficient of 50 and may select
different landmarks. The fixed export above is the product reference.

The [study](pg012_chart.bzl) compares the original PG 0.1.2, PG 0.1.3
with the old landmarks, independent continuous peaks, continuous
1,000-nit peaks and the rounded model. Refitting the controls at the
old landmarks isolates the effect of changing Warp. The new placements
use four joint starts of up to 300 steps on the same nine grades.
The free study fits all 15 positions. The rounded study pins the Tone,
Toning and Regional Saturation peaks to 1,000 nits and fits the other
12. Both searches widen artificial limits and repeat all starts if
any start reaches one.

The [rounding search](src/pg012_chart_grid.py) screens half- and
quarter-stop grids on training data. It also tests the previous Black
support with the previous and refitted Tone positions. Each finalist
gets four fresh starts per grade, 12 pilot steps, up to 500 main steps
and two constrained Linear starts. The [selection rules](src/pg012_chart_select.py)
allow at most 2% mean and 10% worst individual holdout regression
relative to the continuous 1,000-nit fit. They also check regional
widths, Black and Toe response, overlap, spill and slider travel.
If no layout passes, refine the closest two on an eighth-stop grid.
If those fail, [vary Black support](src/pg013_support.py) independently
at 18% grey. Among passing candidates, minimize Grade endpoint hits
and blocked controls. Within one percentage point of the best mean at
that count, prefer fewer Output endpoints, coarser ticks and exact grey.
Then raise Toning Shadows to each higher half stop, repeat isolated
failures and recheck the last pass before the first confirmed failure
from fresh starts. If this fails, [check every intervening half stop](src/pg013_recheck.py)
with four fresh starts and take the highest passing one. The 512 chart
and 18 reserve EXRs are diagnostic only.

Use the nine private [grade returns](#grade-a-chart-in-another-application)
at both resolutions to reproduce the study.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 build --remote-only "$fit:pg013-study" --out buck-out/pg-0.1.3/landmarks
buck2 test --remote-only "$fit:pg012_chart_tests" "$fit:pg012_chart_grid_tests" \
  "$fit:pg012_chart_report_tests" "$fit:pg013_reference_tests" "$fit:pg013_frozen_tests"
```

The [report](src/pg013_report.py) writes `summary.md` for comparison,
`report.json` for the search and replays, and `selected.json` for
the rounded settings. A failed selection writes JSON `null`.

#### Historical 55 M landmarks

| Landmark | PG 0.1.2 | Free peaks | 1,000-nit peaks | PG 0.1.3 rounded |
|---|---:|---:|---:|---:|
| Tone low anchor (EV) | −13.25 | −12.996 | −13.043 | −12.5 |
| Tone Midtones (EV) | 18% grey | −3.430 | −3.578 | 18% grey |
| Tone Highlights (nits) | 1,000 | 1,278 | 1,000 | 1,000 |
| Toning Shadows (EV) | −8.5 | −9.369 | −9.843 | −7.5 |
| Toning Low Midtones (EV) | −5 | −5.405 | −5.361 | −5.25 |
| Toning Midtones (EV) | −1.75 | −1.970 | −2.068 | −2 |
| Toning Highlights (nits) | 1,000 | 617 | 1,000 | 1,000 |
| Black falloff (J) | 36 → 45 | 42.26 → 55.39 | 40.97 → 49.98 | 35 → 45 |
| Saturation Contrast pivot | 0.59 | 0.5718 | 0.5410 | 0.54 |
| Regional Saturation | 0.1, 0.175, 0.375, 0.525 | 0.0839, 0.1545, 0.3606, 0.4832 | 0.0793, 0.1517, 0.3713, 0.4936 | 0.075, 0.15, 0.375, 0.5 |
| Regional peak (nits) | 1,000 | 18,211 | 1,000 | 1,000 |

Tone and Toning White stay at 203 nits. Two starts hit the original
10,000-nit regional peak ceiling. Repeating all four starts with a
20,000-nit ceiling produced an interior winner. The top three placements
put this peak between 11,490 and 18,211 nits, so the exact position is
uncertain. Both continuous winners used all 300 joint steps and had no
active landmark limits. Both exceeded 96% peak Black and Toe overlap
on the reserve.

#### Rounding at 1,000 nits

The initial grids screened 908 and 1,031 placements, then confirmed
nine candidates. All exceeded 90% peak overlap. The two local grids
screened another 1,901 and 1,909 placements. All six finalists used
−3.5 EV Tone Midtones and produced about 97% peak overlap. With Tone
Midtones at 18% grey, the previous 36–45 J Black falloff came close
at 90.57% in the mixed look. Crossing starts of 30 and 35 J with
endpoints of 45 and 50 J on three grey layouts produced four passing
choices in twelve trials. All 27 confirmations used the same limits.

The selection rule chose 35–45 J with three Grade and seven Output
endpoints. The other three passing layouts had four Grade endpoints
each. One of them kept the earlier −13.25 EV Toe anchor with 35–50 J
and cut Output endpoints to four. The 30–50 J alternatives had more
margin against overlap, with maxima near 85%.

The Toning Shadows sweep began at −9.75 EV. The first failure came
at −6.5 EV with +2.32% mean regression against the warm origin. The
four-start check at −7 EV reached +2.46% against continuous fixed
peaks. Of the five lower half stops, −7.5 and −9.5 EV passed. The
highest pass, **−7.5 EV**, gave +1.96% mean and +9.60% worst. This
sequence was nonmonotone. The choice depends on the fit budget.
The final Grade endpoints were Exposure twice and YB Balance once.
Output reached Knee twice, Density once and Strength once. No Grade
control was blocked.

Final Black Level and Toe Lift overlap averaged 72.40% on holdout
with a peak of 89.84%. The minimum independent energy was 7.76%.
The independent chart and reserve photographs passed the same checks
with peaks of 84.83% and 87.51%. No Midtones spill was measured.

#### Historical 55 M results

These photographic errors use the 100-scene profile. Each grade
averages normalized modCAM16-UCS, Oklch and Oklch+ losses. Balanced
weights the two Open XYZ grades and seven OpenDRT v1.1.0 display
grades as two equal groups. Lower is better. The rounding gates
instead average the nine individual percentage changes, so their
2% limit does not bound the change in balanced loss.

| Model | 256 Open XYZ | 256 Display | 256 Balanced | 512 Open XYZ | 512 Display | 512 Balanced |
|---|---:|---:|---:|---:|---:|---:|
| PG 0.1.2 | 0.0394596 | 0.0369311 | 0.0381953 | 0.0524609 | 0.0529124 | 0.0526866 |
| PG 0.1.3 at old landmarks | 0.0421455 | 0.0345595 | 0.0383525 | 0.0550839 | 0.0477904 | 0.0514372 |
| Independent peaks | 0.0376176 | 0.0342024 | 0.0359100 | 0.0505316 | 0.0481509 | 0.0493413 |
| 1,000-nit peaks | 0.0393672 | 0.0341541 | 0.0367607 | 0.0575956 | 0.0491973 | 0.0533965 |
| Rounded before raising Toning Shadows | 0.0411730 | 0.0350111 | 0.0380921 | 0.0595124 | 0.0502600 | 0.0548862 |
| PG 0.1.3 rounded | 0.0429437 | 0.0350451 | 0.0389944 | 0.0664905 | 0.0500811 | 0.0582858 |

Compared with PG 0.1.2, the rounded model reduced display error
5.11% on holdout and 5.35% on the 512 chart. Open XYZ increased
8.83% and 26.74% respectively. Balanced error rose 2.09% and 10.63%.
On the 512 chart, both open grades regressed. The 5219 error rose
26.34% and the smaller 8547 error rose 38.02%. The display gain came
from the 2383-only look (−15.36%). The six other display looks regressed.

The before-and-after fits differ in one landmark and the refitted
grade settings. Raising Toning Shadows from −9.75 to −7.5 EV increased
512 Open XYZ error by 11.73%. Open 5219 rose 12.63% while Open 8547 fell
7.40%. Display error fell 0.36%. This moved the balanced 512 change
from +4.17% to +10.63% relative to PG 0.1.2. The operational preference
for the highest passing Shadows placement therefore has a measurable
cost. The independent results do not affect the frozen selection.

The open inverse stores AP1 between passes. On the 512 chart, 48
of 2,359,296 float32 round trips exceeded a normalized error of 0.01,
up from 26 with PG 0.1.2. Of these, 47 involved signed inputs. The
worst per-grade photographic 99.9th percentile was 0.0000327 and the
maximum was 0.167. One float64 round trip exceeded 2 × 10⁻⁸, reaching
1.50 × 10⁻⁷. No reserve sample exceeded either threshold.

#### PG-Toning-001 · Photographic review of Toning Shadows

The [matched edits](src/pg013_toning.py) compare −7.5, −8.5 and
−9.5 EV relative to 203 nits. Only the Toning Shadows knot moves.
The other 14 positions come from the rounded PG 0.1.3 reference.
All versions use the same physical controls. Original is the source
before tinting. The Grade is otherwise neutral and PG Output is off.
The standard uses the −9.5 EV option from this review.

The Shadows tint fades smoothly to black and interpolates to Low
Midtones at −5.25 EV. Moving the Shadows knot also moves the lower
end of the Low Midtones tint. At and above Low Midtones all three
versions agree. Each direction below is also tested in reverse.
Warm uses the unit vector (0.6, 0.8) in the native JMh opponent plane.
Cool uses its negative. Entries give the Shadows and Low Midtones
offsets along that vector.

| Task | Small | Large |
|---|---:|---:|
| Warm Shadows | +1.5, 0 | +4.5, 0 |
| Warm Low Midtones | 0, +2 | 0, +6 |
| Warm Shadows and cool Low Midtones | +1.5, −2 | +4.5, −6 |

The [renderer](src/pg_hk_frames.py) screens the 100 pinned B22 EXRs
at their original exposure, using ACES 2.0 and OpenDRT v1.1.0 SDR.
For each task, direction and view, draw one **typical** photograph
by seeded random priority among those with a visible Large edit at
−8.5 EV versus Original. Reserve a second candidate if less than 1%
of the preview meets the distance threshold. From the remaining
photographs, select a **strong** example using the combined separation
of all three matchups, with a second candidate where available.
The [selection](src/pg_hk_select.py) uses the same visibility threshold
and separation score as PG-HK-001. Recheck the edit on the actual
full-frame, native-size sRGB JPEGs. Keep the first qualifying typical
candidate and the highest scoring qualifying strong candidate.
The typical sample describes scenes where the edit is visible.
The strong sample explores sensitivity and overrepresents differences.

All three pairings appear for each of 24 distinct photographs. The
[schedule](src/pg_hk_review.py) balances sides and starting views over
three blocks of 32 trials. Each block has 24 primary comparisons and
eight reliability checks. The public directory contains only the
anonymous review. Keep the inventory and analysis private.

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1.3/toning-review-001
buck2 test --remote-only "$fit:pg013-toning-tests"
buck2 build --remote-only "$fit:pg013-toning-review" --out "$dest"
```

Use the [Docker example](#reproduction-and-blind-review) with the name
`perceptual-grade-toning-review-001` and source `$PWD/$dest`. Compare
each tint with Original (0) at Small (4) and Large (5). Choose the
version you would prefer to grade with. Consider placement of the
tint, transitions into neighboring tones and unwanted color near black.
Vote once per pair. Use S for no visible difference, T for a visible
difference with no preference and N if neither is acceptable. Record
strength-dependent preferences in Notes before voting.

After all 96 trials, save the export at
`scores/PG-Toning-001-scores.json`. Run
`buck2 build --remote-only "$fit:pg013-toning-votes" --out buck-out/pg-0.1.3/toning-votes-001`.
The [report](src/pg_hk_report.py) checks the study fingerprint and
separates primary preferences from identical and swapped checks.
It reports the two samples separately, resamples whole photographs
and applies Holm correction to the three typical-sample sign tests.
One reviewer's weak preference cannot establish equivalence.

#### PG-Toning-001 results

The [completed review](scores/PG-Toning-001-scores.json) contains
96 choices. The reviewer marked Same in 69 of 72 primary comparisons,
including all 36 typical comparisons. On 23 of 24 photographs all
three placements looked the same. Shadows alone and Low Midtones
alone each received Same in all 24 comparisons.

| Toning Shadows | Typical Same | Strong Same | Only preference | Pair |
|---|---:|---:|---:|---:|
| −7.5 vs −8.5 EV | 12/12 | 11/12 | −8.5 EV | 070 |
| −7.5 vs −9.5 EV | 12/12 | 11/12 | −9.5 EV | 012 |
| −8.5 vs −9.5 EV | 12/12 | 11/12 | −9.5 EV | 058 |

All three preferences came from one photograph of two glass tumblers,
`SRIC_arri.01007.exr`, under OpenDRT v1.1.0, with warm Shadows and
cool Low Midtones. Every primary preference was for A. The swapped
repeat of 012 (049) chose B, confirming the preference for −9.5 EV
over −7.5 EV on this photograph. The other 11 swapped checks repeated
Same. All 12 identical checks received Same.

At both strengths the tint changes from warm to cool three sevenths
of the way from Shadows to Low Midtones in absolute J. The zero
crossing moves from 12.70 to 11.31 to 10.31 J as Shadows moves from
−7.5 to −8.5 to −9.5 EV. The lower placement confines the warmth
to deeper shadows. The scores give one preference across both
strengths and contain no comments explaining the choice.

The ordering on this one photograph favors −9.5 EV. There were no
decisive votes on typical photographs, so this review cannot establish
a general ranking. The earlier 256-chart rechecks gave +1.77% mean
per-grade regression at −9.5 EV and +1.96% at −7.5 EV against the
continuous 1,000-nit fit. Both passed with three Grade endpoint hits.
Output reached seven endpoints at −9.5 EV and four at −7.5 EV.
The −8.5 EV fit missed the 2% mean limit at +2.36%.

### PG 0.1.2 modCAM16 study

This [LUT-fit variant](src/pg012_chart.py) combines PG 0.1’s signed
modCAM16 chart with PG 0.1.2’s two shadow controls. PG 0.1.2 JMh was
the baseline for this study. The product model uses the signed JMh chart.

* The modCAM16 chart uses signed `(J_A, a, b)`, `C = hypot(a, b)` and
  `H = sqrt(J_A² + 66 C)`. Warp Density and regional saturation change
  the ray at constant H. Tone remaps H along the original signed ray.
  Toning uses the original cone-response tint interpolation. Global
  Saturation Contrast uses the raw ratio `C / abs(J_A)`. Relative
  Chroma Output uses the PG 0.1 gamut tables. The experimental JMh
  compensation with coefficient 55 is excluded.
* Both charts expose 60 Grade and three Output sliders. Toe Lift moves
  the low input and its automatic tangent while preserving the Midtones
  tangent. Black Level moves its falloff between two fitted positions.
  The modCAM16 search starts from PG 0.1’s Tone, Toning and saturation
  landmarks. Matching neutral nits converts the initial Black support
  from 36 and 45 J to about 42.70 and 51.41 J_A.
* Call `pg012_chart.design("cam", positions)` or
  `pg012_chart.design("jmh", positions)` with the 15 native positions
  from a result. `pg012_chart.evaluate_ap1(design, rgb, settings)`
  accepts named physical settings. Use `inverse=True` for the open
  inverse or `gamut="ap1"`, `"rec709"` or `"rec2020"` for forward
  Output. Omitting positions uses the starting landmarks.

#### Reproduce the chart comparison

Use the nine private [grade returns](#grade-a-chart-in-another-application)
at both resolutions, the 100-scene profile and the 18 pinned B21 reserve
EXRs. The Buck targets for the study are available with the grade returns.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 test --remote-only "$fit:pg012_chart_tests" "$fit:pg012_chart_grid_tests" \
  "$fit:pg012_chart_report_tests" "$fit:pg012_chart_frozen_tests"
buck2 build --remote-only "$fit:pg012-chart-continuous" --show-output
buck2 build --remote-only "$fit:pg012-chart-study" --out buck-out/pg-0.1.2/modcam16
```

`summary.md` compares only continuously fitted architectures. A separate
section covers modCAM16 rounding. `report.json` includes the continuous
placement trials, physical settings, paired scores and signed round trips.
`selected.json` contains the rounded modCAM16 positions and nine settings
if eligible, otherwise JSON `null`.

1. [Fit](src/pg012_chart_fit.py) two Open XYZ and seven AP1 / OpenDRT
   v1.1.0 display grades. For each chart, two initial starts per grade
   get up to 250 main steps. [Place](src/pg012_chart_place.py) 15
   independent landmarks, then separately fit 12 with the Tone, Toning
   and regional peaks fixed at 1,000 nits. Each placement gets four
   starts of up to 300 joint steps. Hitting an artificial limit widens
   the search for all four starts. The physical source limits and
   ordering constraints stay fixed.
2. Confirm each layout from four fresh starts per grade with 12 pilot
   and up to 500 main steps. Always run the same two constrained Linear
   starts. Score each color space against its own ungraded training MSE.
   Average the modCAM16-UCS, Oklch and Oklch+ scores. Give Open XYZ and
   display equal weight in the balanced score.
3. [Round](src/pg012_chart_grid.py) only the fixed-peak modCAM16 result
   on the [JMh grids](#how-the-landmarks-are-chosen). Use 5, 1 and 0.5 J_A
   for the new Black start. Require interior landmarks and enough travel
   for a 0.2-stop shadow lift at reset and in the mixed look. Confirm up
   to six candidates per round. If none pass, refine around the two
   closest misses once.
4. [Select](src/pg012_chart_select.py) on the photographic 256 holdout.
   Mean per-grade regression from fixed-peak modCAM16 must be at most 2%
   and the worst at most 10%. Require C² regional ramps with widths
   strictly above 5%, 5%, 10% and 10%. Check [Black and Toe](src/pg012_chart_probe.py)
   at reset, in a mixed look and in each grade. Require 0.1 and 0.2 stops
   of Toe response in both directions, correct floor and direction,
   and at most 0.025 EV Midtones spill. On training and holdout, limit
   mean and maximum overlap to 80% and 90%, with mean and minimum
   independent energy of at least 15% and 5%. Prefer fewer Grade endpoints
   and blocked controls. Within one percentage point of the best mean at
   that count, prefer fewer Output endpoints, coarser ticks and exact grey.
5. A passing candidate triggers a [Toning Shadows sweep](src/pg012_chart_sweep.py)
   upward in half stops with matched warm transfers. Repeat failures
   followed by a pass from both neighbors. Check for [newly isolated
   failures](src/pg012_chart_repeats.py) and repeat any remaining untested
   failures below a passing position. Step back from the first confirmed
   failure. Recheck a move from four fresh starts against continuous
   fixed-peak modCAM16 and retain the origin if it fails.
6. [Replay](src/pg012_chart_replay.py) the frozen settings on the 512
   chart and 128 × 128 stratified original pixels per reserve EXR.
   The reserve has no paired targets. It measures shadow response and
   signed open Grade round trips with AP1 stored between passes.
   Neither independent data source can influence the search or selection.

#### Continuous comparison results

These are normalized photographic losses. Lower is better. Each Δ is
`100 × (modCAM16 / JMh − 1)` within the same peak policy and evaluation
set. All four selected placement runs reached the 300-step budget, so
the table compares the solutions found within that budget.

| Peaks | Evaluation | Group | JMh | modCAM16 | Δ |
|---|---|---|---:|---:|---:|
| Free | 256 holdout | Open XYZ | 0.0381354 | 0.0474200 | +24.35% |
| Free | 256 holdout | Display | 0.0369175 | 0.0368181 | −0.27% |
| Free | 256 holdout | Balanced | 0.0375264 | 0.0421190 | +12.24% |
| Free | 512 | Open XYZ | 0.0489771 | 0.0805560 | +64.48% |
| Free | 512 | Display | 0.0532474 | 0.0518989 | −2.53% |
| Free | 512 | Balanced | 0.0511123 | 0.0662274 | +29.57% |
| 1,000 nits | 256 holdout | Open XYZ | 0.0391699 | 0.0488019 | +24.59% |
| 1,000 nits | 256 holdout | Display | 0.0369251 | 0.0369471 | +0.06% |
| 1,000 nits | 256 holdout | Balanced | 0.0380475 | 0.0428745 | +12.69% |
| 1,000 nits | 512 | Open XYZ | 0.0497472 | 0.0796123 | +60.03% |
| 1,000 nits | 512 | Display | 0.0545284 | 0.0517493 | −5.10% |
| 1,000 nits | 512 | Balanced | 0.0521378 | 0.0656808 | +25.98% |

JMh led in all three metrics on the balanced photographic holdout.
On the 512 chart, modCAM16 reduced error on the 2383-only display
grade by 33.61% with free peaks and 36.09% with pinned peaks. That
single improvement outweighed losses on the other six display grades.
JMh led on both Open XYZ grades. Weighting matters here. With uniform
sample weight, modCAM16 reduced balanced holdout error by 4.67% with
free peaks and 3.05% with pinned peaks.

The continuous modCAM16 low Tone anchor went to −17.309 and −17.308 EV.
Those placements leave essentially no positive Toe Lift travel at
reset. The physical input minimum is 0.00125 nits. Fixed-peak modCAM16
also placed its regional low landmark at zero. Both layouts failed the
mixed look's +0.5 EV Toe request. With JMh the mixed look was feasible,
but its peak Black and Toe overlap exceeded 90% on both independent
datasets.

All four continuous layouts stayed within 2 × 10⁻⁸ in float64 open
round trips. With stored float32 AP1 on the 512 chart, error exceeded
0.01 in 38 and 24 of 2,359,296 JMh round trips, versus 5 and 2 with
modCAM16 (free and fixed peaks respectively). The worst per-grade
photographic 99.9th percentiles favored JMh in both comparisons.
These are maximum channel errors normalized by one plus the absolute
channel input, measured before Output.

#### Rounded modCAM16 research candidate

The [selected settings](pg012_modcam16_rounded.json) are available as
`:pg012-modcam16-rounded` without running a fit. The replay test reads
the nine sets of physical sliders and scores both charts independently.

| Landmark | Rounded position |
|---|---|
| Tone | −13 EV, −3.5 EV, 203 and 1,000 nits |
| Toning | −11 EV, −5 EV, −1.5 EV, 203 and 1,000 nits |
| Black support | 40 to 70 J_A |
| Saturation Contrast pivot | 0.4 |
| Regional Saturation | 0.05, 0.25, 0.4, 0.6 and 1 on the 1,000 nit axis |

Only one of the six finalists passed all gates. Compared with continuous
fixed-peak modCAM16, mean per-grade holdout error fell 0.82% and the
worst increase was 1.55%. There were three Grade and five Output
endpoint hits, with no blocked controls. The largest holdout overlap
was 88.70%, with a 79.35% mean. Midtones spill reached 0.02251 EV.

The half-stop sweep covered −11 through −5.5 EV. Repeating −10, −8.5
and then −9 EV from their adjacent solutions removed three apparent
failures. The first remaining failure was −7.5 EV. The −8 EV recheck
from four fresh starts raised Open 5219 error by 14.61% and mean holdout
overlap to 80.10%. Both exceed the limits. The selection therefore keeps
the passing −11 EV origin. The sweep alone cannot establish the highest
usable landmark under fresh starts.

The independent shadow probes passed, with peak overlap of 85.6% on the
512 chart and 89.5% on the reserve. One 512 display grade (−1 EV 8547
followed by +1 EV 2383) regressed 24.02% relative to continuous
fixed-peak modCAM16. Validation never changes the selection.

### Matched Tone blind review

**PG-Tone-001** compares the standard PG 0.1.2 JMh and the rounded
PG 0.1.2 modCAM16 research model. The [Tone experiment](src/pg012_tone.py)
starts both from the same scene-linear AP1 photograph. Only Tone operates.
Black Level, Warp, the other Grade stages and PG Output are inactive.
Both edits in a pair use the same display transform.

Tone changes brightness along a fixed ray in each model. JMh maps
`abs(J)` and modCAM16 maps `J_HK = sqrt(J_A² + 66 C)`. To match the
entire grey curve, let one model supply its native spline. Convert the
other model’s input brightness to neutral nits and then to the spline’s
coordinates. After applying the spline, undo the coordinate conversion
and use the second model’s own ray scaling. Each model supplies half
the curves. Across 40 curves and 2,054 grey samples per curve from
black to 100,000 nits, the largest decoded AP1 difference divided by
one plus the absolute native channel value was 7.24 × 10⁻¹⁵ or less.
The comparison includes the effect of each model’s color coordinates
and ray scaling. It cannot attribute a preference solely to H–K.

| Edit in either direction from reset | Small | Large |
|---|---:|---:|
| Toe Lift | 1 EV | 2.5 EV |
| Input Midtones | 0.5 EV | 1.25 EV |
| Input Highlights | 0.75 EV | 1.75 EV |
| Midtone Contrast | 0.5 stop | 1.25 stops |
| White Contrast | 0.5 stop | 1.25 stops |

The [renderer](src/pg012_tone_scenes.py) screens 720 combinations on
18 reserve EXRs. Of these, 528 passed the preview threshold. It renders
88 candidates at native resolution, of which 79 qualify. For the large
edit, A versus B, A versus Original and B versus Original must each
reach an Oklab distance of 0.025 in at least 0.5% of 4×4 blocks or half
of a 64×64 window in the delivered sRGB JPEGs. Small edits can be subtle.
The review measures preference where differences are visible. It cannot
estimate their frequency in ordinary footage.

The [review](src/pg012_tone_review.py) selects 40 pairs across all 18
photographs. Each edit direction gets both curve sources and both SDR
views, ACES 2.0 and OpenDRT v1.1.0 Standard at 100 nits. Each model
appears first once as A and once as B per direction of each edit.
Only the anonymous directory goes on the server.

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1.2/tone-review
buck2 test --remote-only "$fit:pg012-tone-tests"
buck2 build --remote-only "$fit:pg012-tone-review" --out "$dest"
buck2 build --remote-only "$fit:pg012-tone-inventory[summary]" --out "$dest-summary.json"
```

Follow the [Docker example](#reproduction-and-blind-review) with
container name `perceptual-grade-tone-review-001` and source `$PWD/$dest`.
Use 0 for Original, 4/5 for Small/Large and 1/2/3 for A/B/Both. Give
one vote for the rendering you prefer across both strengths. Choose S
if they look the same, T if different and equally good, N if neither
is acceptable. Enter notes before choosing. Export the completed JSON
to `scores/PG-Tone-001-scores.json` to enable `:pg012-tone-votes[analysis]`
and `:pg012-tone-votes[judgments]`. The analysis reports raw counts and
gives each photograph equal total weight within each group. It separates
control, edit direction, display transform, curve source and first view.

#### PG-Tone-001 results

The [completed review](scores/PG-Tone-001-scores.json) has 40 votes
and 25 comments. Reproduce the decoded judgments and counts from the
repository root with

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:pg012-tone-votes --out buck-out/pg-0.1.2/tone-votes
```

| Edit | JMh | modCAM16 | Same | Tie | Neither |
|---|---:|---:|---:|---:|---:|
| Lift the toe | 1 | 1 | 1 | 1 | 0 |
| Deepen the toe | 0 | 1 | 2 | 1 | 0 |
| Lift midtones | 2 | 2 | 0 | 0 | 0 |
| Darken midtones | 3 | 1 | 0 | 0 | 0 |
| Lift highlights | 1 | 2 | 0 | 0 | 1 |
| Lower highlights | 3 | 0 | 1 | 0 | 0 |
| Increase midtone contrast | 1 | 3 | 0 | 0 | 0 |
| Reduce midtone contrast | 1 | 3 | 0 | 0 | 0 |
| Increase contrast at white | 1 | 3 | 0 | 0 | 0 |
| Reduce contrast at white | 3 | 1 | 0 | 0 | 0 |
| **Total** | **16** | **17** | **4** | **2** | **1** |

There is no clear overall preference. Giving each photograph a total
weight of one yields 6.83 JMh and 8.17 modCAM16 across 18 scenes,
with 3.00 remaining for Same, Tie and Neither. Five scenes favor JMh,
six favor modCAM16 and seven split their decisive votes equally. Pair
036 stays Neither despite a slight preference for JMh in the comment.
The two native curve sources give similar results. JMh and modCAM16
score 7–8 on the JMh curves and 9–9 on the modCAM16 curves.

* **Midtone Contrast** favors modCAM16 6–2 across eight photographs,
  3–1 in each direction and 3–1 under each display transform.
* **Darkening midtones or lowering highlights** favors JMh 6–1 with
  one Same across eight photographs. The corresponding lifts split
  3–4 with one Neither.
* **White Contrast** splits 4–4. Three of the four JMh wins come from
  one photograph (004, 021, 039). Five of eight **Toe Lift** cases
  received Same or Tie.

JMh leads 9–5 with ACES 2.0 and modCAM16 leads 12–7 with OpenDRT.
Only 004 and 039 repeat the same photograph, edit and neutral curve
across transforms. Both favor JMh. The aggregate difference cannot
establish a display-transform effect.

Comments on 016 and 017 describe fluorescent red and faces with JMh.
In 031 the fluorescent face occurs with modCAM16. Even within one
photograph, 016 favors modCAM16 for reducing midtone contrast and
034 favors JMh for reducing contrast at white. These results support
evaluating Tone separately from Warp Density. They give little reason
to replace the standard Tone response across all edits.

#### PG-Tone-002 · H–K compensation within JMh

This follow-up isolates the Tone brightness coordinate in PG 0.1.2.
Both alternatives enter and leave the same signed ACES JMh chart.
The native version applies the neutral curve to `abs(J)`. The
[compensated version](src/pg012_tone.py) evaluates it at
`H = sqrt(J² + 55 M)`, where M is native ACES colorfulness. Given
the target height Y, scale J and both color components by the same
positive factor s. The existing analytical ray formula solves
`J² s² + 55 M s = Y²`, preserving hue and the sign of J. At zero J
with nonzero M the equation is linear. Black stays black. The inverse
uses the same formula with the inverse neutral curve. The coefficient
55 comes from the Warp Density experiment and stays fixed throughout.

The [renderer](src/pg012_tone_scenes.py) replays all 40 trials on
the same 18 photographs, including the same two strengths and display
transform. Twenty trials use each of the original neutral curve sources.
In both cases the colored pixels use JMh. Warp, Black Level, other Grade
adjustments and PG Output remain inactive. The maximum normalized AP1
disagreement on the 2,054-sample neutral ramp across all 40 curves was
2.27 × 10⁻¹⁵ or less.

The first study's key fixes the trials independently of the scores.
The [packager](src/pg012_tone_review.py) checks the settings and
requires identical JPEG hashes for Original and both native JMh edits.
Round 002 has a new order, side assignments, first views and browser
storage. The Large A/B difference meets the same visibility threshold
in 37 of 40 cases. Retain all 40 to keep the trials paired. The initial
selection favored visible differences between JMh and modCAM16, so the
results describe that selection. Familiar photographs can affect votes.

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1.2/tone-review-002
buck2 test --remote-only "$fit:pg012-tone-hk-tests"
buck2 build --remote-only "$fit:pg012-tone-hk-review" --out "$dest"
buck2 build --remote-only "$fit:pg012-tone-hk-inventory[summary]" --out "$dest-summary.json"
```

Serve only `$dest` with the same Docker setup using container name
`perceptual-grade-tone-review-002`. Score as in round 001 and save
`scores/PG-Tone-002-scores.json` to enable `:pg012-tone-hk-votes`.
Join the decoded judgments across studies on `id`. The anonymous
pair numbers are local to each round.

#### PG-Tone-002 results

The [completed review](scores/PG-Tone-002-scores.json) contains 40 votes
and one comment. Rebuild the decoded scores from the repository root with

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:pg012-tone-hk-votes --out buck-out/pg-0.1.2/tone-votes-002
```

| Edit | Native JMh | JMh with H–K | Same | Tie |
|---|---:|---:|---:|---:|
| Lift the toe | 0 | 1 | 3 | 0 |
| Deepen the toe | 1 | 0 | 3 | 0 |
| Lift midtones | 3 | 1 | 0 | 0 |
| Darken midtones | 2 | 2 | 0 | 0 |
| Lift highlights | 2 | 2 | 0 | 0 |
| Lower highlights | 1 | 0 | 1 | 2 |
| Increase midtone contrast | 1 | 3 | 0 | 0 |
| Reduce midtone contrast | 2 | 2 | 0 | 0 |
| Increase contrast at white | 0 | 3 | 0 | 1 |
| Reduce contrast at white | 3 | 1 | 0 | 0 |
| **Total** | **15** | **15** | **7** | **3** |

No pair received Neither. The decisive votes split evenly for ACES 2.0
(8–8) and OpenDRT (7–7). Native and compensated JMh scored 6–7 on the
native neutral curves and 9–8 on the modCAM16 neutral curves. Giving
each photograph one total vote yields 7.33 native, 6.33 compensated
and 4.33 Same or Tie. Eight photographs favor native JMh, five favor
compensation and five have equal win counts. The reviewer chose B on
20 of 30 decisive trials, split 9 native to 11 compensated. The first
image shown received 16 votes and the second received 14.

Contrast increases give the clearest directional result. Across eight
distinct photographs, compensation wins 6–1 with one Tie, including
three wins under each display transform. For contrast reductions,
native JMh wins 5–3 across six photographs. Six of eight Toe trials
looked the same. Among the 37 cases that passed the visibility screen,
native JMh and compensated JMh score 14–15 with six Same and two Tie.

| Round 001 choice | Round 002 native JMh | Round 002 JMh with H–K | Round 002 Same or Tie |
|---|---:|---:|---:|
| Native JMh | 9 | 4 | 3 |
| modCAM16 | 6 | 9 | 2 |
| Same, Tie or Neither | 0 | 2 | 5 |

Among 28 trials with a decisive vote in both rounds, nine favor native
JMh both times, nine favor both alternatives over native JMh and ten
switch. The alternatives never competed directly. This limits how much
of the first round's preference can be attributed to H–K alone.

Compensated JMh wins all three trials with a fluorescence complaint in
round 001. The earlier complaint concerned native JMh on red (016 → 034)
and faces (017 → 026), and modCAM16 on a face (031 → 012). The comment
on 034, “Definitely B”, favors compensation for reducing midtone contrast.
On the same photograph under ACES, reducing contrast at white (034 → 016)
favors native JMh in both rounds. The scores establish the preference
without identifying which artifact changed. This small subset and the
contrast increases merit follow-up. The overall results support keeping
native JMh as the default Tone response.

### PG-HK-001 · Hue weighting in Warp and Tone

This [LUT-fit trial](src/pg_hk.py) keeps the signed PG 0.1.2 JMh chart,
60 Grade sliders, 3 Output sliders and rounded landmarks. It gives Warp
and Tone a common measure of brightness

```text
H² = J² + 55 e(h) M
```

* **Flat** sets `e = 1`. This combines the rounded Warp Density
  coefficient with the compensated Tone law from PG-Tone-002.
* **ACES-inspired** uses the reciprocal of the hue series in
  [ACES chroma compression](https://github.com/aces-aswf/aces-core/blob/069b0bc3e1f6c62820f19fdae2fecec3f4fc0f80/lib/Lib.Academy.OutputTransform.ctl#L412-L472).
  ACES divides colorfulness by a hue-dependent normalization during
  rendering. Using that shape for H–K is an experimental choice here.
  ACES leaves eccentricity out of the JMh input transform.
* **modCAM16-inspired** uses the four harmonics in
  [Hellwig's eccentricity factor](src/metric.py).

Each weight has mean one over uniform hue. The ACES-inspired curve uses
4,096 uniform angles for normalization. Equal means leave room for a
different average effect in photographs with uneven hue distributions.
The factor enters only H. The native saturation coordinate, hue mapping,
regional controls and Relative Chroma Output keep their definitions.

Warp first applies the usual hue and density moves. It then scales
the resulting ray to retain **input** H. For a pure hue move this can
change J when the destination hue has a different weight. Tone uses
the existing spline on H and keeps its input ray. For either stage,
the destination ray `(J′, M′, h′)` and target `T` give the scale

```text
d = 55 e(h′) M′
s = 2 T² / (hypot(d, 2 J′ T) + d)
```

Use unit scale at the origin. Positive scaling preserves the sign of J
and works at zero J with nonzero M. The reverse Warp undoes the native
move and recomputes the term on the recovered ray. Reverse Tone uses
the inverse spline. Neither stage requires a search. The API
`pg_hk.evaluate_ap1` accepts `law="flat"`, `"aces_norm"` or `"hellwig"`
and the usual PG 0.1.2 settings. The standard evaluator is unchanged.

#### Photographs and edits

The [design](src/pg_hk_edits.py) assigns one edit and one display
transform per photograph. Eight photographs exercise each group.
All start at reset and use the same slider values for all three laws.
Each group covers both directions of the controls in aggregate.

| Group | Edits | Small | Large |
|---|---|---:|---:|
| Tone | Input Midtones | ±0.5 EV | ±1.25 EV |
| Tone | Input Highlights | ±0.75 EV | ±1.75 EV |
| Tone | Midtone Contrast and White Contrast | ±0.5 stop | ±1.25 stops |
| Warp Density | Six hue anchors | ±25% | –60% or +75% |
| Warp Density | Two opposite midpoints | ±0.25 stop | ±0.75 stop |
| Warp Hue | Six hue anchors | ±8° | ±20° |
| Warp Hue | Two opposite midpoints | ±25% | ±65% |

The [renderer](src/pg_hk_frames.py) screens 24 edits on each of the
100 pinned B22 photographs. This excludes the 18 reserve frames used
for the two Tone reviews. Each selected photograph gets a complete
native-resolution render. The study bypasses PG Output. Each half uses
equal numbers of ACES 2.0 and OpenDRT v1.1.0 Standard SDR 100-nit views,
converted to sRGB JPEGs with an embedded profile.

The [selection](src/pg_hk_select.py) requires a visible Large edit under
flat compensation against Original. The threshold is an Oklab distance
of 0.025 across at least 0.5% of 4×4 blocks or half of a 64×64 window.
Each slot has a second candidate for native replay. The 12 **typical**
photographs are selected first with seeded random priorities among
eligible frames. Differences between the laws never influence this
selection. For the remaining 12 **strong** photographs, maximize a
combined score across the three comparisons. For each comparison add
the threshold pass indicator, changed frame fraction, one tenth of
the maximum local fraction, RMS distance and 99.5th percentile distance.
Recheck the actual JPEGs, keep the first qualifying typical candidate
and use the higher scoring qualifying strong candidate. Every slot
retains its three comparisons, including subtle differences.

#### Blind review and interpretation

The [schedule](src/pg_hk_review.py) uses three blocks of 32. Each
photograph contributes one primary comparison per block and all
three matchups across the review. Each block balances which law is
A and which appears first. Within each group, sample and matchup
the four photographs cover all four combinations of those two choices.
Separate checks use identical edits and swapped presentations. The
site contains only the anonymous JPEGs, instructions, starting views,
empty CSV and the study fingerprint. Only serve the review directory.

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1.2/hk-review-001
buck2 test --remote-only "$fit:pg-hk-tests"
buck2 build --remote-only "$fit:pg-hk-review" --out "$dest"
```

Use the [Docker example](#reproduction-and-blind-review) with container
name `perceptual-grade-hk-review-001` and source `$PWD/$dest`. Compare
Original (0), Small (4) and Large (5) with A (1), B (2) or Both (3).
Choose A or B across both strengths. Use S for visually indistinguishable,
T for different but equally good and N if both are unacceptable. Enter
notes before choosing. Arrow keys navigate. The browser saves progress
locally. Export CSV for backup and export one JSON file after 96 choices.

Save the complete export to `scores/PG-HK-001-scores.json` to enable
`:pg-hk-votes`. Keep the following private until the review is complete.

```sh
buck2 build --remote-only "$fit:pg-hk-votes" --out buck-out/pg-0.1.2/hk-votes-001
buck2 build --remote-only "$fit:pg-hk-diagnostics" --out buck-out/pg-0.1.2/hk-examples-001
buck2 build --remote-only "$fit:pg-hk-inventory[measurements]" --out buck-out/pg-0.1.2/hk-measurements-001.json
```

The [report](src/pg_hk_report.py) verifies the fingerprint and requires
one vote for every case. It counts only the 72 primary comparisons for
preference. A, B and Tie indicate a visible difference. Same indicates
none. Neither leaves visibility unknown. The detected fraction uses
all trials in its denominator. The 12 identical checks measure false
alarms and the 12 swapped repeats measure agreement after decoding.
Review those results alongside first-view and side preferences.

The primary analyses use 12 typical photographs per matchup. Estimate
the net preference as the difference in win counts divided by all
photographs in that matchup. Use 10,000 whole-photograph bootstrap
resamples for 95% percentile intervals and exact two-sided sign tests
on decisive votes, with Holm correction across the three matchups.
The strong sample and subgroup counts are descriptive. Diagnostics
include signed changes in J before display on a fixed 128×128 stratified
sample, delivered JPEG differences and examples of large changes.

Keep flat as the working candidate unless a hue-dependent law beats it
on typical photographs after correction at 0.05 and the effect holds
up on repeated presentations. Treat inconsistent votes or strong
presentation biases as reasons to investigate. With one observer and
few photographs, an inconclusive test cannot establish equivalence.
This comparison isolates eccentricity within compensated JMh. It cannot
decide whether compensation itself is preferable to preserving native J.

#### PG-HK-001 results

The [completed review](scores/PG-HK-001-scores.json) contains 96 scores
and one comment. PG 0.1.3 adopts flat compensation in Warp Density only.
The two hue-dependent weights won four direct comparisons against flat,
all on just two photographs in the strong sample. Neither beat flat on
any typical photograph.

| Sample | Matchup | Wins in listed order | Same | Tie | Neither |
|---|---|---:|---:|---:|---:|
| Typical | Flat vs ACES-inspired | 1–0 | 11 | 0 | 0 |
| Typical | Flat vs modCAM16-inspired | 0–0 | 12 | 0 | 0 |
| Typical | ACES-inspired vs modCAM16-inspired | 0–1 | 11 | 0 | 0 |
| Strong | Flat vs ACES-inspired | 0–2 | 9 | 1 | 0 |
| Strong | Flat vs modCAM16-inspired | 1–2 | 8 | 1 | 0 |
| Strong | ACES-inspired vs modCAM16-inspired | 1–1 | 9 | 1 | 0 |

The reviewer saw differences in 2/36 typical comparisons (5.6%, 95%
photograph bootstrap interval 0–13.9%) and 10/36 strong comparisons
(27.8%, 5.6–52.8%). Each typical matchup had at most one decisive vote.
All three Holm-adjusted p-values were 1, with the empty comparison
assigned 1 by convention. There is too little preference evidence to
rank the laws reliably. Eighteen of the 24 photographs received Same
in all three comparisons. Six comparisons under each display transform
showed a visible difference.

| Edit | Flat wins | ACES-inspired wins | modCAM16-inspired wins | Same | Tie |
|---|---:|---:|---:|---:|---:|
| Tone | 0 | 1 | 2 | 21 | 0 |
| Warp Density | 0 | 0 | 0 | 24 | 0 |
| Warp Hue | 2 | 2 | 2 | 15 | 3 |

All 12 identical checks received Same. All 12 swapped repeats reproduced
the original outcome, including ten Same, one Tie and one decisive
preference. Only that last case tested whether a preference repeated.
Across the nine primary decisive votes, A won five and B won four.
The first view won four and the second won five.

* **Midtone Contrast** accounts for every Tone preference. On the
  red and blue interior under OpenDRT (`SRIC_vwg_gamut-mapping.01018.exr`),
  the reviewer ranked modCAM16-inspired above ACES-inspired above flat
  (024, 035, 066). Pair 055 repeated 024 with swapped sides. At Large
  the mean changes in signed J were −2.60, −3.30 and −2.13 respectively.
* **Blue–Magenta midpoint Hue** on the portrait with a violet backdrop
  (`ACES_OT_VWG_SampleFrames.0058.exr`) drew “Definitely A” in 062.
  A used ACES-inspired weighting and B used flat. The reviewer also
  chose modCAM16-inspired over flat in 089 and marked the two weighted
  versions Same in 005. At Large the ACES-inspired and modCAM16-inspired
  versions raised mean J by 1.15 and 0.78. Flat preserved J.
* **Blue Hue** in the neon bar under OpenDRT produced a different
  ordering. Flat and ACES-inspired looked the same (019) and both beat
  modCAM16-inspired (050, 083). Green Hue accounted for all three Ties.
  In the typical sample flat beat ACES-inspired on Yellow–Green midpoint
  Hue (056) and modCAM16-inspired beat ACES-inspired on Red Hue (074).
* **Density** received Same throughout, even though nine Large comparisons
  passed the numerical screen. The screen can flag localized differences
  that carry little weight in a whole-image judgment.

Flat compensation keeps J unchanged on a pure Hue edit. The other laws
can lighten or darken a color as its hue changes. The measured J changes
help describe what differed, but the votes alone cannot identify why
one rendition was preferred.

### Warp Density matching study

This [LUT-fit experiment](src/jmh_density.py) uses PG 0.1.2 as the
baseline. PG 0.1 scaled the warped ray to preserve `J_A² + 66 C`. The
PG 0.1.2 Warp changes M at fixed J. Increasing Red Density can
therefore add considerable colorfulness with very little darkening.
The experiment matches the **change produced by the same physical
slider edit** in PG 0.1. It keeps all PG 0.1.2 landmarks, slider
ranges, hue mapping and Output behavior.

For a point `(J, u, v)` with `M = hypot(u, v)`, let `N` be the
radius after native Warp. Scale all three resulting coordinates by
the positive solution of

```text
E = J² + a M + b M²
(J² + b N²) s² + a N s = E
r = sqrt(E)
t = a N / (2 r)
s = r / (sqrt(J² + b N² + t²) + t)
```

Use scale 1 at zero energy. For nonnegative coefficients and positive
Warp gains, the scale preserves hue and the sign of J. It also preserves
the requested gain in M/|J| away from J = 0. The inverse recovers the
input hue, applies the reciprocal density gain and uses the same root.
At J = 0 with M > 0, every compensated variant retains M. Hue can still
change. At black and on the neutral axis Density has no effect.

The [calibration](src/jmh_density_calibrate.py) fits a alone, b alone
and both together. Only this offline fit uses an optimizer. All 48 edits
start at reset. Each of six radial controls moves by −25%, −60%, +25%
and +75%. Each of six midpoint controls moves by ±0.25 and ±0.75 stops.
The 256 chart uses the 100-scene photographic profile. For each of
modCAM16-UCS, Oklch and Oklch+, compare the edit deltas in common
coordinates, weight squared distances by the profile and normalize
by the PG 0.1 training response energy. Average the three scores.
The other half of the chart ranks the designs. Prefer one coefficient
within 1% of the best score. Compare that lead with current PG 0.1.2
and with the next distinct candidate.

The [short refits](src/jmh_density_fit.py) use all nine private target
grades and the standard solver. The two starting points get 12 pilot
and up to 60 main iterations each. The solver may add a constrained
refit when the free matrix falls outside the slider domain. A separate
[budget check](src/jmh_density_budget.py) runs the same constrained
refit for every design on grades where any design required it. Both comparisons use
photographic holdout and independent 512 validation, with settings
chosen on training only. The [precision replay](src/jmh_density_precision.py)
separates isolated Warp errors from full open Grade errors in stored
AP1. It also repeats float32 with the same sliders and compensation
disabled. These numerical checks use the standard solver winners.

The [photographic review](src/jmh_density_scenes.py) uses 18 reserve
EXRs outside the weighting corpus, with the open Grade followed by
either ACES 2.0 or OpenDRT v1.1.0 Standard at 100 nits. Both Rec.709
SDR outputs are converted to tagged sRGB JPEGs at native resolution.
The Large A/B comparison and the Large reference against Original
must both pass the visibility screen on decoded images. An Oklab
distance of at least 0.025 must cover 0.5% of the 4×4 blocks or half
of one 64×64 region. The 36 selected cases emphasize increasing Red
Density. Scores describe these visible cases.

Build from the repository root. The review and tests use public
inputs. The report also needs the private 256 and 512 target grades.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 build --remote-only "$fit:jmh-density-review" --out buck-out/pg-0.1.2/density-review
buck2 test --remote-only "$fit:jmh-density-tests"
buck2 build --remote-only "$fit:jmh-density-report" --out buck-out/pg-0.1.2/density-study
```

Serve only `density-review`. Keep `:jmh-density-inventory[key]` private.
The numerical report contains `summary.md` and `report.json`, including
the calibration, 768 swatches, fitted settings, limits and round trips.

Use **R** for the edited PG 0.1 reference and **0** for the unedited
photograph. Compare **1** (A), **2** (B) and **3** (both) at **4** (Small)
and **5** (Large). Vote **A** or **B** for the closer match, **S** if
the alternatives look identical, **T** if different but equally close,
or **N** if neither matches. Export JSON after scoring every pair.
Place the file in `scores/JMh-Density-001-scores.json` here and build
`:jmh-density-votes` to get individual judgments and tallies by
comparison, view and control. Scene-weighted counts give a photograph
one total vote within each group.

### PG 0.1.1 Toning Shadows experiment

PG 0.1.2 raises Toning Shadows from −16.5 to **−8.5 EV**. At the new
landmark (0.560714 nits, J = 6.20714), the same unclipped Gizmo drag
produces 14.09 times the previous tint offset. The confirmation fits
increased mean photographic holdout loss by 0.529% across nine grades.
The largest increase was 4.853% on open XYZ 5219. Moving another half
stop to −8 EV raised that grade’s loss by 13.643% over the same baseline.

The [sweep](src/pg011_shadows_fit.py) moves only Toning Shadows, in half
stops from −16.5 through −5.5 EV relative to 203 nits. Low Midtones stays at −5 EV.
All 60 open Grade controls can move, plus three AP1 Output controls for
the seven OpenDRT v1.1.0 display looks. The other two looks use open XYZ.

The Shadows weight rises from black with a smoothstep, then falls
linearly to zero at Low Midtones. For Shadows and Low Midtones at S and L in J,
with tint pairs U and V, the transferred Shadows tint at S′ is
`V + (U − V) × (L − S′) / (L − S)`. This preserves both opponent
offsets for |J| at or above the higher Shadows landmark. The fit can
then adjust the tint freely. Every position starts from the same nine
[saved grades](pg01_jmh_toe_005.json), with Toe Lift expressed in the
current sign convention.

The screen adds one neutral start to this transfer and runs 12 pilot
steps and up to 60 main steps per start. Confirmation adds four fresh
starts to the transfer and uses 12 and 500 steps. Each budget has its
own refitted baseline. The optimizer selects settings using the standard
three-metric training objective. The [decision](src/pg011_shadows_report.py)
uses only photographic 256 holdout loss. Compute each grade’s percentage
change first, then average the nine changes. Stop at the first confirmed
mean above +2% or individual change above +10% and move back half a stop.
An isolated failure needs a repeat with both adjacent solutions as
additional starts. The independent 512 replay, inverse, slider limits
and pre-Toning lightness coverage are diagnostics.

With the private 256 and 512 grades installed, run the study from the
repository root. The tests use the public frozen settings alone.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 test --remote-only "$fit:pg011_shadows_tests"
buck2 build --remote-only --show-output "$fit:pg011-shadows-screen[summary]"
buck2 build --remote-only "$fit:pg011-shadows" --out buck-out/pg-0.1.1/toning-shadows
```

The output directory contains `summary.md` and `result.json`. The
[Buck targets](pg011_shadows.bzl) index half-stops from 0 to 22.
For example, `:pg011-shadows-screen-15` contains the nine −9 EV fits.
The confirmation list records the positions used to bracket the crossing.
If the data changes, update that list using the new screen and extend
the bracket until the report can establish adjacent passing and failing
positions or confirm the upper bound.

#### Toning Shadows results

**−8.5 EV** (0.560714 nits, J = 6.20714) is the last passing half-stop
before three consecutive failures. The screen first failed at −8.5 EV.
The longer fit brought the largest increase there down from 11.26% to
4.85%. The table shows the longer fits. Each validation column averages
the individual percentage changes within its group.

| Shadows EV | Holdout mean | Worst grade | XYZ 512 | Display 512 | Decision |
|---:|---:|---:|---:|---:|---|
| −16.5 | 0 | 0 | 0 | 0 | Baseline |
| −9 | −0.67% | +0.02% | −0.45% | +0.06% | Pass |
| −8.5 | +0.53% | +4.85% | +2.21% | +0.07% | Pass |
| −8 | +1.52% | +13.64% | +9.46% | +0.11% | First failure |
| −7.5 | +1.92% | +10.26% | +12.67% | −3.09% | Fail |
| −7 | +1.99% | +10.62% | +13.27% | −2.88% | Fail |
| −6.5 | +1.56% | +8.57% | +10.08% | −2.35% | Later pass |

Open XYZ 5219 sets the limit. Between the −8.5 and −8 EV fits, its
photographic holdout weight in the smooth fade grew from 3.24% to
21.04%. Its independent error rose by 4.43% and 18.91% respectively
against baseline. Different starts won across positions. The later
pass at −6.5 EV does not establish a continuous range of usable settings.

At baseline, the fade carried zero holdout weight in all nine grades,
while the falling segment carried 39.99% on average. At −8.5 EV these
figures become 0.36% and 38.93%. For the same unclipped Gizmo drag,
the Shadows tint displacement rises from 2.24% to 31.57% of
Low Midtones, a factor of 14.09. This measures control sensitivity.
It does not predict the magnitude of the visible edit. Both fits had
five Grade and two Output limit hits. The −8.5 EV confirmation had
zero inverse misses, with maximum normalized error 4.90 × 10⁻⁹.

## PG 0.1 JMh and the three continuous refits

This LUT-fit study compares **PG 0.1**, **PG 0.1 Oklch** and **PG 0.1 JMh**.
Each label in this comparison denotes a separately refitted layout.
The historical PG 0.1 baseline used its own rounded landmarks.

### What JMh means here

The [working-space conversion](src/ok_jmh.py) follows the Academy’s
[ACES 2 input conversion](https://github.com/aces-aswf/aces-core/blob/069b0bc3e1f6c62820f19fdae2fecec3f4fc0f80/lib/Lib.Academy.OutputTransform.ctl#L926-L999).
It uses the ACES white and sharpened CAM16 primaries, the dim surround,
and the ACES viewing constants `Y_w = 100`, `Y_b = 20`, `L_A = 100`.
An AP1 neutral of 1 represents 203 scene nits and maps to J = 100.
The [reference test](tests/ok_jmh_test.py) compares forward and inverse
conversion with OpenColorIO’s ACES 2 JMh function on AP0 inputs.

The Grade stores `(J, M cos h, M sin h)`. Tone scales the signed ray,
regional saturation uses |J|, and Toning edits the opponent axes.
Saturation Contrast pivots at `M = pivot × |J|`. All colorfulness controls
use native M, including Warp’s neutral protection. There is no six-bar
scale, hue eccentricity multiplier or H–K lightness correction. The
61 Grade and three forward-only Output controls retain their PG roles.
The same slider setting can produce different changes in the image.

Two extensions keep the open Grade reversible on signed, unbounded AP1.
The achromatic power preserves the sign of its input and keeps both
opponent coordinates even at J = 0. For each adapted cone response, let
`t = (F_L × |cone|)^0.42 / 27.13`. Use the ACES magnitude `t / (1 + t)`
up to t = 1, then `(1 + t) / 4`, restoring the sign in both branches.
The join matches value and first derivative. Both branches have direct
inverses. PG 0.1.2 retains both extensions.

Relative Chroma uses a separate JMh boundary for AP1, Rec.2020 and
Rec.709. Calibration locates RGB zero crossings offline. Each 33 × 96
table follows the three moving primary hues and interpolates reciprocal
radius. The pixel path only looks up capacity at the original and
Density-adjusted lightness. The [audit](src/ok_jmh_audit.py) samples
96,256 additional points per gamut, including both sides of the primary
ridges. It also bounds how absolute M changes with Strength in every
cell over the entire Density range of −0.6 to +1.

All three tables stayed inside the direct boundary on these probes. The
largest loss of available M was 1.23% or less. Around 452,000
neutral-equivalent nits, the table can locally decrease with increasing J
even where the direct capacity increases. This is an interpolation artifact.
Increasing Strength still never increases absolute M. The lower bound on
its logarithmic slope against the retained fraction was 0.2108.

### Reproduce the three-way comparison

The [nine grade returns](#grade-a-chart-in-another-application) for both
chart sizes are required for the study. The tests and conversion audit
can run without them.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 test --remote-only "$fit:ok_jmh_tests" "$fit:ok_model_tests" "$fit:ok_reference_tests" \
  "$fit:ok_place_tests" "$fit:ok_score_tests" "$fit:ok_pair_tests" "$fit:ok_report_tests"
buck2 build --remote-only "$fit:pg01-jmh-audit" --show-output
buck2 build --remote-only "$fit:pg01-jmh-study" --out buck-out/pg-0.1/jmh
buck2 test --remote-only "$fit:pg01_jmh_browser_tests"
```

Open `index.html` offline to inspect scores, fitted controls, travel,
landmarks, response curves and inverse errors. `summary.md` gives the
side-by-side tables. `report.json` keeps the input fingerprints, placement
trials, solver records, full precision settings and per-grade replay.
The intermediate targets are `:pg01-jmh-layouts`, `:pg01-jmh-fits` and
`:pg01-jmh-validation`.

The [matched fitting procedure](#matched-fitting) below also applies here,
with a budget of 250 main steps throughout. Fixed fits initialize four
joint placement searches per space. Each search fits 14 continuous
landmarks shared by all nine grades. Fresh two-start fits use the selected
layout, with a 12-step pilot and the same 0.008 travel penalty. Only these
final refits enter the comparison. No landmark rounding occurs.

JMh changes the grading space only. Open XYZ and AP1 with OpenDRT v1.1.0
Standard each carry half the score. Every model uses the same 100-scene
photographic weights and the same three normalized metrics, modCAM16-UCS,
Oklab and Oklch+. The report ranks the 256 holdout and independent 512
chart separately. It also shows uniform weights and equal grade weights.

The numerical replay stores open AP1 before inversion at each precision.
For each pixel the error is the largest channel value of
`|restored − source| / (1 + |source|)`. The signed group contains inputs
with any negative AP1 channel. The two sign groups retain their shares of
total weight in the forward scores. Inverse percentiles within a group
use that group’s own weight. The 2e−8 float64 check remains a diagnostic.
Finite round-trip errors do not change the forward ranking. Nonfinite
results, unrecoverable sliders and invalid gamut checks stop the study.

### Results with 250-step continuous refits

The first four error columns use photographic weights. Open XYZ and
Display give the two components of validation. The final column weights
eligible validation colors uniformly, retaining the training normalizers.
Lower is better within each column.

| Model | Holdout | Validation | Open XYZ | Display | Uniform validation |
|---|---:|---:|---:|---:|---:|
| PG 0.1 | 0.043519 | 0.071294 | 0.087149 | 0.055438 | 4.2516 |
| PG 0.1 Oklch | 0.040917 | 0.058564 | 0.061757 | 0.055372 | **3.4449** |
| PG 0.1 JMh | **0.039176** | **0.052550** | **0.051061** | **0.054039** | 5.1470 |

**JMh is the strongest candidate for further study.** It reduced balanced
photographic error by 9.98% on holdout and 26.29% on validation relative
to refitted PG. It also led with equal grade weights. All three metrics
favored JMh on validation. Oklab alone favored Oklch on holdout.

Open XYZ accounted for 96.3% of the balanced validation improvement over
PG. JMh reduced Open XYZ error by 41.4% and display error by 2.5%.
The gain held for both signs of AP1. Signed inputs had 5.11% of validation
weight and accounted for 71.8% of the gain. On holdout, nonnegative
inputs accounted for 94.6% of the gain.

The ranking depends on the colors and looks. On 2383 alone the JMh
photographic validation error was 0.22125 against PG’s 0.15306. The same
open 5219 grade that drove much of the photographic gain caused the
largest uniform regression. Its uniform validation error was 18.660 for
JMh, 14.767 for PG and 11.636 for Oklch. Check these colors before
considering a change to the standard.

| Model | Slider hits | Float64 misses | With photo weight | Float32 photo p99.9 | Float32 worst | Float32 above 0.01 |
|---|---:|---:|---:|---:|---:|---:|
| PG 0.1 | 3 | 1 | 0 | 1.54e−5 | 0.115 | 13 |
| PG 0.1 Oklch | 6 | 15 | 5 | 7.70e−6 | 1.095 | 222 |
| PG 0.1 JMh | 9 | 2 | 0 | 7.53e−6 | 0.244 | 28 |

Each row covers 2,949,120 open round trips per precision. Every float64
miss occurred on a signed AP1 input. JMh’s worst float32 error on
nonnegative inputs was 0.00540. Its 28 errors above 0.01 were all on
signed inputs and carried about 8 × 10⁻¹¹ of the photographic mass.
The float32 forward replay preserved the rankings. These CPU results
do not establish shader precision.

All twelve placement searches used the full 250 iterations. The
selected PG layout had no binding constraint. Oklch reached the 10%
minimum upper ramp width. JMh reached both that width and the 5%
minimum lower width. All artificial search limits stayed clear.
JMh also reached −6 EV Linear Exposure in two 8547 fits. The solver
needed constrained Linear recovery in six JMh grades, four Oklch grades
and one PG grade. Treat these as matched iteration limits with varying
recovery work. Convergence remains unconfirmed. Keep the product model
unchanged while investigating slider travel and extreme signed colors.

## PG 0.1 JMh landmark rounding

The rounding study uses fresh fits for every comparison. **PG 0.1** keeps
the shipped landmarks. **Free JMh** fits 14 positions. **Fixed JMh**
fits 11 with Tone Highlights, Toning Highlights and the Regional Saturation
peak at exactly 1,000 nits. White stays at 203 nits. The free-to-fixed
change measures the cost of those three constraints. The fixed-to-rounded
change measures the cost of the grid. The earlier 250-step results have a
different budget and a different PG reference.

### Reproduce the JMh search

Use the same nine pairs of [grade returns](#grade-a-chart-in-another-application)
and the 100-scene profile from the continuous comparison.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 test --remote-only "$fit:jmh_grid_tests" "$fit:jmh_decide_tests" "$fit:jmh_result_tests" \
  "$fit:jmh_frozen_tests" "$fit:jmh_report_tests"
buck2 build --remote-only "$fit:pg01-jmh-round-study" --out buck-out/pg-0.1/jmh-round
buck2 test --remote-only "$fit:pg01_jmh_round_browser_tests" "$fit:pg01_jmh_round_replay_tests" \
  "$fit:pg01_jmh_round_export_tests"
```

Open `index.html` offline for the score tables, per-grade slider settings,
response plots and signed AP1 diagnostics. `summary.md` gives the tables
in text. `report.json` includes the placement seeds, training screens,
all finalists, per-grade losses, control travel, sensitivity and input
fingerprints. The `[selected]` subtarget exports a separate `selected.json`
with the rounded layout and nine physical settings, or JSON `null` if no
candidate qualifies.

### How the landmarks are chosen

1. Initialize both [placements](src/jmh_place.py) with the same nine
   250-step JMh fits. Run four seeds for up to 300 joint steps each.
   The objective uses the same normalized mixed loss as the continuous
   comparison, with a small quadratic cost for regional widths below
   7.5%, 7.5%, 12.5% and 12.5%. An artificial search limit on any seed
   triggers a wider search for all four. Physical control limits and
   ordering constraints stay fixed.
2. [Screen](src/jmh_screen.py) the primary and fine [grids](src/jmh_grid.py)
   on 1,024 training samples per grade drawn in proportion to photographic
   weight. Start at the nearest legal grid positions and include the exact
   18% grey option. Two sweeps retain eight layouts per block, with up to
   30 adjustment steps. Transfers keep Tone inputs in absolute nits and
   preserve Black lift. A smaller endpoint must still permit all nine lifts.
3. Confirm the three references and up to six distinct rounded finalists
   with four fresh starts per grade, 12-step pilots, up to 500 main steps
   and the 0.008 travel penalty. Reported losses exclude penalties.
   Open XYZ and Display carry half the balanced score each. Display
   uses AP1 with OpenDRT v1.1.0 Standard.
4. [Select](src/jmh_decide.py) using the nine individual photographic
   holdout percentage changes from fixed JMh. Give each grade one vote.
   The mean increase may be at most 2% and the worst at most 10%.
   The raw regional response must be C² with interval widths strictly
   above 5%, 5%, 10% and 10%. Prefer fewer active nondefault Grade
   endpoints and blocked controls. Within one percentage point of the
   best mean at that count, prefer fewer Output hits, coarser positions,
   more exact photographic anchors, lower mean and finally layout ID.
   If none qualify, screen one finer grid around the two closest misses
   and confirm up to six new candidates under the same rules.
5. Only after `:jmh-round-decision` freezes the choice, [replay](src/jmh_replay.py)
   the independent 512 chart and stored float32 and float64 AP1 colors.
   One-tick sensitivity measures training loss without refitting.
   Absolute Tone input nits and Black lift stay fixed in those probes.
   Finite inverse errors are diagnostics and cannot promote a runner-up.

| Position | Primary | Fine | Local refinement |
|---|---:|---:|---:|
| Tone and Toning relative to 203 nits | ½ EV | ¼ EV | ⅛ EV |
| Black endpoint | 5 J | 5 J | 2.5 J |
| Raw saturation pivot | 0.05 | 0.01 | 0.005 |
| Regional fractions | 0.05 | 0.025 | 0.0125 |

### Rounded JMh candidate

**Layout 5, exact 18% grey**, won the 256 holdout decision. Four of the
six finalists qualified, so no finer search ran. The
[frozen research candidate](pg01_jmh_rounded.json) contains its 14
positions, nine sets of named sliders, calibration, chart fingerprints
and scores. The production reference at the time was PG 0.1.

| Landmark | Free JMh | Fixed peaks | Selected |
|---|---:|---:|---:|
| Tone Low Midtones | −13.189 EV | −13.247 EV | −13.25 EV |
| Tone Midtones | −3.484 EV | −3.318 EV | 18% grey (36.54 nits) |
| Tone Highlights | 1,031.96 nits | 1,000 nits | 1,000 nits |
| Toning Shadows | −14.876 EV | −16.521 EV | −16.5 EV |
| Toning Low Midtones | −5.249 EV | −5.007 EV | −5 EV |
| Toning Midtones | −1.962 EV | −1.720 EV | −1.75 EV |
| Toning Highlights | 823.98 nits | 1,000 nits | 1,000 nits |
| Black endpoint | 46.039 J | 44.726 J | 45 J |
| Raw saturation pivot | 0.58874 | 0.58651 | 0.59 |
| Regional low | 0.08726 | 0.10037 | 0.10 |
| Regional lower bend | 0.15836 | 0.17238 | 0.175 |
| Regional mid | 0.37666 | 0.37899 | 0.375 |
| Regional upper bend | 0.50050 | 0.51283 | 0.525 |
| Regional peak | 3,559.40 nits | 1,000 nits | 1,000 nits |

EV positions are relative to 203 nits. The two deepest anchors are
unusually dark. Tone Low Midtones is 0.02084 nits and Toning Shadows
is 0.00219 nits. The Black endpoint at 45 J corresponds to 36.65 nits,
close to Tone Midtones. The regional widths are 7.5%, 20%, 15% and
47.5%. The C² check found no overshoot or reversed bend. At a two-stop
edit, peak absolute curvature in normalized coordinates was 290.91
against 299.06 for fixed JMh and 72.18 for shipped PG.

| Model | Holdout | Validation | Open XYZ validation | Display validation | Uniform validation |
|---|---:|---:|---:|---:|---:|
| PG 0.1 shipped | 0.043956 | 0.068154 | 0.082429 | 0.053880 | 4.53081 |
| JMh free | 0.038192 | 0.053314 | 0.052672 | 0.053956 | 4.50800 |
| JMh fixed peaks | 0.039325 | 0.049053 | 0.052878 | 0.045228 | 4.04333 |
| JMh 5, exact 18% grey | 0.038941 | 0.051184 | 0.057340 | 0.045028 | 5.00194 |
| JMh 3, nearest fine | 0.039271 | 0.049543 | 0.053845 | 0.045242 | 4.56687 |

Fixing the three peaks raised balanced holdout error by 2.97% and
lowered validation error by 7.99% relative to free JMh. Rounding then
lowered balanced holdout error by 0.98% and raised validation error by
4.34%. On the nine equally weighted per-grade changes used for selection,
layout 5 averaged −1.26%. Its worst holdout increase was 7.05% on the
−1 EV 8547 / +1 EV 2383 look. That grade rose 12.50% on validation.
Layout 3 had the lowest validation error of the rounded finalists and
only a 0.94% worst holdout increase. It had one more Output endpoint hit.
Validation did not change the choice.

Compared with shipped PG, layout 5 reduced balanced photographic error
by 11.41% on holdout and 24.90% on validation. It won eight of nine
validation grades. The exception was 2383 alone (+9.87%). Display error
rose 3.60% on holdout and fell 16.43% on validation. Uniform validation
error rose 10.40%. Signed inputs carried 5.11% of validation weight and
accounted for 84.56% of the photographic improvement.

Five active Grade sliders reached endpoints across the nine selected
fits. Exposure reached −6 EV twice and YB Balance reached ±2 three
times. Two Output controls hit limits, Density at +1 and Knee at
0.99999. No Grade edit was blocked. All placement seeds stayed clear
of search boundaries but used the full 300 iterations. Of the 36 main
starts for layout 5, 33 reached 500 iterations. Five grades needed
additional constrained Linear recovery. Treat small score differences
as provisional.

One-tick sensitivity reuses the fitted source nits. Moving Tone
Midtones from grey up to −2 EV raised balanced training error by
421.32%. The downward step to −2.5 EV is much shorter and raised it
by 1.08%. Moving the raw pivot to either 0.58 or 0.60 changed error by
less than 0.01%. These probes measure the effect on existing settings.
Refitting all controls can produce a different ranking.

All 2,949,120 stored float64 round trips passed the 2e−8 check for
layout 5. Float32 photographic p99.9 was 2.31e−5. All 39 errors above
0.01 came from signed AP1, together carrying 2.76e−10 of total
photographic weight. The worst error reached 0.467 on a zero-weight
pixel. The worst on nonnegative AP1 was 0.00562. These CPU diagnostics
leave shader precision and visual usability open.

### Replay the frozen candidate

`:pg01-jmh-rounded` exposes the checked-in JSON without running a fit
or requiring the grade returns. [The reader](src/jmh_frozen.py)
reconstructs the model and controls for use with the
[physical evaluator](src/ok_reference.py). For example, from a Buck
consumer of `:jmh_frozen` with the JSON loaded as `data` and linear AP1
triples in `pixels`, evaluate the open 5219 look as follows.

```python
from color_tools.perceptual_grade_lut_fit import jmh_frozen, ok_reference

design, looks = jmh_frozen.load(data)
rgb = ok_reference.evaluate(design, pixels, looks["ev0-rgc-5219"], space="ACEScg")
```

The replay test reads that file directly and verifies both charts for
all nine looks without a search. The export test separately compares
the checked-in bytes to the full study output.

## Do the deepest JMh landmarks earn their positions?

The [shadow study](src/jmh_shadow.py) separates the usefulness of a control
from the usefulness of its fitted position. It holds the remaining rounded
landmarks fixed and preserves the [frozen JMh model](pg01_jmh_rounded.json).

### Reproduce the shadow study

Use the [nine grade returns](#grade-a-chart-in-another-application) on
both charts. The full report additionally uses the 18 pinned B21 reserve
EXRs. None contributed to the 100-scene photographic profile.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 test --remote-only "$fit:jmh_trial_tests" "$fit:jmh_probes_tests" \
  "$fit:jmh_shadow_decision_tests" "$fit:jmh_shadow_replay_tests" \
  "$fit:jmh_shadow_report_tests" "$fit:jmh_scenes_tests"
buck2 build --remote-only "$fit:jmh-shadow-frozen" --out buck-out/pg-0.1/jmh-frozen-response
buck2 build --remote-only "$fit:pg01-jmh-shadow-study" --out buck-out/pg-0.1/jmh-shadows
buck2 test --remote-only "$fit:pg01_jmh_shadow_browser_tests"
```

The first build evaluates the original nine looks without fitting.
The second produces `report.json`, `summary.md` and an offline
`index.html`. Keep `scenes/` beside the HTML file. The viewer compares
curves, derivatives, interval weights, fitted settings, precision and
individual edits on the same frame and look. The previews contain
scene-linear averages. Only the 16,384 original samples per frame
enter the scene statistics.

### What the frozen settings tell us

**Toning.** Write S and L for the Shadows and Low Midtones positions in
absolute J immediately after Black. Let U and V be their two-component
tints. Between the positions the tint is a straight line. Moving S up
to S′ and assigning `U′ = V + (U − V) (L − S′) / (L − S)` preserves
every tint from S′ upward, on both signs of J. The new fade below S′
can still change the look. Test this by [replaying the same sliders](src/jmh_shadow_frozen.py)
with only the specified edits. Each percentage below averages the
nine per-grade changes in photographic error.

| Edit | Holdout | Validation | Worst validation increase |
|---|---:|---:|---:|
| Zero Shadows tint | +175.10% | +139.65% | +410.93% |
| Raise Shadows to −9.5 EV, same tint | +107.01% | +77.21% | +499.56% |
| Raise Shadows to −12 EV, compensated | ≈0% | +0.006% | +0.12% |
| Raise Shadows to −10 EV, compensated | ≈0% | −0.16% | +0.26% |
| Raise Shadows to −9.5 EV, compensated | ≈0% | −0.23% | +0.36% |
| Raise Shadows to −8 EV, compensated | +9.43% | +5.84% | +50.71% |

The smallest supported pre-Toning |J| across the nine training
sets was 0.8510, equivalent to −14.51 EV. The rounded anchor was
0.4406 J. Any compensated move up to the minimum therefore leaves
every weighted training pixel unchanged. Extending the move to
−9.5 EV changed training error for 2383 alone (+0.152%), with only
roundoff in the other eight looks. This is a local ambiguity in the
fitted data term. The slider travel penalty and settings in other
looks can still distinguish these parameterizations.

At −16.5 EV, the fade from black to Shadows received zero holdout
weight in all nine looks and at most 0.097% of validation weight in
any look. The falling part of the Shadows tint extends all the way
to −5 EV. In seven looks the combined interval up to that position
covered 38–61% of validation weight. In both −2 EV print looks Black
Level already exceeded the Low Midtones knot. Less than 0.0003% of
validation weight remained in that interval. This is why the tint
can be important even when its very low placement is poorly determined.

**Tone.** The fixed −13.25 EV is an output destination. The nine fitted
inputs ranged from −14.26 to −5.58 EV after Linear. The first interval
received 2.84–32.39% of validation weight. Resetting the source slider
alone raised mean validation error by 5,331%, and resetting Shadow
Contrast raised it by 93%. These are large changes to existing looks.
They cannot tell us whether a different control could fit equally well.

### Refit design

The [short screen](src/jmh_shadow_select.py) uses one neutral start and
one [transferred fit](src/jmh_trial.py), each with a 12-step pilot and up
to 60 main steps. Each of the 26 layouts is fit to all nine grades.

* Tone raises the destination to −10, −8.5, −7 or −5 EV. Other tests
  remove the independent tangent, derive the source from the input
  Midtones, or remove the knot and control the slope at black.
* Shadow Depth places the input at a fixed fraction f of the Midtones
  input in J. Test f = 1/8, 1/4, 3/8 and 1/2. A depth edit D sets the
  output fraction to `f / (f + (1 − f) 2^D)`. Shadow Contrast scales
  the derivative at that point relative to the black-to-Midtones chord.
  The positive rational quadratic segments retain a closed-form inverse.
* Toning moves Shadows and Low Midtones independently, zeros the
  Shadows pair or merges both low tints into one pair with a smooth
  fade from black. The six merged positions span −9.5 to −4.25 EV.

The next 11 trials include combinations of the strongest representatives
and the three original PG landmark EVs in JMh. Within a family, minimize
total excess over the 2% mean and 10% worst holdout limits, then mean
and worst changes, Grade limits and ID. Advance eight alternatives,
including both paired and simplified Toning combinations. The short
screen can miss a good layout, particularly when its transferred settings
need clipping. The screen records these clips.

Every finalist and the reference start fresh from the same four
initializations, each with a 12-step pilot and up to 500 main steps.
The [decision](src/jmh_shadow_decision.py) uses only the photographic
256 holdout. Allow at most +2% mean and +10% worst over nine equal
per-grade changes, with no increase in active Grade endpoints plus
blocked edits. Require at least one percentage point more uniqueness
or reach, averaged across Tone and Toning, without lowering the average
of all four measures. Within one point of the highest passing average,
prefer fewer Grade limits, fewer Output hits, fewer controls and lower
mean error, then ID. Leave the reference in place if none qualifies.

The [response probes](src/jmh_probes.py) take up to 1,024 colors per
look by photographic mass. Uniqueness is the fraction of a local edit’s
squared open AP1 response left after projecting out its measured
neighbors in the same family. The lightness family includes Black Level.
Reach counts the share of nonnegative AP1 shadows (−10 to −3 EV in
source Y) exceeding 10% of that edit’s photographic 99th percentile
response. Each measure uses the weakest active lower control in its
family and then the median across grades. These proxies cannot establish
visual preference or rule out compensation by other stages. Coverage
and fixed-tint compensation use all supported colors. Independent
512 scores, signed tails, materialized float32 and float64 round trips
and the [reserve images](src/jmh_scenes.py) do not select the winner.

### Shadow study results

**No alternative passed all criteria.** The reference reproduced its
original scores. The holdout columns are the mean and maximum of the
nine percentage changes. Validation is the absolute balanced error
(half Open XYZ, half Display). The response column averages the four
control measures above. Lower error and higher response are preferable.

| Full fit | Mean Δ | Worst Δ | Validation | Response | Grade hits |
|---|---:|---:|---:|---:|---:|
| Rounded JMh | — | — | 0.051184 | 44.31% | 5 |
| Tone −10 EV | +2.12% | +10.41% | 0.064719 | 39.62% | 4 |
| Automatic tangent | +4.89% | +13.42% | 0.066882 | 54.74% | 5 |
| Shadow Depth at 12.5% | +6.96% | +26.75% | 0.050664 | 49.09% | 6 |
| Toning Shadows −12 EV | +2.75% | +17.48% | 0.050903 | 45.38% | 5 |
| Toning Low Midtones −4.25 EV | −0.32% | +11.67% | 0.053521 | 42.37% | 6 |
| One tint at −9.5 EV | +2.27% | +12.83% | 0.054447 | 58.49% | 3 |
| Tone −10 EV and Shadows −12 EV | +0.87% | +6.42% | 0.064902 | 43.13% | 4 |
| Tone −10 EV and one tint at −9.5 EV | +8.52% | +22.40% | 0.060697 | 56.56% | 4 |

**Toning Shadows has a useful falling segment and a poorly determined
peak.** The −12 EV refit’s worst regression came from the −2 EV 8547
print look. Its original settings already reproduce the entire weighted
training and holdout result at −12 EV. Training error there was
0.001929 with the original settings and 0.002217 after the fresh search.
This is evidence of optimizer sensitivity. A matched transfer and a
fresh start answer different questions. Keep both tint pairs. For the
next study, −9.5 EV is a useful raised reference to test with both
initializations. It passed the compensation test and short screen but
did not receive a separate four-start fit.

**The low Tone interval matters, but the two controls overlap.** The
Low Midtones input and Shadow Contrast had a response cosine of −0.998
at reset and −0.987 to −0.924 across fits. Only 1.70% of the weaker
control’s response energy survived projection in the median fit.
Removing the editable tangent increased this measure to 34.45% at a
substantial validation cost. Removing the knot entirely and editing a
single slope at black raised mean error 28.97% in the short screen.
Shadow Depth reached 11.95% uniqueness. Six transferred settings had to
be clipped, but the fresh fits stayed between +1.79 and +2.63 stops.
Despite the lowest balanced validation error, this design had the
largest worst holdout regression. Retain the existing curve for now.
An alternative control mapping that separates darkening from a change
in curvature while preserving the reachable curves merits investigation.

The only alternative within both holdout error limits raised Tone and
Shadows together. Its validation contribution from nonnegative AP1
fell from 0.031422 to 0.030919. The signed contribution rose from
0.019761 to 0.033983 on 5.11% of photographic weight, accounting for
the entire net regression. These two contributions preserve the
original weights. They are not per-subset conditional errors.

On 18 reserve frames and five looks, a +0.5 EV Low Midtones input
edit changed a median 13.25% of samples by at least 0.01 Oklab distance
after OpenDRT. A +0.5 Shadow Contrast edit changed 37.22%. A +2
Shadows a edit changed a median 0% at that threshold despite a nonzero
RMS response. These are different physical units and the threshold is
descriptive. The scene checks cannot establish subjective preference.

At least 32 of 36 main starts per model reached the iteration limit.
In stored float64 AP1 round trips, Shadows −12 EV, the two raised
anchors together and Tone −10 EV with one tint exceeded 2e−8 on two,
one and one samples respectively. Only the last had a nonnegative
miss. The reference had no float64 misses. Float32 photographic p99.9
was 2.03e−5 to 2.31e−5 across the nine designs, with much larger
outliers. The report includes both precision tails.

## PG 0.1 JMh shadow controls

The [control study](src/jmh_control_study.py) replays the same nine
rounded JMh grades with 35 ways of specifying two Tone controls. The
frozen file, spline, analytical inverse, Toning and the remaining grade
settings are unchanged. This experiment runs without any fits.

### Control meanings

Shadow Brightness aims to lift or lower the broad shadows. Positive Toe
deepens the darkest tones by reducing the initial slope, leaving Black
Level untouched. Zeroing both controls restores the original response
for the current Midtones and Midtone Contrast.

Write E for the original Low Midtones input EV, c for Shadow Contrast,
x and y for the low input and output in J, and h for the harmonic
tangent at x. The initial slope is y/x and the tangent at x is h·2ᶜ.
The [two-way mappings](src/jmh_controls.py) span the same legal settings.
They recalculate the low and mid tangents whenever x moves.

- **Reference** uses c and E directly.
- **Physical slopes** uses the log ratio of the actual low tangent to
  the neutral low tangent, plus Toe = log₂(x/y).
- **Crossing** also uses Toe = log₂(x/y). Brightness is the number of
  input stops saved in reaching a fixed output of −8, −6 or −4 EV
  relative to 203 nits. The reference crossing uses E = c = 0.
  Holding this crossing fixes one point on the spline. Solving for the
  required tangent is linear once the input crossing is known.
- **Linear compensation** uses Brightness = c − kE. With Toe = E,
  Brightness moves the tangent. With Toe = c, it moves the input.
  Compare k in {0.25, 0.375, 0.5, 0.75, 1, 1.5, 2, 2.5}.
- **Fixed ranges** map E in [−L,H] to u = (L+H)E / (2LH+(H−L)E)
  and c to v = c/3. The legal H includes the 0.1 J gap to Midtones.
  Set s = tanh(λ·Toe), testing λ in {0.25, 0.5, 0.75, 1, 1.5, 2, 3}.
  The tangent path uses Toe = u and Brightness = (v−s)/(1−sv).
  The input path uses Toe = v and Brightness = (s−u)/(1−su).
  Both controls span [−1,1]. A fixed UI range can still have uneven
  sensitivity. For example the input path pins x at |Brightness| = 1.

No slider mapping requires iterative inversion. A coupled edit can
require a tangent outside [−3,+3] stops. The explorer marks such
edits unavailable. When the input knots approach the minimum gap, the
crossing can become insensitive to the tangent. The 98,280-point test
allows 2e−6 stops of tangent error there for the crossing family and
1e−10 for the other designs. Frozen controls must replay within 1e−9.

### How the finalists are chosen

Start every edit from the frozen settings. Move Brightness by ±5% and
±10% of its current full range. For Toe, hold Brightness constant and
multiply the initial slope by 2⁻ᵈ for d in {−0.5, −0.25, 0.25, 0.5}.
Each grade contributes equally. Rank the fixed and coupled families
separately by the mean of four percentile ranks, using midranks for
ties. Break ties by usable travel, then isolation, then ID.

1. **Direction** samples a neutral ramp at 1/16-stop intervals in
   unedited output EV. Average the share moving correctly and the
   fraction of total absolute motion in the right direction. Give
   Brightness over [−16,−3) and Toe over [−16,−9) equal weight.
2. **Isolation** divides the RMS of correct Toe movement in [−16,−9)
   by its sum with RMS spill in [−9,0), flooring the denominator at
   0.025 EV. Also report both bands shifted one stop at the lower
   edges, retaining the upper limit at white.
3. **Uniqueness** projects each local open AP1 response away from its
   four neighbors, including Midtones, Midtone Contrast and Black Level.
   Use the weaker of the two remaining energy fractions. The derivatives
   follow the chosen coordinates when Midtones changes. Sample up to
   1,024 colors by training photographic mass per look.
4. **Travel** counts the fraction of eight edits that are available
   and deliver at least 0.01 EV mean movement in the intended direction
   in the target band. Blocked steps take no part in the ramp averages.

The holdout, 512 validation chart, reset, mixed look and reserve frames
play no role in selecting the two finalists. The independent replay
measures the same feasible edits across designs on a second, input-based
ramp from −16 to −3 EV. This includes material mapped below −16 EV.

| Design | Isolation | Matched spill | Input reversing under Brightness | Validation uniqueness | Blocked edits |
|---|---:|---:|---:|---:|---:|
| Current | 73.42% | 0.6204 EV | 56.25% | 2.45% | 0/72 |
| Fixed input, λ = 0.75 | 83.17% | 0.3343 EV | 7.85% | 4.50% | 0/72 |
| Crossing at −6 EV | 95.07% | 0.0833 EV | 56.25% | 34.08% | 4/72 |

Matched spill averages 32 common Toe steps, using RMS output movement
where the initial output reached at least −9 EV. Input reversal is the
fraction of the input ramp moving against the Brightness adjustment.
These percentages describe the ramp. Actual scenes give each lightness
a different weight. Limiting the direction check to broad shadows alone
would select the fixed tangent path with λ = 1.5 and miss the reversal
below the −13.25 EV destination.

All three replay balanced holdout 0.038941382 and validation 0.051183608.
Worst materialized float64 inverse error was 2.78e−9 and photographic
float32 p99.9 was 2.31e−5. The fixed input design allows all tested
steps but its two controls still have strongly overlapping responses.
The crossing design has much better Toe isolation, with four blocked
deepening edits in three looks. Across 324 matched photograph edits
the median share of pixels changing by 0.01 Oklab or more after OpenDRT
was 29.61% for the reference, 3.33% for fixed input and under 0.005%
for the crossing. A well-isolated control may be too subtle to use.
The blind study tests this tradeoff.

### Reproduction and blind review

From the repository root, use a fresh output directory for the public
site and keep the report and answer key separate.

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1/jmh-shadow-controls
buck2 test --remote-only "$fit:jmh-controls-tests"
buck2 build --remote-only "$fit:pg01-jmh-shadow-controls" --out "$dest"
buck2 build --remote-only "$fit:jmh-toe-inventory[summary]" --out "$dest-inventory.json"
buck2 build --remote-only "$fit:jmh-toe-review" --out "$dest-review"
```

The labeled report has a live [Tone explorer](src/jmh_control_report.html),
separate pre-rendered photographs, a Markdown summary and full JSON.
Finish the anonymous study before opening the labeled report.
The [renderer](src/jmh_control_scenes.py) uses the 18 B21 reserve
photographs, five starting looks and OpenDRT v1.1.0 Standard. The
[selection](src/jmh_blind.py) screens previews, then checks up to
96 full-size, ICC-tagged sRGB JPEG brackets. Alternate between strong
preview differences and diverse scenes when choosing what to render.
A pair qualifies if the
large edits differ by 0.025 Oklab or more in at least 0.5% of 4×4 blocks
or in half of a 64×64 window. Balance comparison and direction, favor
distinct scenes and exclude duplicate large-edit pairs.

Of 504 feasible comparisons, 443 passed the preview threshold.
Of the 96 brackets rendered at full resolution, 71 passed the JPEG
screen. Round 001 takes six pairs for each matchup in each direction,
36 in total, covering all 18 reserve photographs.

Only the anonymous site is mounted in Docker. Plain HTTP shares its photographs
with anyone able to reach port 30080.

```sh
image=$(docker inspect --format '{{.Image}}' rei-workspace)
docker run --detach --name perceptual-grade-jmh-shadow-review --pull=never \
  --restart unless-stopped --read-only --cap-drop=ALL --security-opt=no-new-privileges \
  --user 65534:65534 --workdir /site --publish 0.0.0.0:30080:8080 \
  --mount "type=bind,src=$PWD/$dest-review,dst=/site,readonly" \
  --entrypoint /usr/bin/python3 "$image" -I -B -u -m http.server 8080 --bind 0.0.0.0 --directory /site
```

Open `http://epyc:30080/`. Use 0 for Original, 1/2/3 for A/B/Both,
4/5 for Small/Large and the arrows to navigate. Prefer the edit that
achieves the requested change while preserving detail and the rest
of the image. Give one choice for both strengths with A/B, S for
identical, T for a tie or N for neither. Progress stays in the browser.
CSV supports backup and resume. Place the completed JSON export under
`scores/JMh-Toe-001-scores.json` to enable `:jmh-toe-report[analysis]`
and `:jmh-toe-report[judgments]`. The analysis counts raw votes and
gives each scene equal total weight within each comparison.

### JMh Toe 001 results

The [completed review](scores/JMh-Toe-001-scores.json) has 36 votes
and seven comments. Each pair received one vote covering both strengths.
The columns count wins for the two designs in the order shown.

| Comparison | Deepen | Lift | Total | Neither |
|---|---:|---:|---:|---:|
| −6 EV crossing vs current | 5–1 | 3–2 | 8–3 | 1 |
| −6 EV crossing vs fixed input | 5–0 | 3–2 | 8–2 | 2 |
| Current vs fixed input | 2–4 | 6–0 | 8–4 | 0 |

Each matchup covered eight distinct scenes. Giving each scene equal
weight keeps the same ordering. The crossing won all seven Open 5219
appearances and lost all three print appearances. All three print
cases were lifts because the crossing could not reach the requested
deepening steps there. The looks differ between matchups, so the
apparent advantage for deepening may depend on look selection.

The [direction analysis](src/jmh_toe_response.py) compares each side
with its own Original. Reproduce it and the raw counts from the root.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 build --remote-only "$fit:jmh-toe-report" --out buck-out/pg-0.1/jmh-toe-report
buck2 build --remote-only "$fit:jmh-toe-response" --out buck-out/pg-0.1/jmh-toe-response
```

Average the delivered sRGB JPEGs in 4×4 blocks and count Oklab lightness
changes of at least 0.01 in each direction. This is a descriptive
threshold. The original screening used distance between A and B,
which allows a pair to qualify even if one side barely changes.

- **Fixed input** moved more blocks against the instruction than with
  it in 18 of 24 Large edits, including all five wrong-direction notes
  in 002–006 at both strengths. The reversal starts in Tone. On the
  reset neutral ramp, Large Lift raises −14 EV by 0.905 EV but lowers
  −6 EV by 0.371 EV. Matching the slope at black leaves the direction
  of visible shadows unconstrained. The original ranking checked Toe
  direction only in the deepest band and omitted reset and mixed looks.
- **The crossing** won 16 times, lost five and received three Neither
  votes. In seven Large edits less than 1% of blocks changed by the
  threshold in either direction combined. It won one of those seven
  and 15 of the remaining 17. This exploratory split helps explain
  why the crossing sometimes felt ineffective.
- **Current controls** moved a median 66.9% of blocks in the intended
  direction on Large edits. In 009 and 015 the reviewer noted that
  lifting reached too high while the crossing was hard to see.

Keep the −6 EV crossing as the leading Toe candidate. Before adoption,
test whether a gentler compensation can preserve its selectivity while
making lifts visible across starting looks. Check direction against
Original across the visible shadows at both strengths. This review
did not test Shadow Brightness or the experience of dragging a slider.

## PG 0.1 JMh joint shadow controls · Round 002

Fixed input is retired. Round 001 remains available for replay with its
original candidates, assignments and votes. No votes enter the new
[elimination study](src/jmh_joint_study.py). The nine fitted looks,
14 landmarks, Tone spline, Black Level, signed pixel evaluator and
inverse are unchanged. No fit runs. Current and the −6 EV crossing are
measured references only.

### Two sliders on the same family of splines

Let (x,y) and (m,Y) be the low and Midtones knots in native J. Define
Δ = Y−y, u = x/m, v = Δ/y and p(u) = 1 + 2vu − (v+1)u². Write D for the
physical tangent at x, e for the tangent at m, and c for physical Shadow
Contrast. In units of Δ/m, the low tangent is d = mD/Δ = 3·2ᶜ/p(u).
The [coordinate maps](src/jmh_joint.py) use

- F = d − q g(u), with g(u) = u (bounded) or u/(1−u) (secant).
- Z = (u+a)d, with a ∈ {0, 1/16, 1/4}.
- Shadow Brightness = (asinh F − asinh F₀)/ln 2 and Toe = log₂(Z/Z₀).
  The subscript zero evaluates the same expressions at x = y and c = 0
  for the current Midtones setting.

The map from any legal (x,c) is unique. At fixed F, Z increases strictly
with u wherever d is positive. Recover u by solving
(u+a)(F+q g(u)) = Z analytically, using the positive-derivative quadratic
root or the linear limit. Reject illegal knots or tangents, including
a drag across a forbidden interval with legal endpoints. No numerical
search is needed. Resetting both shadow controls restores x = y and
c = 0. The physical range still has edges where travel in one direction
is impossible.

A positive Brightness step decreases x at constant Z. A positive Toe
step increases x at constant F and reduces the initial slope y/x.
The four matched steps use ±0.25 and ±0.5 stops of x in J. These are
physical displacements. The two displayed control values move by different
amounts, recorded separately. For a given treatment of Midtones, Toe
motion is independent of a and Brightness motion is independent of q
and g. Identical physical adjustments count once in each comparison.

### Preserving Midtones

The free variants leave physical Midtone Contrast unchanged. Moving x
changes the harmonic Midtones tangent H(x), so the interval above m can
move in the opposite direction. The pinned variants display a coordinate
M that compensates this effect. Let κ = log₂(H(x)/H(y)). Use physical
Midtone Contrast M−κ for −1 ≤ M ≤ 2. This holds the **entire curve from
Midtones upward** constant for all 11 starting looks. Outside the central
range, continue from the nearest join b to the outer limit L = ±3 with

```text
b′ = b − κ
physical = b′ + (M−b) / (1 + (M−b)·(1/(L−b′) − 1/(L−b)))
```

Swapping b and b′ gives the inverse. The derivative is one at the join
and both outer limits stay reachable. To see why the joins stay ordered,
put t = (100−m)/(100−x), Γ = 100−Y. Then H(x) = 3/((100−x)P(t)) with
P(t) = (1−t²)/Δ + (2t−t²)/Γ. On [0,1], P lies between 1/Γ and
1/Δ + Δ/(Γ(Δ+Γ)). The legal x ≤ J(50 nits) < 53 and these bounds give
−1 < κ < 2. The taper can leave some spill near the physical limits.

### Why both adjustments move in one direction below Midtones

Orient each path toward increasing x. Let r = Δ/(m−x), Q = dD/dr and
S = xD/y. Holding F gives Q = q(1−u)² or q, and holding Z gives
Q = −d(1−u)²/(u+a). Hence Q ≤ 1 for this grid and S never decreases.
At input j ≤ x the normalized output is t/(1+(S−1)t(1−t)), t = j/x.
It increases with t and decreases with S, so it cannot rise with x.

For x < j < m let w = (j−x)/(m−j), ρ = D/r, σ = e/r and
f = (m−x)e′/e. The harmonic H increases with x, as seen by differentiating
its expression above. The taper leaves a fraction between zero and one
of that change in log e, so f ≥ 0. The odds of the normalized segment
output are (w²+ρw)/(1+σw). Differentiating at fixed j gives the sign of

```text
−ρ + (Q−2−2ρ)w + [σ(Q−1−ρf)−2]w² − σ f w³.
```

Every coefficient is nonpositive. The segments agree at their moving
join, so finite edits retain the same direction. This argument applies
to the magnitude of signed J before Black Level. It does not guarantee
that every scene pixel moves in that direction after the rest of the
Grade and OpenDRT.

### Elimination and blind screening

Use q = 0 to 1 in eighths, omitting the duplicate zero case. Combine
the 17 Toe paths, three Brightness paths and two Midtones treatments.
Each of the 102 designs attempts 88 adjustments over the nine fitted
looks, reset and mixed. Disqualify a blocked step, a reversal larger
than 10⁻⁶ EV below Midtones, mean intended movement under 0.01 EV in the
target band, failure to progress from Small to Large, or more than
0.025 EV RMS spill from Midtones to white in any step. The latter two
numerical thresholds are study choices. The target bands are [−16,−9)
for Toe and [−9,−3) for Brightness in original output EV. Historical
Brightness controls hold x fixed and use their original 5% and 10%
slider steps. The broader direction check now includes all shadows
for both controls, including the shallow opposite motion above the old
crossing.

Compare passing designs on training uniqueness, Toe isolation,
Brightness and Toe response, upper spill and absolute overlap. Choose
the nondominated design with highest uniqueness, breaking ties in that
metric order and then by ID. For each control take the most distinct
passing adjustment as the challenger, measured by Euclidean distance
between the vectors of physical low input EV and both contrast changes
over the same steps and starts. Freeze these comparisons before replay
on the holdout and 512 chart and rendering the reserve frames.

Of 102 designs, 48 passed. All 51 free variants narrowly exceeded the
0.025 EV spill threshold, reaching 0.02534 EV on the hardest print look.
This study cutoff is not a perceptual limit. At 0.026 EV the free variants
with full travel would pass as well. Their best training uniqueness of
0.98% still trails the best pinned result of 1.23%.
Six variants with secant q = 1 blocked a half-stop deepening
on the −2 EV 5219 / +2 EV 2383 look, three of which also failed spill.
No new design reversed on the neutral shadow ramp. The leading design
uses pinned Midtones, secant q = 7/8 and a = 0. Compare a = 1/4 for
Brightness and q = 0 for Toe. The reference and all three finalists
replay balanced errors of 0.038941382 on holdout and 0.051183608 on
validation with no additional inverse misses.

The leading design has **99.15% mean absolute overlap** between its
two local training responses. Their signs are opposite. The weaker
response retains only 2.36% independent energy on validation after
accounting for the other sliders, compared with 34.08% for the crossing.
The two controls are algebraically independent but can feel redundant.
A photograph vote only tests the particular changes shown.

The [diagnostic](src/jmh_joint_diagnostics.py) estimates how much local
separation is even possible for the same two physical degrees of freedom
with e held fixed. For monotone darkening, differentiating the low
interval requires 1 + (S−1)t² + t(1−t) dS/dln x ≥ 0 at every t. Thus
dS/dln x ≥ −2(1+√S). Near m, the quadratic coefficient in the odds
derivative requires Q ≤ 1+2/σ. Using just these necessary conditions gives
an optimistic interval for Q. Apply the two extreme directions to the
photographically weighted validation Jacobian. If the angle between the
responses is θ < 90°, at most sin² θ of either response's energy can
remain after projecting out the other. Wider sectors give the trivial
bound of one. The upper bound averages **65.14%** over the nine grades.
This loose bound ignores the other sliders, physical limits and
feasibility of finite moves. It leaves open how much of the overlap
could be avoided. It applies only to monotone paths that preserve the
Midtones tangent.

Render every comparison at full resolution from the 18 B21 reserve
frames and 11 starts. Use the fitted AP1 Output for print and mixed
looks and OpenDRT v1.1.0 Standard for all views. Average the delivered
ICC-tagged sRGB JPEGs in 4×4 blocks. Require signed Oklab lightness
movement of at least 0.01 against Original over 0.5% of the frame for
Small and 1% for Large, or 25% and 50% of a 64×64 window respectively.
Each side must have more intended than opposite blocks, positive signed
mean movement and a stronger mean at Large. At Large require an A/B
Oklab distance of at least 0.025 over 0.5% of the frame or half of one
64×64 window.

One Large Toe deepening on `ACES_OT_VWG_SampleFrames.0017.exr` with
`ev0-2383fix` appeared to reverse. The share of blocks moving in the
opposite direction by at least 0.01 in Oklab lightness was 0% before
rounding, 22.25% after rounding the sRGB channels to 8 bits and 22.29%
in the delivered JPEG. The apparent reversal began at quantization.

Of 792 full-frame comparisons, 62 passed the JPEG distance test and 39
also passed the effectiveness and progression checks. [Replay](src/jmh_joint_float.py)
all 39 from their source EXRs and repeat the same tests using floating-point
4×4 sRGB averages before rounding. Require both passes so rounding alone
cannot qualify a pair. The review still serves the screened sRGB JPEGs.

| Adjustment | Rendered | Passed JPEG | Passed both | Selected |
|---|---:|---:|---:|---:|
| Shadow Brightness lift | 198 | 27 | 14 | 9 |
| Shadow Brightness deepening | 198 | 10 | 0 | 0 |
| Toe lift | 198 | 0 | 0 | 0 |
| Toe deepening | 198 | 2 | 0 | 0 |
| Total | 792 | 39 | 14 | 9 |

Selection allows nine pairs per control and direction, favoring distinct
scenes and starting looks. The nine selected photographs are all different
and all use Open 5219. The 27 unfilled places stay empty. These votes can
compare Shadow Brightness lifts on that look only. Toe, darkening and
transfer to print looks remain unresolved. Given the high overlap between
the two sliders, the study does not support adopting the joint design.

### Reproducing Round 002

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1/jmh-joint
buck2 test --remote-only "$fit:jmh-joint-tests" "$fit:jmh-controls-tests"
buck2 build --remote-only "$fit:pg01-jmh-joint-controls" --out "$dest"
buck2 build --remote-only "$fit:jmh-joint-scenes" --out "$dest-scenes"
buck2 build --remote-only "$fit:jmh-joint-diagnostics" --out "$dest-diagnostics"
buck2 build --remote-only "$fit:jmh-joint-inventory[summary]" --out "$dest-inventory.json"
buck2 build --remote-only "$fit:jmh-joint-inventory[floating]" --out "$dest-floating.json"
buck2 build --remote-only "$fit:jmh-joint-review" --out "$dest-review"
buck2 build --remote-only "$fit:jmh-joint-report" --out "$dest-report"
```

Build into a fresh review directory so files from an earlier selection
cannot remain accessible. Mount only `$dest-review` using the Docker
command above with container name `perceptual-grade-jmh-shadow-review-002`.
Stop the previous server on port 30080 before starting this one. Keep
the labeled report and private key outside the served directory. The
original review has a separate study ID, score file and browser storage.

Compare each side against Original (0), checking Small (4) and Large (5).
For each strength mark A, B, Both or Neither according to which sides
achieve the request. Use Q/W/E/R for Small and U/I/O/P for Large.
Then give one overall preference with A/B/S/T/N. Consider detail
and unwanted movement elsewhere as well as visibility. Save notes
before giving the preference. CSV supports backup and resume.
The report decodes the [completed review](scores/JMh-Toe-002-scores.json)
against the study key. See `$dest-report/analysis.json` for the totals
and `$dest-report/judgments.json` for individual decisions.

### JMh Toe 002 results

The two designs preserve the Midtones tangent and use the same secant
Toe path with q = 7/8. Each photograph appears once, so weighting by
scene gives the same counts. All nine pairs lift shadows on Open 5219.

| Shadow Brightness | Effective at Small | Effective at Large | Overall preference |
|---|---:|---:|---:|
| a = 1/4 | 5 | 5 | 6 |
| a = 0 | 3 | 3 | 3 |
| Neither | 1 | 1 | 0 |

The same design was effective at both strengths in six pairs. In 004,
a = 0 was effective at Small and a = 1/4 at Large. The overall vote
favored a = 1/4. Neither edit was effective at Large in 006 or at Small
in 008. In all eight pairs with a single effective Large edit, that edit
won overall. Both sides passed the numerical visibility tests, yet the
reviewer never chose Both in 18 effectiveness judgments.

For the same low knot movement, a = 1/4 raises the tangent at that knot
less. On the Open 5219 neutral ramp, the mean lift over [−9,−3) EV
was 0.212 and 0.380 EV at Small and Large, compared with 0.338 and
0.638 EV for a = 0. This comparison leaves curve shape and lift strength
partly confounded. The milder broad lift won all five SRIC photographs
and one of four ACES sample frames. This exploratory split is too small
to attribute the difference to the source collection.

**Decision.** Keep a = 1/4 for Shadow Brightness in the JMh study.
The tested combination uses pinned Midtones and secant q = 7/8.
Round 002 gives no preference evidence for q or for darkening. With
this combination the weaker slider retains 1.20% independent response
energy on validation. The frozen spline and all 14 landmarks can stay
fixed while evaluating how the two controls feel together.

## PG 0.1 JMh · Unified shadow controls (003)

This LUT-fit experiment treats Black Level, Shadow Brightness and Shadow
Contrast as one three-dimensional control. Black Level specifies the
actual output J at zero and should minimize movement in broader shadows.
Brightness should lift or lower those shadows with the floor fixed.
Increasing Contrast should darken below one pivot and lighten above it
without moving the floor or Midtones.

### Keeping the original spline

The [exact maps](src/jmh_trio.py) start from Round 002, with a = 1/4,
q = 7/8 and the Midtones pin. The physical Midtones tangent stays fixed
between −1 and +2 displayed stops. A smooth continuation toward ±3
preserves the original slider endpoints. Let L be the floor, b the
Brightness coordinate and t the original Toe coordinate. Display

    Black Level       = L
    Shadow Brightness = b + s(t) + g(L / 45)
    Shadow Contrast   = t + h(L / 45)

Changing Brightness alone follows the accepted path. Changing Contrast
can also move the physical low input. Changing Black can move both low
settings while the displayed Brightness and Contrast stay fixed.
Recover the physical settings by subtracting the offsets in reverse
order. Reject drags across illegal intermediate settings. The explorer
uses conservative samples of the reachable interval. No per-pixel search
or iterative inversion is required.

Ten variants use the original b and learn s. Nine replace b with
log₂(p₀/p), with p the input at halfway output from the low knot to
Midtones and p₀ the corresponding neutral input. This holds a crossing
fixed when the Midtones tangent is pinned. In the taper the crossing is
a proxy, so the finite checks measure its actual position. Both families
fit linear and quadratic compensation from the nine training looks.
The [study](src/jmh_trio_study.py) also computes an optimistic diagnostic
by removing overlap independently for each starting look. Such a local
change of basis need not yield one usable set of sliders.

### Testing the controls together

Measure signed open AP1 changes on the nine grades, reset and a mixed
grade. Reset and mixed reuse the Open 5219 chart mask. Use 1,024 samples
per split, selected by photographic mass. Report each pair's absolute
cosine and each slider's remaining energy after projecting out the other
two sliders, input Midtones and Midtone Contrast. Apply the following
limits separately on training, holdout and independent validation.

| Requirement | Mean over 11 looks | Every look |
|---|---:|---:|
| Overlap of each pair | ≤80% | ≤90% |
| Independent energy of each control | ≥15% | ≥5% |

Test Small and Large changes in both directions. Move the floor by
1 and 2 J, reducing these to half and all the available room near an
endpoint. Skip the outward direction at an exact floor limit. Target
0.1 and 0.2 stops of J above the floor for Brightness, averaged in
log space over the starting [−9,−3) EV pre-Black output band. Target
0.2 and 0.4 stops of slope at the pivot for Contrast. The reference
Toe uses the slope at zero with the opposite sign. Match using an
offline calibration table and remeasure within 2%. For an adaptive
pivot the knot tangent gives the exact slope ratio.

Require zero unmatched, reversed, weak or nonprogressing edits. An
unmatched request includes missing pivots and failed calibration as well
as travel limits. A finite grid can miss an attainable step close to
the end of travel. Require 0.01 J movement, including both lobes for
Contrast, with one crossing within 1% of the input Midtones coordinate
of its predicted location. Limit RMS movement from Midtones to white
to 0.025 EV. Require less broad shadow movement per unit floor change
than the ordinary uncompensated Black adjustment on the same Tone curve.

### Conditional low-curve search

If all exact maps fail, [replace the lower spline](src/jmh_trio_model.py)
while retaining the upper knots, Toning and the other Grade settings.
For input and output Midtones m and Y, place the pivot at f m and set
its height to Y f / (f + (1 − f) 2^depth). Increasing Brightness
decreases depth. Multiply the pivot slope by 2^Contrast. The 32 curves
cross four fractions (1/8, 1/4, 3/8, 1/2), two slopes (Y/m or the
weighted harmonic mean of adjacent secants), an optional automatic
knot at f m / 4 and two Black falloffs. The ordinary endpoint is 45 J.
The compact endpoint grows linearly from 12 to 45 J as the floor rises
to its maximum, preserving the minimum derivative. Screen nine Black
compensations per curve, including zero.

Run the same nine grades for each curve and the reference. The short
fit uses two starts, 12 pilot steps and 60 main steps. Rank proximity
to the training checks and holdout limits. Confirm up to two candidates
and the reference from four fresh starts with 500 main steps. Keep the
short-fit compensation fixed. Compare each grade's holdout loss with
the corresponding reference at that budget. Allow at most +5% mean
and +15% worst, with no increase in total Grade endpoints plus blocked
controls. Report Output endpoints separately. Replay the frozen fits
on the 512 chart, including sign, uniform weights, storage precision
and spline geometry. Recount independence on all positive-weight chart
colors and replay finite edits on validation samples for diagnosis.

### Study 003 results

**No three-control design qualified.** The 19 exact maps reproduced
every starting look within 3.57 × 10⁻¹⁵ relative pixel error on the
signed ramps. Even the lowest peak overlap on sampled validation
colors was 95.33%. The halfway-output pivot could not deliver any of
the 44 requested Contrast changes within the calibration rules.

Of the 32 short refits, only the two 1/8 pivots with harmonic slope and
ordinary Black passed the holdout and endpoint limits. Both reached
99.97% peak overlap on training samples. The 1/2 pivots with chord
slope and compact Black passed the training control checks, but mean
holdout error rose by 52.32% and 54.51%. The explorer includes the
first of these as a short-fit example.

Both closest compromises used f = 1/4, chord slope and ordinary Black.
They selected zero Black compensation. Neither reduced broad shadow
spill from a floor adjustment. Each missed 11 Brightness requests.
The table gives the fresh confirmation fits and local response on
**all** validation colors with positive photographic weight. The
mean overlap column takes the highest pair mean. The minimum energy
column takes the lowest value across all three controls and 11 looks.

| Design | Mean holdout Δ | Worst Δ | Grade hits + blocked | Balanced validation | Mean overlap | Peak overlap | Min energy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round 002 | — | — | 5 | 0.051184 | 98.39% | 99.95% | 0.08% |
| 1/4 pivot | +6.36% | +24.33% | 4 | 0.070068 | 74.83% | 98.35% | 1.40% |
| 1/4 pivot with extra knot | +4.88% | +12.85% | 5 | 0.063931 | 77.72% | 97.43% | 1.71% |

The extra knot passed the fit limits. Its balanced validation error
still rose 24.9%. Signed AP1 inputs had 5.11% of the weight and
contributed 0.012068 of the 0.012748 increase. Peak curvature below
Midtones fell from 143.90 to 38.50. The maximum stored float64 inverse
error stayed below 8 × 10⁻⁹. Float32 photographic p99.9 was about
2.3 × 10⁻⁵, with a much larger worst case of 0.0733.

The original Brightness and Toe remained nearly redundant even for
finite edits. Their 40 matched changes on validation samples averaged
96.66% absolute overlap with a 99.80% peak. The extra-knot design
improved that to 64.43% and 87.38% across 33 matched edits, but omitted
11 unmatched steps. A single chart color contributed up to 95% of a
slider’s local response energy for that design. The census includes
diagnostics with the most influential colors removed. All reported
decisions retain their original weights. There are no blind pairs.

### What happens if we remove a slider?

The **Locking one slider** table uses the same weighted AP1 responses
to freeze each of the three edits in turn. Delete the corresponding
row and column from each look’s five-control Gram matrix. Measure
the remaining pair’s overlap and each slider’s energy after projecting
out the other slider and both Midtones controls. A pair's cosine stays
unchanged when a third axis disappears. Its independent energy can grow
because there is one fewer direction to project out.

| Round 002 slider held fixed | Remaining controls | Validation mean overlap | Peak | Minimum independent energy |
|---|---|---:|---:|---:|
| Toe | Black Level and Shadow Brightness | 48.94% | 72.65% | 24.89% |
| Shadow Brightness | Black Level and Toe | 46.37% | 75.32% | 25.86% |
| Black Level | Shadow Brightness and Toe | 98.39% | 99.95% | 0.08% |

Prefer removing Toe first. The earlier review supports the broad
Brightness lift. Black Level controls the actual floor. With Toe fixed,
Black and Brightness still overlapped by 91.93% on training and 93.51%
on holdout in the mixed look. The holdout overlap remained 94.35% on
nonnegative source colors alone. A follow-up should check that look
when choosing how quickly Black Level falls off.

This tests the two remaining edit directions at each fitted look.
The locked value can still differ by look. A genuine two-control model
must generate that value from the other settings, then fit all nine
grades again. The earlier **Automatic tangent** fit was one such rule.
It raised balanced validation error from 0.051184 to 0.066882. It used
the ordinary harmonic tangent, which follows a different path from the
Round 002 Brightness adjustment.

### Reproducing the study

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1/jmh-trio
buck2 build --remote-only "$fit:pg01-jmh-trio" --out "$dest"
buck2 build --remote-only "$fit:jmh-trio-inventory[summary]" --out "$dest-inventory.json"
buck2 build --remote-only "$fit:jmh-trio-review" --out "$dest-review"
buck2 test --remote-only "$fit:jmh-trio-tests"
```

Open `index.html` beside its `examples/` directory. Choose two curves
and a starting look. The measured edit buttons always start from that
look. Use **Load example** and **Show originals** for photographs. The
sliders combine sampled settings and draw the exact neutral curves at
those settings. The labeled page, `summary.md` and `report.json` stay
outside the blind review directory.

Only the top two qualifying designs can enter a blind review. Match
actual edit amounts on 18 reserve frames. Screen changes relative to
each side's own original in floating point and in delivered JPEGs,
including both lobes for Contrast. Keep up to six pairs per control
and direction. Without enough designs or visible pairs, the review
directory contains only `unavailable.txt`. Leave the previous site up.
Otherwise serve just the new review directory on port 30080. Judge
each side's Small and Large edits separately before comparing them.
Save results in `scores/JMh-Shadows-003-scores.json` to enable
`:jmh-trio-report`.

## PG 0.1 JMh · Two shadow controls (004)

Keep Black Level and Shadow Brightness. Remove the Toe slider and
compute its tangent from the other settings. Retain the Round 002
knots, upper Tone controls, Toning and the rest of the Grade. Black
Level is the output J at zero. Increasing Brightness moves the low
input knot left while keeping the floor and Midtones fixed.

The [automatic tangent study](src/jmh_duo_model.py) compares the
ordinary harmonic rule with six rules that pin the Midtones tangent.
The simplest pinned rule scales the low tangent along the accepted
Brightness path from reset. Three power rules test exponents 1/4,
3/8 and 1/2. A geometric blend combines the secant and power laws.
The last rule fits a correction to the secant law from input Midtones
and Black Level in the nine previous looks. Its leave-one-look-out
residuals help diagnose transfer to another look. They are separate
from scoring the refitted Grade.

Cross each rule with three Black Level falloffs. The falloff rejoins
the underlying curve at 45, 30 or 12 J at zero lift. For the two
shorter falloffs the join moves toward 45 J as the floor rises, so
the Black transform remains invertible. This tests how much broad
shadow spill can be reduced with the same signed Black transform.

Use the nine matched short fits from Study 003 as the reference.
Screen 21 candidates with the same two starts, 12 pilot and 60 main
steps per grade. Confirm the shortlist with four fresh starts and
500 main steps. If both shortlisted curves have a 45 J falloff,
also confirm the closest shortened falloff within the fit limits.
Use the same limits on holdout error, Grade pressure,
overlap, independent energy and midtone spill. Compare the two
remaining controls against each other and both Midtones controls.
Confirm on full positive-weight training, holdout and 512 validation
charts. Report signed and nonnegative AP1 separately, and replay the
512 charts with both photographic and uniform weights.

The finite checks match Small and Large edits using the same target
amounts as Study 003. Measure whether the floor, broad shadows and
Midtones move as intended. Compare the Brightness response along
the starting shadow band against the accepted Round 002 path.
Report the resets and mixed look alongside the nine fitted grades.

### Short screen

Nine curves met the fit limits. Two of them met the sampled overlap
and finite edit checks but retained all the original Black spill. The
30 J secant met the fit and overlap limits and reduced broad spill by
5.5%. It missed three Brightness requests. No curve passed every check.

| Curve | Mean holdout Δ | Worst holdout Δ | Peak overlap | Least independent energy | Missed edits |
|---|---:|---:|---:|---:|---:|
| Round 002 | — | — | 92.09% | 12.23% | 2 |
| 3/8 power, 45 J | +0.53% | +4.39% | 89.79% | 13.76% | 0 |
| 1/2 power, 45 J | +2.51% | +8.38% | 89.68% | 14.15% | 0 |
| Secant, 30 J | +3.51% | +13.79% | 76.72% | 21.64% | 3 |
| 3/8 power, 12 J | +27.62% | +50.24% | 66.58% | 36.54% | 0 |

The learned correction reduced tangent residual RMS from 0.360 to
0.347 stops on the original fits. When each look was left out in turn,
it rose to 0.460 stops. The learning result gives little reason to
couple the tangent to Black Level.

### Confirmation

**No two-control curve qualified.** The 30 J secant passed the holdout,
Grade pressure and independence limits on all three chart splits. It
missed one large lift at reset and both lifts on the mixed look. The
maximum available lift in the shadow band was 0.134 EV at reset and
0.095 EV on the mixed look, versus the requested 0.1 and 0.2 EV edits.
It passed all finite edits on the nine fitted looks. Mean Black spill
fell 5.6% relative to ordinary Black on the same curves.

| Curve | Mean holdout Δ | Worst holdout Δ | Grade hits + blocked | Balanced 512 validation | Peak holdout overlap | Least holdout independent energy | Missed edits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round 002 | — | — | 5 | 0.051184 | 93.51% | 9.42% | 2 |
| 3/8 power, 45 J | +0.52% | +4.20% | 5 | 0.054760 | 98.85% | 1.93% | 0 |
| 1/2 power, 45 J | +4.46% | +18.55% | 5 | 0.057860 | 92.40% | 11.27% | 0 |
| Secant, 30 J | +2.41% | +12.56% | 5 | 0.053867 | 82.42% | 20.67% | 3 |

Mean holdout change gives each grade's relative change equal weight.
With the balanced absolute metric the 30 J secant scores 0.038800 on
holdout, compared with 0.038941 for Round 002. Its independent weighted
validation error rises 5.24%, with signed source colors accounting for
91% of the increase at 5.11% of the photographic weight. Uniform
validation error falls from 5.002 to 3.913. Its maximum float64 inverse
error is 9.69 × 10⁻⁹. The float32 photographic p99.9 is 1.95 × 10⁻⁵,
with a worst case of 0.07495. Peak lower-curve curvature is slightly
higher than Round 002 (145.48 versus 143.90).

The 30 J secant is the strongest starting point for another experiment.
Its tangent approaches a finite ceiling as the low input approaches
zero, so simply extending that input's travel offers little lift.
Test a smooth boost that activates only below the neutral relative low
knot. All nine fitted settings are on the other side of that knot.
Separately test a shorter positive branch with the original signed
negative branch and joining slope. This would isolate whether the
signed-color regression is due to changing both sides of Black Level.
Neither change was evaluated here. No blind review was prepared.

### Reproducing the study

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1/jmh-duo
buck2 build --remote-only "$fit:jmh-duo-screen" --out "$dest-screen"
buck2 build --remote-only "$fit:jmh-duo-decision" --out "$dest-decision"
buck2 build --remote-only "$fit:pg01-jmh-duo" --out "$dest"
buck2 test --remote-only "$fit:jmh_duo_model_tests" "$fit:jmh_duo_probe_tests" \
  "$fit:jmh_duo_report_unit_tests" "$fit:jmh_duo_report_tests"
```

Open `index.html` to compare the reference with any confirmation curve.
Drag the shadow arc vertically for Brightness and the floor marker
for Black Level. Both panes share the same neutral J scale and show
the starting curve. Brightness uses sampled legal settings with their
exact spline coefficients. Black Level varies continuously. The
reference follows the Round 002 Brightness path from the fitted
starting curve. The preview displays neutral lightness. The chart
evaluation also measures the effect on colored pixels.

## PG 0.1 JMh · Black Level and Toe (005)

Can Toe replace Shadow Brightness as the only adjustment beside Black
Level? Each [candidate](src/jmh_black_toe_model.py) uses the same 60
open Grade controls and three Output controls as Study 004. The two
studies share the physical low input, fixed destination and pinned
Midtones tangent. Their difference is how the tangent at the low knot
moves. The reference uses the Round 002 Toe gesture with the starting
Brightness coordinate fixed separately at each look. Each candidate
has one automatic rule shared by all looks.

### Initial slope and tangent

Write (x, y) and (m, Y) for the low and Midtones knots in J. Toe in
stops is log₂(x/y), so increasing Toe by one stop halves the initial
Tone slope y/x. The displayed floor stays at Black Level L. With Black
falloff ending at E, the composite slope is (y/x)(1 − L/E)². E starts
at 45, 36 or 30 J and approaches 45 J at maximum L. Study 004 found
large fit regressions for 12 J, so 36 J tests the gap between the
other two endpoints.

Let u = x/m, u₀ = y/Y and d = mD/(Y − y) for the low tangent D.
All seven rules take the form d = F + q g(u). Their neutral value is
F₀ = 1/(1 − u₀) − q g(u₀). Secant tracks the Round 002 path at fixed
F, using one shared F₀. It reproduces the original gesture exactly
from reset. The adapted rules decrease F as u grows. This allows a
Toe edit to move more of the shadow band.

| Rule | q | g(u) | F/F₀ |
|---|---:|---|---|
| Secant | 7/8 | u/(1−u) | 1 |
| Bounded | 7/8 | u | 1 |
| Chord | 0 | u | 1 |
| Arc | 7/8 | u/(1−u) | (u₀+1/16)/(u+1/16) |
| Wide | 7/8 | u/(1−u) | (u₀+1/8)/(u+1/8) |
| Soft | 7/8 | u | (u₀+1/8)/(u+1/8) |
| Lift | 7/8 | u | Soft × (1+t²), t = max(0, (u₀−u)/(u₀+u)) |

For all seven rules, d is positive, (1−u)² d′ ≤ 7/8 and u d never
decreases. For Lift the extra factor acts only below u₀. There the
negative logarithmic derivative of F is u/(u+1/8) + t(1−t²)/(1+t²),
bounded by 0.19 + 0.5. This preserves the Round 002 sign argument
on both shadow segments. The signed rational Black transform and
the algebraic inverse are unchanged.

### Matched comparison

Use the same nine grades, short and confirmation fit budgets, 11
starting looks, overlap and independence limits, Grade endpoint budget
and broad shadow edit targets as Study 004. Rank by passing all checks,
then by total excess, number of failed checks, mean and worst holdout
regression. Confirm the best fixed-F Secant, the strongest remaining
rule and a third distinct rule with shortened Black falloff. The 512
validation chart stays out of fit selection. Separately measure ±¼ and
±½ stops of initial slope and the resulting log₂ change of J above the
floor in the [−9, −3) EV band. These slope tests help interpret the
gestures and do not replace the matched broad-shadow checks.

### Results

**Toe Lift, 36 J is the closest candidate. No design qualified.** Of
21 short fits, eleven met the fit limits and only Lift at 36 J met all
short checks. The additional lift below the neutral relative knot is
important. With the same 36 J Black falloff, Soft reached just 0.163
stops from reset and 0.120 in the mixed grade. Lift reached 0.336 and
0.298. Fixed-F Secant reached only 0.078 and 0.049. All four tested
initial slope steps were available in all eleven looks for each
confirmed design.

| Full fit | Mean holdout Δ | Worst Δ | Grade hits + blocked | Balanced validation | Peak holdout overlap | Missed broad edits |
|---|---:|---:|---:|---:|---:|---:|
| Round 002, Toe gesture | — | — | 5 | 0.051184 | 95.54% | 4 |
| Study 004 Brightness, 30 J | +2.41% | +12.56% | 5 | 0.053867 | 82.42% | 3 |
| Toe Secant, 30 J | +10.77% | +19.91% | 4 | 0.053068 | 89.38% | 4 |
| Toe Arc, 36 J | +3.27% | +24.50% | 6 | 0.049640 | 87.17% | 1 |
| Toe Lift, 36 J | +0.52% | +6.50% | 5 | 0.053006 | 87.48% | 0 |

Lift delivered all 44 broad edits with the correct direction, no
movement above Midtones and a fixed floor. Black spill fell 3.24%
relative to ordinary Black on the same curves. Across 42 matched
finite Black and Toe edits, validation sample overlap averaged 56.20%
and peaked at 82.79%. The two edits that would lower Black at reset
are unavailable at the floor. Neither fitted shadow control reached a
limit. The five Grade endpoints were in Linear. Two Output controls
also reached endpoints. The 512 chart error rose 3.56% relative to
Round 002. Uniform validation error fell from 5.002 to 3.952. Maximum
float64 inverse error was 1.48 × 10⁻⁹. Float32 photographic p99.9 was
2.13 × 10⁻⁵ with a worst case of 0.1697.

The initial slope is an uneven scale for a broad adjustment. With
Lift, increasing the slope by half a stop lifted the broad shadows by
0.242 stops on average. The reverse edit darkened them by 0.476 stops.
To lift by 0.2 stops took 1.15 slope stops at reset and 0.18 in the
−2 EV 5219 print look. A vertical curve drag can express the intended
lift directly. Its initial tangent can show what happens near black.

### Independence and signed colors

Lift missed only the 5% minimum on independent validation. On the
5219 print look, 4.9933% of Toe energy remained after projection on
Black and the two Midtones controls. Black and Toe overlap there was
47.55%. The [sensitivity audit](src/jmh_black_toe_sensitivity.py)
repeated the measurement with six central difference steps from
10⁻⁷ through 10⁻² of the physical control ranges. All six results
were below 5%. The same signed source AP1 sample at index 48122
accounted for over 95% of the Toe energy at every step.

That color has AP1 coordinates (7.790, −0.213, −4.561) and photographic
weight 2.02 × 10⁻⁸. Its fraction of the response energy was 0.013%
after Tone and 0.046% after Toning in JMh coordinates, then 95.44%
in open AP1. Those measurements use different coordinate systems.
Resetting global saturation and saturation contrast alone reduced its
open AP1 share to 4.30% and raised independent energy to 30.37%.
Excluding just the single color raised independent energy to 77.77%.
The study keeps the original weight, settings and failed result. The
2383 holdout also had strong leverage from a single signed color.
These diagnostics suggest investigating open AP1 sensitivity to
extreme signed inputs before a product decision. No blind review was
run and the neutral curve explorer cannot establish visual preference.

### Reproducing the study

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1/jmh-black-toe
buck2 build --remote-only "$fit:jmh-black-toe-screen" --out "$dest-screen"
buck2 build --remote-only "$fit:jmh-black-toe-decision" --out "$dest-decision"
buck2 build --remote-only "$fit:jmh-black-toe-sensitivity" --out "$dest-sensitivity"
buck2 build --remote-only "$fit:pg01-jmh-black-toe" --out "$dest"
buck2 test --remote-only "$fit:jmh_black_toe_model_tests" "$fit:jmh_duo_probe_tests" \
  "$fit:jmh_duo_report_unit_tests" "$fit:jmh_black_toe_report_tests"
```

Open `index.html` beside `summary.md`. Choose **Initial slope** for
equal slope changes, or **Broad shadows** for matched changes over the
shadow band. The blue tangent shows the slope after Black Level. Each
pane starts from its own fit. The prior Brightness design is available
in either selector.

## PG 0.1 JMh · Toe Lift 36 J follow-up (006)

Keep the two shadow controls from Study 005. Black Level sets the floor.
Dragging the curve sets the output J at the grabbed input, using the
nearest legal sampled Toe position. The initial slope remains a separate
measurement. Equal changes in slope stops have unequal effects on broad
shadows. The [browser check](tests/jmh_six_gesture_test.py) exercises
both directions at 20%, 45% and 74% of the distance to Midtones across
the eleven starting looks. It checks legal travel, the closest sampled
position, reversals, the fixed floor and the protected upper curve.

### Separating control response from safety

The [frozen settings](pg01_jmh_toe_005.json) preserve the controls,
chart scores and precision reference from Study 005. Reproduce them
with `:jmh-six-freeze[data]`. The study rechecks training and holdout
loss, the original minimum independence and stored AP1 round trips.
The 512 validation chart and 18 reserve EXRs are excluded from fitting.
The two known validation and holdout outliers motivate the study, so
their improvements alone cannot demonstrate generalization.

Measure control separation on the 18 reserve EXRs. Take one original
pixel per cell in the same deterministic 128 × 128 grid on each frame.
Use the actual Small and Large Black and broad Toe movements from Study
005, normalized by the achieved amount. Measure both Midtones controls
with local differences. Include Output for print and mixed looks and
view all looks through OpenDRT v1.1.0 Standard. Pool the four response
vectors' Gram matrices with equal weight per photo and matched step,
then compute absolute overlap and remaining energy in displayed Oklab
per look. Require mean/peak overlap ≤80%/90% and mean/minimum remaining
energy ≥15%/5% for each control. Report individual step maxima too.

The original signed open AP1 derivative checks on all three chart
splits remain available for diagnosis. No chart weights have changed.
The native scan includes all 41,691,136 pixels of the 18 frames for
each of four looks, including exact black. It uses open AP1 with
Output disabled, materialized between forward and inverse. Require
finite values and maximum float64 normalized channel error below
2 × 10⁻⁸. Count float32 errors over 0.0001, 0.001 and 0.01. Report
both signs, the worst source and location, and displayed crops.
These are CPU measurements. No shader precision is assumed.

### Isolated corrections and alternative saturation curves

* **Warp Density.** At sector fraction t, set x = 2t − 1. For left,
  center and right gains a, b and c, evaluate
  b + max(−x, 0)(a − b) + max(x, 0)(c − b). Both halves use the
  same midpoint. In the earlier evaluation an interval index and
  local coordinate could disagree under fused float32 evaluation.
* **Regional saturation.** A signed JMh color can have nonzero M
  at J = 0. Apply the same Shadow Saturation gain on that plane as
  on either side. Negate the stops in the inverse. This repairs the
  discontinuity. None of the 23 large chart errors crossed that plane.
* **Continuous shadow gain** combines these two corrections. It uses
  the nine original fits after verifying their losses.
* **Continuation at pivot** and **Continuation above pivot** also
  change global saturation at high M. Both use two short starts with
  60 main steps, followed by four fresh starts with 500 main steps
  for all nine grades. The holdout limits remain +5% mean and +15%
  worst relative to Round 002, with at most five Grade endpoints
  plus blocked controls. Retain the previous matched edit, spill
  and direction checks.

Let p = 0.59 |J|, h = 59 (the pivot at white), a = 2^Saturation
and g = a × Saturation Contrast. Keep the original curve up to
M₀ = p or p + h. Above M₀, let x = (M − M₀)/h and set

    M′ = a p + g (M₀ − p) + h [x + (g − 1) x/(1 + x)].

The slope is 1 + (g − 1)/(1 + x)². It starts at g, stays positive
and tends to one. With z = (M′ − a p − g (M₀ − p))/h, use the
nonnegative root of x² + (g − z)x − z = 0. The [implementation](src/jmh_six_model.py)
avoids cancellation near zero. Both continuations retain unbounded
chroma, preserve hue and add no control. At extreme M this also weakens
desaturation when g < 1. No conversion, capacity table or Output
behavior changes at fixed input to that stage.

### Results

**Keep Toe Lift 36 J with the stable Warp calculation and continuous
shadow gain as the leading research model.** No new Grade control,
landmark, saturation rolloff or inverse solver is needed for this
correction. The original 4.9933% validation measurement remains
reproducible under the historical open AP1 test.

| Version | Mean holdout Δ vs 002 | Worst Δ | Balanced 512 | Peak displayed overlap | Minimum independent energy | Native float32 >0.01 | Native float64 >2e−8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Toe Lift 36 J | +0.52% | +6.50% | 0.053006 | 87.73% | 9.68% | 27 | 0 |
| Continuous shadow gain | +0.52% | +6.50% | 0.053006 | 87.73% | 9.68% | 17 | 0 |
| Continuation at pivot | +0.09% | +6.09% | 0.052502 | 87.74% | 9.68% | 23 | 3 |
| Continuation above pivot | +2.36% | +25.27% | 0.052877 | 87.73% | 9.68% | 22 | 5 |

Both original and corrected versions passed all 44 requested broad
shadow edits. Lowering Black from reset is unavailable, leaving 42
matched Black and Toe pairs. Their mean displayed overlap across looks
is 71.92%. The mixed look's Small downward step reaches 90.57% overlap
individually. The 90% limit applies to each look after pooling all
its matched steps. The minimum independent response is Toe at reset.
The five Grade endpoints are in Linear. Two Output settings hit limits.

The explorer's vertical drag has less travel near the floor. Across
eleven looks, three grab positions and both directions, the reference
curve reached a limit on 3 of 66 requests at 3 plot units, 7 at 10
units and 21 at 24 units. All three limited short drags started at
20% of the distance to Midtones. The largest in-range positioning
error was 0.271 plot units on the reference and 0.289 across all
designs. No tested drag reversed direction, moved the floor or
changed the curve at or above Midtones.

At chart index 34620 on the −2 EV 8547 print look the inferred Warp gain
was 2.00936, the blue endpoint, even though the hue was 239.999641°
and the expected interpolated gain was 1.44104. Centered interpolation
reduced float32 inverse error from 0.08205 to 5.93 × 10⁻⁷. This also
reduced the photographic mass of chart errors over 0.01 from
1.42 × 10⁻⁸ to 6.05 × 10⁻¹¹. The remaining 22 cases were signed colors
close to a zero cone response. Even double precision on both sides of
a float32 AP1 store produced 14 large errors. The worst float32 chart
error remains 0.16966. Across 166,764,544 native round trips the worst
fell from 0.06843 to 0.01845. These errors concern recovering a Grade
input from stored open AP1. They do not measure forward fit error.

The gentler continuation at the pivot merits attention if numerical
precision is revisited. After refitting, the two original colors'
shares of Toe energy fell from 95.44% and 99.93% to 7.55% and 2.12%.
The new leaders accounted for 32.31% and 9.14%. This model passed the
original chart checks and reduced Grade endpoints to four, while
increasing Output endpoints to four. Three native float64 errors exceeded
the limit. At the worst pixel, one cone response was only 7.03 × 10⁻¹⁶
of the sum of the absolute matrix terms. Changing one stored AP1 channel
by one representable step raised the inverse error from 1.06 × 10⁻⁷
to 8.58 × 10⁻⁷. The later continuation also exceeded the worst-grade
holdout limit on the −2 EV 8547 print.

### Reproduction and review

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1/jmh-six
buck2 --isolation-dir jmh2026 build --remote-only "$fit:pg01-jmh-six" --out "$dest"
buck2 --isolation-dir jmh2026 build --remote-only "$fit:jmh-six-review" --out "$dest-review"
buck2 --isolation-dir jmh2026 test --remote-only "$fit:jmh_six_model_tests" \
  "$fit:jmh_six_precision_tests" "$fit:jmh_six_response_tests" "$fit:jmh_six_scenes_tests" \
  "$fit:jmh-six-review-tests" "$fit:jmh-six-gesture-tests" "$fit:jmh-six-packet-tests"
```

The private directory includes the labeled explorer, native crop strips,
`summary.md`, `precision.md` and `report.json`. The latter includes the
complete holdout, validation and mixed-precision results, original and
refitted stage measurements, individual edits and aggregate judgments
about qualification. It contains no human preferences.

The blind comparison selects the two highest-ranked qualifying
corrections, or one correction and the original. Rank by native count
and photographic chart mass of float32 errors over 0.01, then minimum
independence, holdout error and simplicity. Screen changes from each
side's own original at native resolution in both floating point and
the actual delivered JPEGs. Keep up to six per control and direction.
When pairs qualify, serve only the anonymous review directory on port
30080. Otherwise keep the previous site running. A completed export at
`scores/JMh-Shadows-006-scores.json` enables `:jmh-six-votes`.

For the original and Continuous shadow gain, all 774 comparisons
fell short of the visibility requirement at the Large step. The
review package contains only `unavailable.txt`. Round 002 remains
available on port 30080. Study 006 establishes no viewer preference.


## PG 0.1 Oklch and PG 0.1 Oklch+

These LUT-fit research models compared two alternative working spaces
to the original PG 0.1 reference.

**Why Oklch in both names?** Björn Ottosson introduced the better-known
[Oklab](https://bottosson.github.io/posts/oklab/) in 2020. Its Cartesian
`a,b` axes can equally be expressed as chroma and hue, giving Oklch.
Naoyuki Uchida calls the extension
[Oklch+](https://arxiv.org/abs/2606.05255v1) throughout the June 2026
preprint. The paper never uses the name “Oklab+”. We chose **PG 0.1 Oklch**
and **PG 0.1 Oklch+** to use consistent polar notation across the two
works. Both implementations use Cartesian opponent coordinates when
adding tints or measuring distances.

### Reproduce the comparison

The [nine grade returns](#grade-a-chart-in-another-application) for both
charts and the tracked 100-scene profile are required for the full study.
The numerical tests and conversion audit run independently of the returns.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 test --remote-only "$fit:ok_space_tests" "$fit:ok_model_tests" \
  "$fit:ok_reference_tests" "$fit:ok_place_tests" "$fit:ok_score_tests" "$fit:ok_report_tests"
buck2 build --remote-only "$fit:pg01-oklch-audit" --show-output
buck2 build --remote-only "$fit:pg01-oklch-study" --out buck-out/pg-0.1/oklch
```

Open `index.html` offline to switch between grades, error measures, chart
splits and step budgets. Select a response plot and move its cursor to
compare the models on the same input. `summary.md` lists the comparisons
and failed checks. `report.json` retains full precision, including inputs,
placement trials, physical controls, solver records and worst inverse samples.
The intermediate targets are `:pg01-oklch-layouts`, `:pg01-oklch-fits` and
`:pg01-oklch-validation`.

### What changes in the Grade

PG 0.1 grades in an open, signed modCAM16 chart. Tone and regional
saturation use H–K brightness `sqrt(J_A² + 66 C)`. Its UCS coordinates
serve a separate purpose in error measurement. Both alternative Grades
use their own native lightness and chroma without an added H–K term.
They retain the 61 Grade controls, three forward-only Relative Chroma
controls, stage order, analytical inverse and Linear axes.
The [study evaluator](src/ok_reference.py) accepts individual Grades
and mixed-direction stacks with optional destination clipping.

[Oklab conversion](src/ok_space.py) uses the [CSS Color 4 D65
matrices](https://www.w3.org/TR/css-color-4/#color-conversion-code)
and real cube roots of signed cone inputs. White at 203 nits maps to
100. A fixed scale per chart matches the median PG chroma of the six
75% Rec.709 bars after decoding. Warp keeps its 30° + 60°k anchors
and chart-space gain. A fully applied +1 Warp Exposure multiplies
linear light by eight in ordinary Oklab. Linear Exposure still doubles it.

Uchida fitted the exponent 0.73, chroma exponent 0.87 and half-response
chroma 0.34 to color-difference observations. With `t = (C / 0.34)^0.87`,
the published chroma is `t / (1 + t)`. At C = 0.34 this equals 0.5.
A +1 stop adjustment would reach 1, where the published inverse diverges.
The Grade therefore continues with `(1 + t) / 4` above that join, matching
value and slope. This is a study adaptation. Scoring keeps the bounded
curve. Both use the signed power of L for negative scene lightness.
The report records continuation usage before and after the open Grade.

For each destination RGB cone, the cubic Oklab inverse gives a hue-only
table of first exits at unit lightness. Each alternative shares the same
32,768 float64 radii per gamut (256 KiB). Scale the radius by absolute
Oklab lightness, then transform the capacity into the active chart.
Interpolation reserves room on both sides of each hue sample. This matters
near Rec.709 blue, where the red channel can go negative and later return
to positive. The audit measures the capacity lost to that safety margin.

### Matched fitting

Run each space with the original neutral-equivalent landmarks and again
with 14 continuous positions shared across the nine grades. The independent
positions cover three Tone destinations, four Toning levels, the Black
endpoint, the raw saturation pivot, four regional fractions and a separate
regional peak. White stays at 203 nits. Preserve the existing 0.1-unit
Tone spacing, 5% shadow and 10% highlight minimum ramp widths. Expand
artificial limits that bind and record physical or ordering constraints.

Fit on the supported photographic training colors of the 256 chart.
For each grade, divide the mean squared error in each metric by the same
metric's ungraded training error. The ungraded display reference includes
OpenDRT v1.1.0 Standard. Average the three normalized errors equally.
The two open XYZ grades and seven AP1 display grades each receive half
the total weight, split equally inside each group. Apply the Rec.709
target mask only to display grades.

Each fixed fit and final refit uses the AP1 matrix solver with two starts
(reset and +0.25 EV, with Strength 0.55 on the second display start),
12 pilot steps, a 0.008 pilot-scaled nonlinear Grade travel cost and
25 or 100 main steps. Four deterministic placement seeds each receive
up to 100 joint steps starting from the 100-step fixed fits. Placement
works in recoverable Linear control coordinates. Each final refit starts
fresh. Select layouts and sliders on training data alone.

Replay the frozen sliders on the 256 holdout and independent 512 chart
with photographic and uniform weights. Oklab and Oklch+ share a base
transform. The photographic profile uses modCAM16-UCS neighborhood
distances. The extra scores expose sensitivity to both choices. The
charts measure new colors from the same looks and cannot establish
visual preference or generalization to other grades.

### Results on the nine grades

The 100-step photographic errors below are fractions of ungraded error.
Lower is better. Open XYZ and Display are the two parts of validation.
Each row includes 2,949,120 open Grade round trips across both charts.

| Model | Landmarks | Holdout | Validation | Open XYZ | Display | Inverse misses |
|---|---|---:|---:|---:|---:|---:|
| PG 0.1 | Fixed | 0.046890 | 0.076848 | 0.102982 | **0.050714** | 0 |
| PG 0.1 Oklch | Fixed | 0.055103 | 0.098633 | 0.125751 | 0.071514 | 12 |
| PG 0.1 Oklch+ | Fixed | 0.051748 | 0.090724 | 0.104104 | 0.077345 | 16 |
| PG 0.1 | Refit | **0.042489** | 0.071950 | 0.092946 | 0.050955 | 0 |
| PG 0.1 Oklch | Refit | 0.044485 | **0.062648** | **0.070646** | 0.054650 | 25 |
| PG 0.1 Oklch+ | Refit | 0.044662 | 0.066824 | 0.075395 | 0.058253 | 13 |

**PG 0.1 won this earlier comparison.** Refitted PG led on holdout at both
budgets. Refitted Oklch improved the 100-step validation mix by 12.93%
over refitted PG, driven by Open XYZ. The open 5219 grade alone contributes
a quarter of the mix. Its validation error fell from 0.17435 to 0.13498,
while its holdout error rose from 0.08834 to 0.09318. The display average
favored PG. All twelve placement runs used their full 100 steps. Treat
these as matched-budget results. All three winning layouts put the
regional low endpoint at black. Oklch+ also used the minimum 10% width
between the regional middle and upper bend.

Both alternatives exceeded the normalized inverse tolerance of 2e−8.
At 100 steps all 66 misses involved a negative AP1 source channel. Of
these, 23 had positive photographic weight. Together the misses account
for at most 0.000029% of any single grade’s weight on either chart.
At 25 steps nine misses also occurred on nonnegative AP1 sources.
A signed stress probe illustrates how a near-zero cone response can
amplify AP1 rounding through the cube root. The independent validation
chart can veto the holdout choice and cannot promote another candidate.

Both alternatives passed the sampled full-Strength gamut and chroma
monotonicity checks. Their conservative tables lost less than 0.065%
of the first-exit radius at the 99th percentile in each gamut, with
narrow exceptions reaching 11.97% in AP1. Oklch roughly halved the
estimated arithmetic work of the open Grade. Its tables take 768 KiB
across the three gamuts, compared with about 38 KiB for PG 0.1.

### Compare the two continuous refits

The paired replay takes the 100-step controls and unrounded layouts of
PG 0.1 and PG 0.1 Oklch from the study. It separates the contribution of
negative AP1 inputs to each score and measures float32 sensitivity without
refitting or discarding a model for exceeding an inverse tolerance.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:pg01-oklch-pair --out buck-out/pg-0.1/oklch-pair
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:ok_pair_tests
```

See `comparison.md` for the two sets of landmarks, per-grade differences,
and precision results. `pair.json` includes the contribution of each chart
region and the worst float32 round trip per grade. Probe indices refer to
the flattened 256 chart followed by the flattened 512 chart. Both the
open Grade and forward Output run in float32 for this replay. OpenDRT and
the three scoring metrics stay in float64. The inverse probes materialize
AP1 between separate forward and inverse calls and exclude Output. These
CPU results do not establish precision on a specific GPU or host.

## Linear references and saturation coordinates

The [Linear references](src/pg01_linear.py) are the Rec.709 red and blue
75% bars. The vectorscope plots the encoded signals (0.75, 0, 0) and
(0, 0, 0.75). Decoding and normalizing to unit XYZ luminance gives the
primary chromaticities (0.640, 0.330) and (0.150, 0.060). Changing bar
amplitude alone leaves these directions fixed.

Both versions built the matrix with unit-Y XYZ inputs. The same rays
intersect the chromaticity plane `X + Y + Z = 1` at red
(0.64, 0.33, 0.03), blue (0.15, 0.06, 0.79) and D65
(0.3127, 0.329, 0.3583). Rescaling each input column and its output
by the same factor leaves the directional matrix unchanged. For
input basis B, output columns T and diagonal rescaling S,
`(T S) (B S)⁻¹ = T B⁻¹`.

The historical control rotated and scaled chromaticity displacements in
xy, then normalized the targets to unit Y. Moving its reference all the
way to blue would make its y coordinate `0.060 − 0.269 × Spread / 100`
at zero Heading. At +18.59% it reaches the old 0.01 floor. At +22.30%
the unclamped result crosses zero. The current linear Cb/Cr operation
avoids that division.

Spread and Heading scale and rotate linear Rec.709 Cb/Cr at fixed XYZ
luminance. Balance then multiplies the reference by `2^(-balance)`.
The [matrix construction](../../products/perceptual-grade-book/docs/book/src/theory/linear.md#shape-color-while-keeping-white)
fixes D65 and allows signed colors. Previous directional edits can render
differently. Archived studies retain their original xy geometry.

The Grade uses native JMh saturation `s = M / |J|`. At each post-Tone
`|J|`, Shadow or Highlight Saturation supplies a gain of
`2^(stops × fade)`, with each slider ranging from −2 to +2 stops.
The gain preserves hue and J, including the entire J = 0 plane. At
zero lightness the full shadow gain applies directly to both opponent
components. Neutrals stay neutral. The inverse negates the stops.
Black Level and Toning follow. Saturation Contrast holds **s = 0.54**
fixed in PG 0.1.3 and PG 0.1.4. Global Saturation then scales M in stops.

Only the [Blender Gizmo](../../products/perceptual-grade-blender/docs/GIZMO_DESIGN.md)
projects raw saturation onto a finite axis. The fitter, kernel parameters
and DCTL use the raw contrast pivot directly. Output Protection in
PG 0.1.4 and Knee in PG 0.1.3 both measure a fraction of gamut capacity.

## Relative Chroma

Through PG 0.1.3 the shoulder starts at Knee times the incoming gamut
capacity and Strength sets how much of it to apply. PG 0.1.4 uses
[scene gamut compression](#pg-014-scene-gamut-compression). Both retain the Relative Chroma
motion. Density ranges from −0.6 to +1 and
defaults to zero. Positive values reduce the magnitude of signed lightness,
negative values increase it. The compressed fraction of capacity follows the
new lightness. The [offline calibration](src/pg012_capacity.py) builds
one conservative 33 × 96 table per gamut in the JMh chart. At run time,
both lookups index the same table directly. The evaluator, Blender
and DCTL use the identical float32 table bytes.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 build --remote-only --show-output "$fit:pg012_capacity[report]" "$fit:pg012_capacity[table]"
buck2 test --remote-only "$fit:pg012_output_tests" "$fit:pg012_reference_tests"
```

### PG-Hue-001 · Hue gradients through Output and display transforms

The [blind study](src/pg013_hue/README.md) compares PG 0.1.3 Strength,
Knee and Density on synthetic signed JMh ramps, then compares display
transforms with identical AP1 input. The private audit follows the same
gradients through the cone boundary, PG Output, the display transform
and 16-bit PNG encoding. The review and diagnostics use LUT-fit’s own
[PG 0.1.3 evaluator](src/pg013_model.py) and the shipping calibration.
The [review findings](src/pg013_hue/README.md#review-findings) include a
comparison on five public EXRs and a reproducible ACES 2.0 HDR transition
on a positive AP1 ramp. Use the extreme ramps for stress testing only.

### PG-Repair-001 · JMh gamut compression

The [private review](src/pg013_repair/README.md) compares **PG 0.1.3 High Knee**,
**PG 0.1.3 Compression 1.2** and **PG 0.1.3 Compression 2** on photographs and public charts.
The experimental Output evaluators share the standard open Grade. The viewer
records whether either image is usable separately from which image is preferred.

### PG 0.1.3 practical-range gamut study

The study adds DaVinci Wide Gamut, ACES2065-1, ARRI Wide Gamut 3 and 4,
S-Gamut3 and S-Gamut3.Cine alongside the three existing spaces. It leaves
the product tables, controls and working spaces unchanged.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 build --remote-only --show-output "$fit:pg013-gamut-study[report]" \
    "$fit:pg013-gamut-study[summary]" "$fit:pg013-gamut-study[tables]"
buck2 test --remote-only "$fit:pg013_gamut_tests"
```

Use the Markdown report for comparisons. The JSON summary identifies the
matrix, grid, table hash, limiting cells, precision and failed candidates.
Use the candidate's `prefix` in the NPZ archive to read its `table` or
packed `angles`, `scale` and `words` with
[`decode`](src/pg013_gamut_atlas.py). The `shipping` candidates use the
original row grid. All study tables place 33 rows uniformly in
`u = r / (r + 0.5)` from black to 10,000 neutral-equivalent nits.

**The domain applies to both lookups.** Use the neutral luminance of
`abs(J)` and `abs(J′)`, up to and including 10,000 nits. This bounds
the precision report and Density analysis without imposing a channel
peak. Above that, the study lookup continues using the final M/r ratio.
There is no accuracy or monotonicity claim outside the domain.

The [signed ray reference](src/pg013_gamut_rays.py) follows the first
connected RGB interval from neutral. Some hues leave the gamut and
later re-enter, which can make the first exit jump between neighboring
hues. The inner variant also requires nonnegative adapted cones. A
constrained fit can keep a continuous interpolant inside the sampled
boundary while giving up substantial M near a jump.

The [integer audit](src/pg013_gamut_bounds.py) bounds the log slope
of absolute M in every decoded cell, including the moving hue edges.
It checks ideal interpolation of the stored numbers. The separate RGB
and precision checks use samples. At fixed input, Knee and Density,
increasing Strength cannot increase absolute M before Clip Negative
in the passing range. Moving Density can change absolute M either way.

**Study result.** The selected nine packed tables use 46,368 bytes.
They pass the slope test for Density from −0.70 to +1 with at least
0.059 margin. The three existing gamuts plus ARRI Wide Gamut 4 and
S-Gamut3 use 25,760 bytes in the new packed layout. These five stayed
below 0.40% maximum sampled boundary loss. The regression test allows
0.50% for this shortlist. Defer the remaining four pending better
treatment of disconnected intervals. These percentages describe
available M at the boundary. They do not predict changes to every pixel.

### Historical PG 0.1 calibration

The earlier [frozen samples](b27_cone_samples.npy) apply to modCAM16.

The [production audit](src/pg01_audit.py) exercises every 0.001 Density
step with 86,454 signed samples across AP1, Rec.2020 and Rec.709. It
found no sign, direction or reset errors. At full Strength, all 190,512
positive-lightness grid cases and 70,308 extra primary-ridge probes
stayed within the tabulated capacity and produced nonnegative RGB at
the test tolerance of 1e−10. These are sample results. Signed inputs,
interpolation error and partial Strength can still yield negative RGB.

Across eight increasing Strength settings, neither absolute nor relative
chroma increased. At a fixed Density the same property holds across all
9,216 interpolation cells before clipping in the mathematical model.
The [capacity slope bound](../../products/perceptual-grade-book/docs/book/src/theory/hk-guard.md)
gives a limiting Density of −0.613659 near AP1 blue. Rounding inward to
−0.6 leaves a margin for the three gamuts. Adjusting Density itself can
still change absolute chroma. The blind review tested only ±0.2 and ±0.4.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 build --remote-only --show-output "$fit:pg01-audit[report]"
buck2 test --remote-only "$fit:pg01_output_tests" "$fit:pg01_reference_tests"
```

## Fit the standard model

Place the [nine chart returns](#grade-a-chart-in-another-application)
at their training and validation paths. The pilot and main fit use the
tracked [100-scene photographic profile](#photographic-profile).
The two XYZ targets score the open Grade. The seven display targets
include AP1 Output and the OpenDRT v1.1.0 Standard view. Their historical
`aces` chart key identifies the data layout. No display view runs in
the public scene-linear evaluator.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:pg014-smoke --show-output
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:fit --show-output
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:score --show-output
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:pg014-comparison --out buck-out/pg-0.1.4/comparison
```

The smoke target fits and replays one open and one display grade.
`:fit` and `:score` select `:pg014-fit` and `:pg014-score`. For one grade,
build a target such as `:pg014-score-ev0-2383fix[result]`. Use
`:pg013-fit` and `:pg013-score` for the previous model. Each format 8
record names the model, solver, view, chart, corpus, profile, calibration
and table digest. For each grade, divide each squared color error by
that metric's ungraded photographic training MSE, then average the three
normalized errors in modCAM16-UCS, Oklch and Oklch+. Reuse that training
normalization on holdout and validation. The independent 512 chart stays
out of training. Scores include each metric, their mean, uniform scores
and open Grade inverse checks.

The `controls.grade` object contains 60 named settings in physical units,
including `toe_lift_ev`. For open XYZ, `controls.output` is null. For a
display fit it contains Protection, Compression Reach and Compression Density.
The optimizer varies the shoulder coefficient a directly because the
derivative with respect to Compression Reach vanishes at Full. It starts at
Full and at 0.55 slider travel. To export, set q = (1 − a)^(1/p) and
recover s = (1 − k)(1 − q) / ((1 − k)(1 − q) + 0.2 q). PG 0.1.4 fit
records use format 9 and the physical key `compression_reach`. Replay
checks the physical controls against the fitted vector and rejects
records with an earlier format. To evaluate one fitted
Grade, pass the Grade settings to the [public evaluator](#evaluate-the-reference-grade).
For a display fit, merge the Output settings into the same mapping and use
`gamut="ap1"` before applying the view.

Use `:pg01-fit` and `:pg01-score` to reproduce PG 0.1 with its original
objective and format 6 records. Its 61 open settings include
`input_low_midtones_ev` and `shadow_contrast`. Both models retain the
same internal vector length, with different active slots and neutral
values. Replay checks model identity and rejects incompatible fits. The
[archived Resolve studies](dctl/README.md) retain their previous generators.

The [Layout 28 record](pg01_layout28.json) preserves the nine original
four-start study fits. It contains the accepted row from
`:b26-white-study[result]` with the slider values, solver coordinates,
losses and input fingerprints. The public tests use the archived design
to decode its original asymmetric Density range. Applying the same slider
values to Relative Chroma can produce different pixels.

### Direct Linear fitting and the range study

The [standard solver](src/pg01_solver.py) fits nine offsets from the
identity matrix in scene-linear AP1 jointly with all other active controls.
It retains the reset and +0.25 EV starts, 12-step pilot and 25 main steps
by default. Nonlinear Grade travel keeps its 0.008 pilot-scaled weight.
Linear and Output carry no travel cost. Warp retains its certificate.

To [recover the controls](src/pg01_matrix.py), express the matrix M in
XYZ and solve `M q = W` for unit-Y D65 W. Exposure is `−log₂(q_Y)` and
the source white is `q / q_Y`. Remove exposure and CAT16 to obtain a
map that fixes W. Each transformed primary gives Balance from its
luminance. Normalize the primary to unit Y and express its displacement
from W along the original displacement and its quarter turn. Their polar
coordinates give Spread and Heading.

Recovery checks unprojected source white, positive gains, slider limits,
inverse safety and matrix reconstruction. Singular forward transforms
can have valid slider settings without a unique inverse. If recovery fails,
refit from the best feasible checkpoint and a projected seed. Keep the
checkpoint as a candidate. The fitter never exports the projection based
on the free matrix's loss. Formats 6 through 8 keep the free matrix and
selected physical Grade separate. The first nine entries of `fit.unit`
encode independent Linear controls with a polygon parameterization of
white. The following range study used PG 0.1.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 build --remote-only "$fit:pg01-linear-study" --out buck-out/pg-0.1/linear-matrix
```

The study runs 25 and 100 main steps on all nine grades and retains both
old slider baselines. Two 75% slider fits share a pilot normalizer to
isolate Linear travel cost. The historical fitter coupled headings to a
common ±90° rotation and ±50° difference, with Spread limited to −96%
through +150%. The direct fitter recovers the full independent product
headings and permits Spread close to −100% within the inverse guards.

The range comparison refits the standard and previous xy winners in both
domains. The wider domain starts at ±12 stops of Exposure, ±4 stops of
Balance, up to +400% Spread and source xy coordinates up to 1 while
retaining CAT16 safety. Active numerical bounds trigger further widening.
Training winners seed matched repeats and single-control follow-ups.
Both domains can use any training candidate within their limits. This is
a finite-budget local search.

The output contains `summary.md`, `report.json`, per-grade `trials/` and
`examples/manifest.json`. A flag requires at least 5% lower holdout and
independent 512-chart validation errors at 100 steps and on the repeat
for a common exceeded control. A recommendation for one control also
requires its isolated trial to pass. Flagged grades get matched sRGB
PNGs and a validation strip with target, current and widened rows. Open
XYZ previews use OpenDRT for viewing only. Numerical flags are candidates
for visual review.

#### Range study results

These are nine-grade means. Lower is better.

| Main steps | Solver | Holdout | Independent validation |
|---:|---|---:|---:|
| 25 | Previous xy solver | 7.5034 | 10.3720 |
| 25 | Previous 75% solver | 9.6633 | 12.9506 |
| 25 | Exported matrix fit | 6.9527 | 10.0456 |
| 25 | Paired refit, current range | 4.8679 | 7.1255 |
| 25 | Paired refit, wider range | 4.8679 | 7.1255 |
| 100 | Previous xy solver | 3.4777 | 5.4787 |
| 100 | Previous 75% solver | 4.0116 | 6.3376 |
| 100 | Exported matrix fit | 4.3751 | 6.0261 |
| 100 | Paired refit, current range | 3.2808 | 5.2398 |
| 100 | Paired refit, wider range | 3.2812 | 5.2348 |

The matrix solver required constrained recovery on two grades per
budget. At 100 steps, 2383 reached +150% Yellow–Blue Spread after
recovery and open 5219 reached −2 stops of Yellow–Blue Balance. No grade
met the widening threshold. Only 5219 → 2383 at EV −2/+2 selected a
wider-range winner in the paired 100-step comparison. Extra Yellow–Blue
Balance reduced validation error by 1.16% while holdout rose 0.11%.
On the cross-seeded repeat, validation rose 2.18% and holdout rose
0.56%. No image pairs were triggered.

The older slider search obtained almost identical scores with and
without Linear travel cost when the pilot scale was held fixed. Direct
matrix fitting recovered most of the short-budget loss, while at
100 steps the previous 75% solver still had lower holdout error.
The paired refits had extra iterations and access to both historical
and new candidates. Their much lower errors inside the current ranges
show there is room to improve initialization and search. This study
does not justify wider product sliders.

The report also expresses the exported primary targets in a full-primary
xy Spread and Heading geometry. All nine 100-step exports admit that
decomposition at the current limits. This checks individual fitted
matrices. The two control laws still respond differently as a slider
moves, particularly for blue near the xy floor.

### Historical Linear slider refit with 75% bar references

The `:pg01-slider-fit` and `:pg01-slider-score` targets retain the format 5
slider solver with 75% bar references.
The comparison targets `:pg01-xy-fit` and `:pg01-xy-score` reproduce the
previous 25% CIE xy model. Both runs use the same nine charts, 100-scene
photographic weights, 0.36 raw saturation pivot, Relative Chroma Output,
two starts, a 12-step pilot and 25 main steps. The first two grades use
open XYZ. The remaining seven use AP1 and OpenDRT v1.1.0 Standard.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 build --remote-only "$fit:pg01-xy-score" "$fit:pg01-slider-score" --show-output
```

Loss is the photographically weighted mean squared distance in
modCAM16-UCS, excluding the travel penalty. Fit and holdout use
separate halves of the 256×256 chart. Validation uses the independent
512×512 chart. A negative change means less error. Summary changes
compare the arithmetic mean losses, weighting every grade equally.

| Grade | New fit | xy holdout | New holdout | Change | xy validation | New validation | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5219 · EV 0 | 12.7323 | 11.3276 | 12.0300 | +6.20% | 18.5590 | 19.6290 | +5.77% |
| 8547 · EV 0 | 29.9106 | 13.3405 | 28.3034 | +112.16% | 18.8956 | 32.8422 | +73.81% |
| 2383 | 3.8078 | 4.0399 | 4.0849 | +1.11% | 4.6544 | 5.0672 | +8.87% |
| 5219 → 2383 · EV 0 | 5.1258 | 4.7900 | 5.0266 | +4.94% | 6.0222 | 6.3783 | +5.91% |
| 5219 → 2383 · EV −1/+1 | 6.4946 | 5.9810 | 6.4810 | +8.36% | 7.5495 | 9.1491 | +21.19% |
| 5219 → 2383 · EV −2/+2 | 8.9740 | 6.9854 | 9.0582 | +29.67% | 10.9009 | 15.3090 | +40.44% |
| 8547 → 2383 · EV 0 | 13.6583 | 12.2367 | 13.9614 | +14.10% | 13.2804 | 15.4789 | +16.55% |
| 8547 → 2383 · EV −1/+1 | 4.4783 | 4.4555 | 4.5453 | +2.02% | 6.2835 | 6.5131 | +3.66% |
| 8547 → 2383 · EV −2/+2 | 3.3979 | 4.3744 | 3.4788 | −20.47% | 7.2031 | 6.1883 | −14.09% |
| **Two open XYZ** | 21.3214 | 12.3340 | 20.1667 | +63.50% | 18.7273 | 26.2356 | +40.09% |
| **Seven display** | 6.5624 | 6.1233 | 6.6623 | +8.80% | 7.9848 | 9.1549 | +14.65% |
| **All nine** | 9.8422 | 7.5034 | 9.6633 | +28.78% | 10.3720 | 12.9506 | +24.86% |

At this budget, validation loss rose on eight grades. Open 8547 accounts
for most of the increase. No active Grade control hit a non-default
endpoint. Output Knee reached its maximum on the 5219 → 2383 EV 0 and
−1/+1 grades. Density reached +1 on 2383 and −0.6 on 8547 → 2383 EV −1/+1.

#### Sensitivity to the fitting budget

Repeating both fits with 100 main steps gives the following results.
The previous xy runs reproduce all nine archived fits at each budget.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 build --remote-only -c lut_fit.pg01_steps=100 "$fit:pg01-xy-score" "$fit:pg01-slider-score" --show-output
```

| Grade | New fit | xy holdout | New holdout | Change | xy validation | New validation | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5219 · EV 0 | 9.9950 | 8.6065 | 9.7080 | +12.80% | 16.0940 | 15.6572 | −2.71% |
| 8547 · EV 0 | 4.8056 | 3.6357 | 4.9246 | +35.45% | 6.1693 | 8.8360 | +43.23% |
| 2383 | 3.1632 | 3.5419 | 3.6150 | +2.06% | 4.2723 | 4.3733 | +2.36% |
| 5219 → 2383 · EV 0 | 3.6509 | 3.3580 | 3.5928 | +6.99% | 5.7184 | 5.0200 | −12.21% |
| 5219 → 2383 · EV −1/+1 | 4.6237 | 3.9245 | 4.6672 | +18.92% | 5.3551 | 6.7221 | +25.53% |
| 5219 → 2383 · EV −2/+2 | 4.3347 | 3.2285 | 4.3047 | +33.34% | 4.5864 | 8.1242 | +77.14% |
| 8547 → 2383 · EV 0 | 3.0504 | 2.4733 | 3.0537 | +23.47% | 2.8382 | 3.8039 | +34.02% |
| 8547 → 2383 · EV −1/+1 | 1.3630 | 1.7020 | 1.3874 | −18.48% | 2.7545 | 2.4380 | −11.49% |
| 8547 → 2383 · EV −2/+2 | 0.8710 | 0.8289 | 0.8508 | +2.63% | 1.5202 | 2.0637 | +35.75% |
| **Two open XYZ** | 7.4003 | 6.1211 | 7.3163 | +19.53% | 11.1317 | 12.2466 | +10.02% |
| **Seven display** | 3.0081 | 2.7224 | 3.0674 | +12.67% | 3.8636 | 4.6493 | +20.34% |
| **All nine** | 3.9842 | 3.4777 | 4.0116 | +15.35% | 5.4787 | 6.3376 | +15.68% |

The extra steps reduced the overall validation gap to 15.68%. The new
model improved on three grades and lost ground on six. Both starts
reached the step limit for every new fit. The largest validation increase
was on 5219 → 2383 at EV −2/+2, where both Strength and Knee reached
their upper limits. No active Grade control hit a non-default endpoint.

The new geometry also changes which matrices the sliders can represent.
For example, the previous blue xy reference was only
`f = 0.25 × 0.060 / 0.26175` of the unit-Y displacement from D65 to blue.
For YB Balance `b`, the directional matrix alone scaled the full blue
primary's luminance by `1 + (2^(-b) − 1) / f`. In the 100-step xy fits
that factor was −0.174 for 2383 and 4.843 for 5219 → 2383 at EV −2/+2.
The new control gives exactly `2^(-b)`, always between 0.25 and 4.
This limits extreme primary gains and changes the optimizer's sensitivity
near reset. The comparisons include both effects.

#### How much of the gap is a matrix limit?

Hold Exposure, source white and all nonlinear controls fixed. For each
old directional matrix, transform each unit-Y primary. Its resulting
luminance `g` gives the new Balance `−log2(g)`. Divide the transformed
primary by `g`, measure its linear Cb/Cr, and divide that complex number
by the input primary's Cb/Cr, with Cr as the imaginary part. The argument
of this ratio gives Heading and its modulus gives `1 + Spread / 100`.
Both matrices fix D65. Matching the two primaries therefore matches the
whole matrix. A nonpositive gain, a Balance outside ±2 stops or a ratio
above 2.5 prevents this direct translation.

Applying these equations to the saved xy controls gives in-range
equivalents for eight of nine 25-step winners and seven of nine 100-step
winners. Only 2383 failed at 25 steps. At 100 steps, 2383 and 5219 →
2383 at EV −2/+2 failed. For example, these settings reproduce the
25-step 8547 directional matrix up to rounding of the listed values.

| Axis | Balance | Spread (%) | Heading (°) |
| --- | ---: | ---: | ---: |
| Cyan–Red | +0.018684 | −2.791523 | +2.010672 |
| Yellow–Blue | −0.405210 | −27.636037 | −4.836626 |

At 25 steps, 98.2% of the net increase in validation loss occurred on
grades where this translation is feasible. At 100 steps the share was
52.9%. These are analytical feasibility checks on the saved controls.
These historical fits optimize in slider coordinates, with a penalty for moving
near their limits. The optimization path and penalty can both change even
when an identical matrix is available.

### Historical study of the raw contrast pivot

This study retains the 25% xy axes and format 4. Its result, 0.36,
remains fixed in the current model.

With all nine private charts available, reproduce the search, refits,
selection and independent replay with one command.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:pg01-pivot-study --show-output
```

The [search](src/pg01_pivot.py) varied only the shared raw pivot and
each grade's own controls. It used the 100-scene weights, fixed per-grade
pilot normalizers and a travel penalty of 0.008. Starting from 0.08,
0.16, 0.32 and 0.64 in log space gave 0.371079, 0.362519, 0.352660 and
**0.355032** respectively. All four reached 100 iterations inside the
search interval [0.02, 1.28]. The lowest training objective selected the
last result. A boundary hit requires expanding the interval and repeating
the search.

The [rounding study](src/pg01_round.py) fitted each candidate from the
same two fresh starts for 50 steps per grade. It included both neighbors
on each grid, deduplicated at the coarsest step, and two references.
All six used the new stop law. The old pivot row isolates the old crossing
point within this model. Changes are per-grade percentages of the
continuous candidate's 256×256 holdout loss. Each grade counts equally.

| Raw pivot | Grid | Mean change | Worst change | Worst grade | Grade / Output endpoints | Passed |
| ---: | ---: | ---: | ---: | --- | ---: | --- |
| 0.22910144 | Previous | +11.50% | +56.34% | 8547 | 0 / 3 | Reference |
| 0.35503210 | Continuous | 0% | 0% | — | 0 / 2 | Reference |
| 0.35 | 0.05 | +3.11% | +58.10% | 8547 → 2383 · EV −2/+2 | 0 / 4 | No |
| 0.40 | 0.05 | +3.40% | +32.77% | 8547 | 0 / 3 | No |
| **0.36** | **0.01** | **−8.29%** | **+3.08%** | 5219 → 2383 · EV −1/+1 | **0 / 3** | **Yes** |
| 0.355 | 0.005 | −5.15% | +17.44% | 8547 | 0 / 4 | No |

The limits were +2% mean and +10% worst. The selection prefers the
coarsest passing grid, then fewer active non-default Grade endpoints,
then lower mean change. At **0.36** the three Output endpoints were
maximum Knee on 2383 and minimum Density on 5219 → 2383 at EV −2/+2
and 8547 → 2383 at EV 0.

The selected pivot and controls were frozen before opening the independent
512×512 charts. Mean validation loss across grades was 9.0251 at 0.36,
9.8071 at the continuous pivot and 11.0287 at the old crossing. Relative
to the continuous choice, the mean per-grade change was −7.26%, with a
worst increase of 4.33%. Seven grades improved. Short fits can find
different local optima even at nearby pivots.

### Historical refit with raw saturation and 25% xy axes

This fit used two starts, a 12-step pilot and 25 main steps on the
training half of the 256×256 chart. The [scorer](src/b22_fit.py) checks
each frozen winner's training loss, then evaluates the held-out half and
a separate 512×512 chart. Errors are photographically weighted mean squared
distances in modCAM16-UCS, excluding the travel penalty. Lower is better.
The first two rows use open XYZ. The remaining seven use AP1 Output
followed by OpenDRT v1.1.0 Standard.

Changes compare with the previous regional response and contrast pivot at
the same budget, 25% Linear displacement, Relative Chroma, Density limits
and photographic weights. Scores precede rounding sliders to UI steps.

| Grade | Fit | Holdout | Change | Validation | Change | Strength | Knee | Density |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5219 · EV 0 | 11.5973 | 11.3276 | +1.49% | 18.5590 | +2.64% | — | — | — |
| 8547 · EV 0 | 13.2296 | 13.3405 | +88.22% | 18.8956 | +49.46% | — | — | — |
| 2383 | 3.6896 | 4.0399 | +1.01% | 4.6544 | +0.42% | 0.44162 | 0.99961 | 0.34530 |
| 5219 → 2383 · EV 0 | 4.8159 | 4.7900 | +2.35% | 6.0222 | +1.57% | 0.17385 | 0.99999 | 0.84482 |
| 5219 → 2383 · EV −1/+1 | 5.9939 | 5.9810 | −4.04% | 7.5495 | −10.71% | 0.17576 | 0.84238 | 0.89513 |
| 5219 → 2383 · EV −2/+2 | 6.9891 | 6.9854 | +4.68% | 10.9009 | +5.99% | 0.21280 | 0.10230 | −0.58079 |
| 8547 → 2383 · EV 0 | 12.2477 | 12.2367 | −3.47% | 13.2804 | −0.29% | 0.27682 | 0.20883 | −0.50140 |
| 8547 → 2383 · EV −1/+1 | 4.4366 | 4.4555 | −2.32% | 6.2835 | +4.18% | 0.00000 | 0.13162 | −0.60000 |
| 8547 → 2383 · EV −2/+2 | 4.2630 | 4.3744 | +5.69% | 7.2031 | +5.19% | 0.25126 | 0.40438 | 1.00000 |

| Targets | Previous holdout | Raw holdout | Previous validation | Raw validation |
| --- | ---: | ---: | ---: | ---: |
| Two open XYZ | 9.1244 | 12.3340 | 15.3620 | 18.7273 |
| Seven display | 6.1375 | 6.1233 | 7.9288 | 7.9848 |
| All nine | 6.8012 | 7.5034 | 9.5806 | 10.3720 |

No active Grade control reached a non-default endpoint. Knee reached
its upper limit on 5219 → 2383 at EV 0. Density reached +1 on 8547 →
2383 at EV −2/+2. At EV −1/+1 on the same stock, zero Strength makes
Knee and Density inactive.

The open 8547 grade accounted for most of the short-budget regression.
To check sensitivity to optimization time, keep the pivot at 0.36 and
increase only the main fit to 100 steps. This option leaves the smoke,
pilot, placement and rounding budgets unchanged.

```sh
buck2 build --remote-only -c lut_fit.pg01_steps=100 //libraries/perceptual-grade-lut-fit:pg01-xy-score --show-output
```

| Fixed pivot 0.36 | Holdout, 25 steps | Holdout, 100 steps | Validation, 25 steps | Validation, 100 steps |
| --- | ---: | ---: | ---: | ---: |
| 8547 · EV 0 | 13.3405 | 3.6357 | 18.8956 | 6.1693 |
| Two open XYZ | 12.3340 | 6.1211 | 18.7273 | 11.1317 |
| Seven display | 6.1233 | 2.7224 | 7.9848 | 3.8636 |
| All nine | 7.5034 | 3.4777 | 10.3720 | 5.4787 |

Both starts reached 100 steps on every grade. The longer run improved
all nine validation losses. It measures sensitivity to the budget within
the new model. The comparison between models above uses 25 steps each.

**Earlier results are historical.** B24-C2 used the current weights with a
different Output model. Other studies also used different objectives or
weights. Refit both sides on the same current inputs before comparing
losses. The previous profiles, studies, settings and blind-review scores
remain available for replay. The B21 review informed the design choice
without contributing votes to the fitting objective.

## B27 · Direct Output compression

This blind study compared two Density laws on the same photographs.
PG 0.1 adopted Relative Chroma. The original renderer and scores remain
available for replay. No grade fitting was involved in the review.

### Capacity and cost

The [frozen calibration](b27_cone_samples.npy) is a copy of the pre-existing
`cone.npy` output of `:b16-cone-table` at revision `52be8afa9149`.
Its SHA-256 is `e209e737e972821935acf49e16262495e88ddd0f5e8c74f61b55d7799bdaa496`.
The historical calibration used numerical boundary searches. The PG 0.1
[packer](src/b27_cone.py) reads only the frozen samples, checks their
digest and layout, and packs them without recalibration. The three
float32 tables in AP1, Rec.2020 and Rec.709 order occupy 39,204 bytes.
Each of the 33 rows contains three moving primary hues followed by
32 inverse radii on each of the three hue sectors.

The [two laws](src/b27_capacity.py) address rows and columns directly
and interpolate locally. Each takes two capacity lookups, independent of
the sliders. The [PG 0.1 Blender benchmark](../../products/perceptual-grade-blender/docs/performance/grade-tree.md)
recorded six capacity texture reads, down from 24. Matrix reads were
separate. At the time of this study the Grade had 866 Compositor nodes
and 894 Shader nodes, before raw saturation removed 55 nodes in each
editor.

Both use the [half-power shoulder](#b22-output-and-density-limits)
including the Strength blend. Write it as `S(C, L)` for input chroma `C`
and limit `L`. Let `J` be signed lightness, `B0 = B(h, |J|)`,
`p = C / (C + B0)` and `d = 4 × Density`. Both output
`J′ = J × 2^(d (t − p))` and preserve hue.

* **Relative chroma** uses `u = S(C, B0)`, `t = u / (u + B0)` and
  `C′ = u × B(h, |J′|) / B0`. The shoulder controls the fraction of
  available chroma at the new lightness. Beyond the two capacity
  evaluations it needs one exponential, a square root and arithmetic.
* **Absolute chroma** uses `Cb = B(h, |J| × 2^(d (0.5 − p)))` and
  `C′ = S(C, Cb)`. It places the knee and blends chroma in the same
  units as the former density-ray model. It computes lightness with two exponentials in total,
  a square root, two additional powers and a piecewise rational mapping.

For the absolute mapping define `F(x) = x^α / (x^α + Cb^α)`, where
`α = 1 / (1 + ln(2) × Density / γ)` and `γ` is the appearance chart
exponent. Write `z = F(C)` and `w = F(C′)`. For `C ≤ Cb`, set
`t = p w / z`. For `C′ ≤ Cb < C`, set `t = w`. Above the boundary
use `v = (w − 0.5) / (z − 0.5)`, `m = (p − 0.5) / (z − 0.5)` and
`t = 0.5 + (p − 0.5) v / (m (1 − v) + v)`. Evaluate the powers
through ratios bounded by one and guard collapsed intervals.

Zero Strength, neutrals and colors below the respective knees bypass
compression. At zero capacity both keep lightness and scale the opponent
axes by `1 − Strength`. The two laws coincide at zero Density.

### Blind review and diagnostics

The [renderer](src/b27_render.py) uses the 100 pinned B22 photographs
in signed XYZ D65. It resets the open Grade and leaves Clip Negative off.
Each pair uses Strength 0.72, Knee 0.55 and one of −0.4, −0.2, +0.2 or
+0.4 Density. Rec.709 feeds Khronos PBR Neutral and AgX. AP1 feeds ACES
2.0 and OpenDRT 1.1.0 Standard. Both sides use the same SDR view and
the same full-frame, ICC-tagged sRGB JPEG encoding.

On the decoded JPEGs, a 4×4 block counts as changed at OKLab distance
0.025 or higher. Require at least 0.5% changed blocks across the frame
or 50% in a 64×64 window. The [selection](src/b27_pack.py) targets
four cases per view and Density, redistributes shortages and caps the
review at 64. A photograph can appear twice only if the view or Density
sign differs. Of 1,600 comparisons, 120 passed in 27 photographs.
The review contains 45 pairs across those 27 photographs. It measures
preferences where a difference is visible. The sample is deliberately
enriched for those differences.

The [audit](src/b27_audit.py) covers all three gamuts. At full Strength,
381,024 positive-lightness grid cases at Knee 0.55 and another 140,616
cases around the moving primaries, including both Knee limits, produced
no negative RGB or capacity overruns at the test tolerance. These are
sampled checks. At Strength 0.72 extreme inputs can still exceed capacity.
Signed lightness is preserved even when it is negative.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 --isolation-dir b21 build --remote-only --show-output \
  "$fit:b27-audit[report]" "$fit:b27-inventory[summary]" "$fit:b27-review" \
  "$fit:b27-review[tar-zst]" "$fit:b27-review[zip]"
buck2 --isolation-dir b21 test --remote-only "$fit:b27-tests"
```

Both archives contain only the blind site. Extract one, open `index.html`
and export JSON after scoring. The separate `:b27-inventory[key]` can
be loaded after completion. Place `B27-round-001-scores.json` in
`scores/` to enable `:b27-report[analysis]` and `:b27-report[judgments]`.
The analysis counts raw votes and gives each photograph equal weight
within each breakdown. Same, Tie and Neither are separate outcomes.

### Round 002 · Combined SDR and HDR review

Pairs 001–045 keep Round 001's JPEG bytes, order, A/B assignments and
starting sides. Pairs 046–096 use 51 different photographs. Each HDR
pair compares the same two Output laws at the same settings with AP1
as the compression gamut. Both sides use one 1,000-nit display transform.

| HDR transform | Rec.2100-PQ output | Selected |
| --- | --- | ---: |
| ACES 2.0 | Full Rec.2020 via the pinned OCIO config | 26 |
| OpenDRT v1.1.0 Standard | P3-limited Rec.2020 via release preset 6 | 25 |

Both [transforms](src/b27_hdr_render.py) already output absolute PQ codes.
The [encoder](src/b27_hdr.py) clamps to the 1,000-nit code and rounds
once to full-range RGB16. Each PNG carries `cICP` bytes `9 16 0 1` before
the image data, matching the [HDR Color Picker](../../products/hdr-color-picker-web/src/preview_png.ts).
The picker's 2.03 gain applies only to its display-linear 203-nit units.
Here 100, 203 and 1,000 nits encode as 33297, 38055 and 49271.

The [selection](src/b27_combined.py) screened 800 HDR comparisons across
the same 100 photographs, two transforms and four Density settings.
Decode the quantized RGB samples into linear Rec.2020 nits, average 4×4
blocks and convert to ICtCp. Count a block at ΔEITP ≥ 5. Require at least
0.5% changed blocks overall or 50% in a 64×64 window. This admitted 241
comparisons across 55 photographs. Use a fresh photograph for each HDR
case while possible and balance coverage across transforms and Density.
The combined review has 57 distinct photographs.

From the repository root, build the site into a fresh directory. The
`[zip]` and `[tar-zst]` subtargets of `:b27-round-002-review` also work
offline. The separate `:b27-round-002-inventory[key]` and `[manifest]`
are for analysis. Keep them outside the served directory.

```sh
fit=//libraries/perceptual-grade-lut-fit
buck2 --isolation-dir b21 test --remote-only "$fit:b27-tests" "$fit:b27-round-002-tests"
buck2 --isolation-dir b21 build --remote-only --show-output "$fit:b27-round-002-inventory[summary]"
buck2 --isolation-dir b21 build --remote-only "$fit:b27-round-002-review" --out buck-out/b27-round-002-site
```

To publish on a trusted network, use a local image with Python 3 at
`/usr/bin/python3`. The workspace image is available on this host. Docker
must see the same absolute path to the built site. This serves plain HTTP
on all IPv4 interfaces. Anyone who can reach port 20080 can read the
photographs. Only the blind review directory is mounted.

```sh
image=$(docker inspect --format '{{.Image}}' rei-workspace)
docker run --detach --name perceptual-grade-b27-review --pull=never \
  --restart unless-stopped --read-only --cap-drop=ALL --security-opt=no-new-privileges \
  --user 65534:65534 --workdir /site --publish 0.0.0.0:20080:8080 \
  --mount "type=bind,src=$PWD/buck-out/b27-round-002-site,dst=/site,readonly" \
  --entrypoint /usr/bin/python3 "$image" -I -B -u -m http.server 8080 --bind 0.0.0.0 --directory /site
```

Open `http://epyc:20080/` using the Docker host's LAN address if needed.
Use `docker stop perceptual-grade-b27-review` to stop sharing. To refresh,
remove the stopped container with `docker rm perceptual-grade-b27-review`,
build to a fresh directory and recreate the container with that mount.

Scores stay in this browser for this origin. **Import CSV** accepts a
Round 001 export and preserves any Round 002 HDR scores. Check the HDR
display and browser's PQ PNG support before scoring pair 046. The
dynamic-range warning is advisory. Export CSV for backup and JSON for
analysis. The [completed score sheet](scores/B27-round-002-scores.json)
enables `:b27-round-002-report[analysis]` and `[judgments]`.

### Round 002 results

**Absolute chroma had a small advantage after accounting for repeated
photographs.** Of 96 pairs, 52 elicited a preference, 42 looked the same
and two had a visible difference with no preference. The reviewer never
chose **Neither**, selected A and B 26 times each and chose the
initially displayed side 24 times.

| Display transform | Absolute | Relative | Same | Tie |
| --- | ---: | ---: | ---: | ---: |
| SDR · ACES 2.0 | 5 | 2 | 9 | 0 |
| SDR · OpenDRT v1.1.0 | 6 | 2 | 5 | 0 |
| SDR · Khronos PBR Neutral | 3 | 3 | 4 | 0 |
| SDR · AgX | 2 | 2 | 2 | 0 |
| HDR · ACES 2.0 | 7 | 7 | 11 | 1 |
| HDR · OpenDRT v1.1.0 | 8 | 5 | 11 | 1 |
| **Total** | **31** | **21** | **42** | **2** |

The 14 photographs shown three times favored Absolute 20–6. The other
43 favored Relative 15–11. Weighting each judgment by the reciprocal
of its photograph's appearance count reduces Absolute's share of direct
preferences from 59.6% to 52.8% (15.67 vs 14.00 weighted votes).
The 30 new HDR photographs in pairs 046–075 split 7–8. The 21 returning
photographs in 076–096 split 8–4. Scene mix and viewing order changed
together, so these results cannot isolate an effect of familiarity.

At Density ±0.2, 27 of 40 pairs looked the same. At ±0.4, 15 of 56 did.
At −0.4 in HDR, Relative led 5–1 with ACES and Absolute led 4–1 with
OpenDRT. These small groups used different photographs. A matched
comparison would show the same photographs at the same Density through
both transforms in interleaved order. This review alone gives weak
evidence for a universal preference between the two laws.

```sh
buck2 --isolation-dir b21 build --remote-only \
  //libraries/perceptual-grade-lut-fit:b27-round-002-report --out buck-out/b27-round-002-report
```

## B26 · Open XYZ regression and continuous search

Use the same nine graded chart returns as B25, at both resolutions.
The three targets run remotely. The study includes the first two.

```sh
buck2 --isolation-dir b21 build --remote-only //libraries/perceptual-grade-lut-fit:b26-attribution --show-output
buck2 --isolation-dir b21 build --remote-only //libraries/perceptual-grade-lut-fit:b26-search --show-output
buck2 --isolation-dir b21 build --remote-only //libraries/perceptual-grade-lut-fit:b26-study --show-output
```

* **Attribution** compares continuous B25 with the matched A02_1000
  refit. It decomposes UCS error into lightness, chroma and hue, checks
  shared color coverage and replays every saved start. The factorial
  comparison refits 16 combinations of Tone law, landmarks, regional
  color controls and the A02 Grade shoulder. Four more refits restore
  one landmark group at a time. Separate diagnostics isolate Warp
  Exposure and Neutral Protection in both models. A transferred fit
  tests the response penalty on the same starting settings. None of
  those diagnostics can become a scored candidate.
* **Search** places 14 continuous landmarks on the 5219 and 8547
  training halves. The trained layout is shared. Both grades then
  restart from reset and the same three exposure offsets as B25. Each
  start gets up to 200 steps. A single design must lower photo-weighted
  UCS MSE on both grades on both the 256 holdout and 512 chart. The
  ranking minimizes the worst percentage change from A02_1000, then
  the mean, then the number of controls. See `summary.md` for the
  eligibility checks, raw scores and uniform replay.
* **Study** replays the winner on the original error strata, freezes its
  landmarks and fits seven separate ACES grades with B22 Original Output.
  This last comparison cannot change the Open XYZ winner. If no design
  passes, the study skips these two follow-ups. Open `comparison.html`
  offline to inspect the fitted Tone, global chroma gain and Warp curves.
  The `[plot]`, `[summary]` and `[result]` subtargets provide the HTML,
  Markdown and JSON individually.

Warp Neutral Protection is the ratio of chroma to absolute lightness
where a sector's exposure has half effect. For normalized solver input
`u`, B25 decodes it as `0.008 × (1.5 / 0.008)^u`. The precision variant
uses `u²` in the exponent. The physical range and the pixel operation
stay the same, while the optimizer's steps and travel cost change.
The exposure variant restores the A02 Warp Exposure range.

Both evaluation charts have informed design exploration. The comparison
measures performance on these charts and grades. It is not a blind test
of generalization. The continuous search predates the subsequent rounding
and White Contrast studies.

### What the B26 experiment found

**Precision** won the four-way Open XYZ comparison. It retains the
60-control B25 pipeline. At the original continuous B25 landmarks, the
solver change by itself moved 8547 holdout error from 5.3750 to 3.6928
against 4.2627 for A02_1000. New landmarks were useful for balancing
the four scores. The original travel cost penalized a good 8547 solution
heavily because the solver placed Neutral Protection too close to its
lower limit. The fixed-layout and warm-transfer diagnostics measure
these effects separately.

The result has three important qualifications.

* Only one of the four 8547 starts for Precision won on both charts.
  Precision Exposure did so on all four. The latter trades a smaller
  worst-case gain for more consistent fits through a narrower Warp
  Exposure range.
* Both Precision fits put Neutral Protection near 0.013. This leaves
  about 0.34% of its linear physical range below the setting and only
  3.2–3.5% of its measured two-sided UCS response. The 5% gate applies
  to newly added saturation controls. It excluded Precision Knee even
  though its four photo-weighted results were strong.
* The selected landmarks regressed on all seven ACES display grades.
  Mean photo-weighted errors rose 44.85% on holdout and 21.21% on the
  512 chart. Three fits reached maximum Output Knee and one reached
  maximum Output Density. Keep the Open XYZ layout experimental.

The `b26_page_tests` target exercises the complete study offline in
Chromium. The `b26_plot_tests` target uses a small standalone fixture.

### B26 Precision trained on all nine grades

```sh
buck2 --isolation-dir b21 build --remote-only //libraries/perceptual-grade-lut-fit:b26-nine-study --show-output
```

This experiment fixes the Precision design before fitting. The two Open
XYZ and seven ACES grades jointly determine one set of 14 continuous
landmarks. Each grade contributes its training loss divided by its B22
pilot loss, plus Grade travel cost. The fit uses the same four starting
layouts, 100-step limit, Precision coordinates and geometry checks as
the two-grade search. The training objective selects the layout.

With the layout frozen, each grade gets four fresh starts of up to 200
steps. Only ACES uses the three Output controls. The report compares
each winner with the matched A02_1000 refit on the 256 holdout and 512
chart using the tracked 100-scene profile. The group scores average
per-grade percentage changes. Uniform scores use the same settings.
`[summary]` provides the tables and `[result]` includes the placement
trials, frozen settings, input identities and Grade inverse checks.

The nine-grade fit beat A02_1000 on both charts for 8547 alone and
8547 with 2383 at zero exposure offset. The table gives mean changes
in photo-weighted UCS MSE relative to A02_1000.

| Grades | Holdout | 512 chart |
|---|---:|---:|
| Open XYZ | −9.70% | −7.23% |
| ACES | +39.35% | +23.20% |
| All nine | +28.45% | +16.44% |

All four placement starts and all 36 Grade starts reached their step
limits. The chosen layout passed the landmark and Grade inverse checks.
Every ACES fit reached at least one Output limit. Density reached its
maximum five times and its minimum once. Knee reached its maximum twice
and its minimum once. The results leave the production layout unchanged.

### B26 Precision with OpenDRT v1.1.0

```sh
buck2 --isolation-dir b21 build --remote-only //libraries/perceptual-grade-lut-fit:b26-opendrt-study --show-output
```

This study changes the display transform on the prediction side. Each
model sends its own signed, scene-linear AP1 Output to OpenDRT Standard
at 100 nits. The seven display-linear XYZ targets, Rec.709 masks and
100-scene profile are identical across views. The two Open XYZ grades
bypass Output and both display transforms. In the JSON, `mode: "aces"`
identifies the historical display data and control domain. The `view`
field identifies the OpenDRT runs.

Both A02_1000 and B26 use four fresh starts of up to 200 steps per
display grade. They share a B22 training pilot recalibrated under OpenDRT
for that grade. The fixed run keeps the ACES-trained B26 landmarks and
Open XYZ fits. The retrained run places all 14 continuous landmarks
jointly on nine grades from four starts of up to 100 steps, checks all
starts for boundary contact and refits every grade. Both runs select
settings on training data alone and replay them with photographic and
uniform weights.

The differentiable implementation in `src/b26_opendrt.py` adapts Jed
Smith's [OpenDRT v1.1.0](https://github.com/jedypod/open-display-transform/releases/tag/v1.1.0)
under GPLv3. It scores linear Rec.709 before encoding. The CPU host
compiles the pinned release DCTL, decodes its Rec.1886 signal with
power 2.4 and scores it independently. Every OpenDRT winner must agree
within 0.1% relative MSE on each split and weighting. The `[summary]`
subtarget provides the comparisons. The `[result]` subtarget includes
the scores, host checks, placements, settings and control audits.

On the seven display grades, switching views with B26 landmarks held
fixed reduced mean photographic UCS MSE by 33.42% on holdout and 27.51%
on the 512 chart. After retraining, B26 improved on its ACES scores on
both charts for all seven grades. The comparison with A02_1000 depends
on the chart. Each row below averages per-grade percentage changes
relative to A02_1000 using the same view. Negative values favor B26.

| B26 layout and view | Display holdout | Display 512 | All nine holdout | All nine 512 |
|---|---:|---:|---:|---:|
| Original, ACES 2.0 | +39.35% | +23.20% | +28.45% | +16.44% |
| Fixed, OpenDRT | +3.44% | −5.83% | +0.52% | −6.14% |
| Retrained, OpenDRT | +5.05% | −8.82% | +1.58% | −8.24% |

Retrained B26 beat A02_1000 on both charts for two display grades,
8547 with 2383 at zero offset and at −1/+1 EV. The largest remaining
holdout loss was 2383 alone (+37.43%). All B26 placement and Grade
starts reached their step limits. The selected OpenDRT layout had peak
curvature 12.972 against a limit of 15, with no landmark contacts,
Grade endpoints or Grade inverse failures. Output hit two limits, both
Density maxima, down from nine contacts under ACES. The largest host
replay discrepancy was 0.000044%. These results are exploratory and
leave the production models unchanged.

### B26 Precision landmark rounding

This run keeps T17, B22 Original Output and Precision's finer optimizer
coordinates for Warp Neutral Protection. The seven display grades use
OpenDRT v1.1.0 Standard. Both Open XYZ grades bypass Output and OpenDRT.
The 100-scene profile, target masks, B22 pilot normalization and 0.008
Grade travel penalty match the shorter OpenDRT study above. The earlier
scores are historical. The comparison here refits A02_1000 from scratch.

```sh
buck2 --isolation-dir b21 build --remote-only --show-output \
  //libraries/perceptual-grade-lut-fit:b26-round-study \
  //libraries/perceptual-grade-lut-fit:b26-round-sensitivity
```

* Four starts of up to 300 joint steps place the 14 independent landmarks
  on training data. Any contact with a search bound requires widening
  and retrying all four starts before the grid search. Unresolved
  contacts block the search.
* The two B25 grids below each use 1,024 weighted training samples per
  grade, two grouped sweeps retaining eight layouts and 30 warm adjustment
  steps. The shortlist includes exact 18% grey and 1,000-nit alternatives.
* Every finalist, continuous B26 and A02_1000 gets four fresh starts per
  grade of up to 500 steps. Each grade keeps the best penalized training
  objective. Reported changes use unpenalized UCS MSE.
* `:b26-round-decision` uses the photographic 256 holdout. Allow a mean
  increase of at most 2% and a worst grade increase of at most 10% versus
  continuous B26. Each grade contributes one percentage change. Require
  interior landmarks, no blocked or non-default Grade endpoints, valid
  Warp and Tone, neutral reset, signed open inversion and single-bowed
  C² regional ramps with peak curvature at most 15 on the unblended axis.
  Within one percentage point of the best passing mean, prefer fewer
  active non-default Output endpoints, fewer fine ticks, more exact
  anchors, lower mean error and then layout code.
* If no candidate passes, `:b26-round-refined-study` runs one further
  search around the two closest rejected layouts using ⅛ EV, 2.5 J_A and
  0.0125 ticks. A failed 512 signed inverse blocks export of the chosen
  layout without reopening selection.

The study exposes `[summary]`, `[result]` and `[selected]`. Frozen 512
scores and all uniform scores are descriptive. Every reported OpenDRT
score must agree with the compiled DCTL host within 0.1% relative MSE.
The study's one-tick estimates use sampled training colors before refits.
`:b26-round-sensitivity[summary]` measures each eligible move on the full
training set with the final controls, source nits and Black lift fixed.

#### Frozen layout B26-003

All four initial placements were interior. All six rounded layouts
passed the 256 checks. B26-003 had both the lowest mean error and the
fewest active Output endpoints. Its largest loss against continuous B26
was +1.65% on 5219 with 2383 at −1/+1 EV. No refinement was needed.

| Landmark | Continuous | Frozen |
|---|---:|---:|
| Tone Low Midtones, Midtones, Peak | −8.3457, −1.8601, +0.5329 EV | −8.5, −2, +0.5 EV |
| Toning Shadows, Low Midtones, Midtones, Highlights | −9.5430, −4.1722, −0.9497, +2.4779 EV | −9.5, −4.25, −1, +2.5 EV |
| Black Level endpoint | 51.816 J_A | 55 J_A |
| Saturation Contrast pivot | 0.41884 | 0.45 |
| Regional Saturation heights | 0.07731, 0.33393, 0.53179, 0.69593 | 0.075, 0.325, 0.525, 0.7 |
| Regional Saturation peak | +6.008 EV | 1,000 nits |

EV is relative to 203 nits. The normalized final height stays at 1.
The regional peak moved far from its continuous fit. With the winning
controls held fixed, its neighboring +2 and +2.5 EV choices changed the
full training error by only −0.08% and +0.05%. Tone Midtones was much
more sensitive. Moving it half a stop without refitting increased error
by 501% downward and 656% upward.

Each row gives B26-003's mean change in photographic UCS MSE. Negative
values favor B26-003. Both charts have informed previous model design.

| Reference | Grades | 256 holdout | 512 replay |
|---|---|---:|---:|
| Continuous B26 | All nine | −0.98% | −2.84% |
| A02_1000 | All nine | +0.24% | −11.37% |
| A02_1000 | Open XYZ | −5.06% | −10.69% |
| A02_1000 | OpenDRT | +1.76% | −11.56% |

B26-003 beat A02_1000 on four of nine holdouts and seven of nine 512
replays. The biggest holdout regression was 2383 alone (+24.96%).
Open 5219 regressed on both charts (+8.25% and +10.25%), while open
8547 improved on both (−18.37% and −31.64%). Relative to continuous
B26, the uniform 512 mean rose 1.22%. All four placement seeds and
21 of 36 Grade starts for B26-003 reached their iteration limits.
Omitting one start increased holdout error by up to 0.64% on average,
with a worst individual increase of 5.78%. The study establishes
a usable rounded layout without establishing a global minimum.

There were zero Grade endpoints, blocked edits or signed inverse
failures. Warp Neutral Protection came within 5% of its minimum on
three grades. Output Density reached its maximum three times and Knee
once. Regional curvature peaked at 11.652, with no detected overshoot
or reversed bend. The largest discrepancy in OpenDRT host scores across
the study was 0.000055%.

```sh
buck2 --isolation-dir b21 build --remote-only --show-output \
  '//libraries/perceptual-grade-lut-fit:b26-round-freeze[spec]'
buck2 --isolation-dir b21 test --remote-only //libraries/perceptual-grade-lut-fit:b26_spec_tests
```

`src/b26_spec.py` is the generated landmark record. The test compares it
byte for byte with the export and reconstructs all nine sets of physical
controls. Use `b26_frozen.design()` for the accepted LUT-fit model. Neither
module feeds back into the original rounding search. Blender and DCTL
remain unchanged.

### B26 highlight anchor study

The Tone destination sets the output brightness at a fitted input. Beyond
the last anchor the curve continues along its tangent in J_A. In B26-003,
the final destination is 287.09 equivalent nits, but the fitted source on
open 8547 is about 6,460 nits. This experiment asks whether moving the
destination up, or keeping it and adding an independent Peak input,
improves the fit. Toning Highlights sets the upper color landmark.

Each row below repeats with Toning Low Midtones at −4.5, −4.25 and −4 EV,
in that order. EV is relative to 203 nits. Layout 1 reproduces B26-003.
The other frozen landmarks, including Regional Saturation at 1,000 nits,
stay fixed.

| Layout IDs | Upper Tone destinations (nits) | Toning Highlights (nits) |
|---|---:|---:|
| 0–2 | 287.09 | 1,148.34 |
| 3–5 | 406 | 1,148.34 |
| 6–8 | 574.17 | 1,148.34 |
| 9–11 | 812 | 1,148.34 |
| 12–14 | 1,000 | 1,148.34 |
| 15–17 | 1,000 | 1,000 |
| 18–20 | 287.09 and 1,000 | 1,148.34 |
| 21–23 | 287.09 and 1,000 | 1,000 |

Dual Tone adds one slider for 61 open Grade controls and 64 with Output.
It preserves T17's geometric tangent at White, uses a positive PCHIP
tangent at Highlights and continues with the last secant after Peak.
The rational quadratic intervals retain their algebraic inverse. Each
input resets to its destination. The source pair must stay ordered with
at least 0.1 J_A between them and a 10,000-nit ceiling. The travel audit
holds the other physical input fixed while measuring the available EV
range on either side.

The screen runs two starts of up to 100 steps per grade on the same nine
grades and 100-scene profile as the rounding study. Confirmation uses
four starts of up to 500 steps, reusing the checked full B26-003 fits.
It covers layouts 0–2, 12–17 and 21–23, the strongest screen result in
each family, the best half-stop single and the matching 1,000-nit single
for the strongest dual. A layout appears once even if picked several ways.

Use the rounding study's 256 gates against continuous B26. A dual must
also lower the equal-grade mean photographic holdout error by at least
2% versus the best passing single, with no individual loss above 10%
and no increase in active Output endpoints. Within one percentage point
of the lowest passing mean, prefer fewer sliders, half stops and shared
1,000-nit landmarks if the counts of Output hits, near-limit Grade and
near-limit Output settings are each no higher. Uniform and 512 errors
are descriptive. A signed 512 inverse failure can veto the result.
The study makes a recommendation and leaves `src/b26_spec.py` unchanged.

```sh
buck2 --isolation-dir b21 build --remote-only --show-output \
  //libraries/perceptual-grade-lut-fit:b26-anchor-screen \
  //libraries/perceptual-grade-lut-fit:b26-anchor-study \
  '//libraries/perceptual-grade-lut-fit:b26-anchor-plot[plot]'
buck2 --isolation-dir b21 test --remote-only \
  //libraries/perceptual-grade-lut-fit:b26_anchor_page_tests
```

The screen and study expose `[summary]` and `[result]`. Open
`comparison.html` offline to compare grades, curves, slopes and travel.
Peak curvature samples each upper interval at 1,025 positions with
White normalized to 1 on both axes. The input responses use 2,049
uniform J_A samples from White to 10,000 equivalent nits. Independence
is one minus the squared cosine between the two derivative vectors.
It measures how much of one edit the other cannot reproduce locally.
Highlight errors instead use the original scene XYZ Y × 203 on supported
chart colors. The subsets above 203 and 1,000 nits overlap. Their mass
and sample counts appear alongside the scores.

#### Results

All 20 layouts use the same 100-scene photographic weights. The first
four score columns show the mean and worst per-grade change in UCS MSE
against B26-003. The next two show the mean against the matched
A02_1000 refit. Each grade has equal weight. Positive values indicate
regressions. The worst grade can differ between the 256 holdout and
512 replay.

White Contrast adjusts the slope at 203 nits with a single 1,000-nit
Tone destination. Each White Contrast row follows its matched single.

| ID | Tone design | Tone (nits) | Toning high (nits) | Toning Low (EV) | Mean 256 | Mean 512 | Worst 256 | Worst 512 | vs A02_1000 256 | vs A02_1000 512 | Active Output hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | B26-003 | 287.09 | 1,148.34 | −4.25 | 0.00% | 0.00% | 0.00% | 0.00% | +0.24% | −11.37% | 4 |
| 0 | Single | 287.09 | 1,148.34 | −4.5 | −0.54% | −0.42% | +4.92% | +3.40% | −0.23% | −11.37% | 4 |
| 2 | Single | 287.09 | 1,148.34 | −4 | +1.16% | −1.41% | +7.44% | +2.41% | +1.59% | −12.80% | 5 |
| 3 | Single | 406 | 1,148.34 | −4.5 | −1.03% | +0.62% | +4.87% | +14.08% | −0.74% | −10.78% | 5 |
| 12 | Single | 1,000 | 1,148.34 | −4.5 | +5.91% | +5.08% | +47.70% | +47.89% | +5.13% | −6.83% | 5 |
| 24 | White Contrast | 1,000 | 1,148.34 | −4.5 | −0.33% | +0.23% | +4.78% | +3.56% | −0.29% | −10.92% | 4 |
| 13 | Single | 1,000 | 1,148.34 | −4.25 | +5.24% | +10.45% | +38.19% | +79.68% | +4.60% | −2.62% | 4 |
| 25 | White Contrast | 1,000 | 1,148.34 | −4.25 | +0.81% | +3.17% | +5.00% | +12.94% | +0.90% | −8.87% | 4 |
| 14 | Single | 1,000 | 1,148.34 | −4 | +4.98% | +2.00% | +21.68% | +21.48% | +4.64% | −9.60% | 3 |
| 26 | White Contrast | 1,000 | 1,148.34 | −4 | +0.67% | −1.21% | +5.30% | +6.04% | +0.75% | −12.33% | 4 |
| 15 | Single | 1,000 | 1,000 | −4.5 | +5.70% | +5.45% | +47.69% | +47.87% | +4.91% | −6.30% | 4 |
| 27 | White Contrast | 1,000 | 1,000 | −4.5 | +0.05% | −0.83% | +4.77% | +3.17% | +0.16% | −11.83% | 6 |
| 16 | Single | 1,000 | 1,000 | −4.25 | +4.07% | +7.96% | +31.30% | +57.98% | +3.45% | −4.71% | 3 |
| 28 | White Contrast | 1,000 | 1,000 | −4.25 | −0.24% | −0.19% | +3.86% | +5.45% | −0.21% | −11.65% | 5 |
| 17 | Single | 1,000 | 1,000 | −4 | +8.09% | +5.11% | +48.61% | +47.86% | +7.35% | −7.18% | 4 |
| 29 | White Contrast | 1,000 | 1,000 | −4 | +1.09% | −0.20% | +7.35% | +4.95% | +1.20% | −11.49% | 5 |
| 18 | Dual | 287.09 and 1,000 | 1,148.34 | −4.5 | −0.99% | −1.16% | +4.81% | +3.08% | −0.76% | −11.84% | 4 |
| 21 | Dual | 287.09 and 1,000 | 1,000 | −4.5 | −1.33% | −0.60% | +4.82% | +6.60% | −1.12% | −11.69% | 4 |
| 22 | Dual | 287.09 and 1,000 | 1,000 | −4.25 | −1.05% | −1.11% | +2.27% | +4.09% | −0.85% | −12.18% | 5 |
| 23 | Dual | 287.09 and 1,000 | 1,000 | −4 | +0.21% | −1.12% | +7.35% | +3.24% | +0.49% | −12.45% | 4 |

Layout 0 won the travel tie-break. It changes only Toning Low Midtones.
Its gain over B26-003 is small compared with the 0.96% change in mean
holdout error seen when omitting a start. Layout 3 had the lowest error
among the singles. Layout 21 improved on it by 0.30%, below the 2% gate.
On open 8547, layout 21 left just 1.40% of the Peak range above its
setting. Its highlight curvature reached 4.57 and its terminal slope was
1.26, compared with 0.50 and 0.054 for B26-003. The extra input allowed
a steep rise at the top of a long, strongly compressed interval.

With Low at −4.25 EV, moving only the Tone destination to 1,000 nits
raised holdout error by 38.19% on 8547 with 2383 at zero offset. Moving
Toning Highlights to 1,000 nits as well reduced that loss to 31.30%.
Adding White Contrast reduced that loss to 2.48%. All six 1,000-nit
singles with automatic White slope failed both accuracy gates. All
20 layouts passed the signed inverse and Grade travel checks.

#### White Contrast at 203 nits

Layouts 24–29 repeat 12–17 with a third contrast control and no added
point. The existing Shadow and Midtone Contrast controls edit the
tangents at Low Midtones and Midtones. White Contrast multiplies the
geometric mean of the secants on either side of White by `2^stops`,
over the same −3 to +3 stop range. Zero recovers the original single.
Increasing the slope lowers the curve just below White and raises it
just above White. White remains at 203 nits, and the next destination
is 1,000 nits. The tail keeps its original slope for fixed input settings.

Each layout goes directly to the same four-start confirmation. The
61st Grade control must earn the same 2% gain as the dual-input design.
The merged viewer opens on the lowest-error White Contrast layout with
its matched single and B26-003. The recommendation appears separately.

White Contrast reduced mean photographic error on both charts in all
six matched comparisons. The best White Contrast fit on the 256 holdout
was layout 24. Its error was still 0.71% higher than layout 3, the best
passing single. Layout 0 won the original tie-break. PG 0.1 uses layout
28 for its controls and 1,000-nit landmarks. Results below use
the same nine-grade mean, with each comparison calculated per grade.

| White Contrast vs single | Toning high (nits) | Toning Low (EV) | 256 holdout | 512 replay |
|---|---:|---:|---:|---:|
| 24 vs 12 | 1,148.34 | −4.5 | −4.63% | −2.96% |
| 25 vs 13 | 1,148.34 | −4.25 | −3.35% | −3.99% |
| 26 vs 14 | 1,148.34 | −4 | −3.85% | −2.54% |
| 27 vs 15 | 1,000 | −4.5 | −3.99% | −4.41% |
| 28 vs 16 | 1,000 | −4.25 | −3.48% | −5.31% |
| 29 vs 17 | 1,000 | −4 | −5.34% | −3.57% |

For the shared 1,000-nit layout with Low at −4.25 EV, the 8547 plus
2383 grade at zero offset used −2.31 stops of White Contrast. Its
fitted White slope fell from 0.439 to 0.089. This reduced the holdout
loss against B26-003 from +31.30% to +2.48%. Open 5219 used +0.51
stops. Across the six layouts the smallest remaining White Contrast
travel was 11.5%. There were no blocked Grade edits, non-default Grade
endpoints or signed inverse failures. Output still hit four to six
endpoints per layout. Between 18 and 27 of each layout's 36 starts
reached the 500-step limit.

```sh
buck2 --isolation-dir b21 build --remote-only --show-output \
  //libraries/perceptual-grade-lut-fit:b26-white-study \
  '//libraries/perceptual-grade-lut-fit:b26-white-plot[plot]'
buck2 --isolation-dir b21 test --remote-only \
  //libraries/perceptual-grade-lut-fit:b26_white_tests \
  //libraries/perceptual-grade-lut-fit:b26_white_report_tests \
  //libraries/perceptual-grade-lut-fit:b26_white_page_tests
```

## B25 · Photographic landmarks

The study keeps T17 and the signed, shared Density ray of B22 Original.
It fits one layout across two open XYZ and seven ACES grades using the
tracked 100-scene profile. Each grade has independent controls. White
stays at 203 nits. Tone, Toning and Regional Saturation can share a
rounded number by coincidence. None of their positions are tied.

| Independent constants | Count | Primary grid | Finer grid |
|---|---:|---:|---:|
| Tone destinations | 3 | ½ EV | ¼ EV |
| Toning positions | 4 | ½ EV | ¼ EV |
| Regional Saturation peak | 1 | ½ EV | ¼ EV |
| Black Level endpoint | 1 | 5 J_A | 5 J_A |
| Saturation Contrast pivot | 1 | 0.05 | 0.025 |
| Regional Saturation heights | 4 | 0.05 | 0.025 |

EV is measured relative to White. Exact 18% grey and 1,000 nits are
additional choices. The normalized upper endpoint is 1. The independent
regional peak must keep the lightness axis increasing without activating
JAX's extra secant correction. This keeps White at 0.8 in both engines.

Use the nine matching chart returns in both resolutions. The model and
grid tests can also run without the private grades.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:b25-study --out buck-out/b25-study
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:b25_model_tests \
  //libraries/perceptual-grade-lut-fit:b25_grid_tests //libraries/perceptual-grade-lut-fit:b25_audit_tests \
  //libraries/perceptual-grade-lut-fit:b25_continuous_tests //libraries/perceptual-grade-lut-fit:b25_a02_tests \
  //libraries/perceptual-grade-lut-fit:b25_report_tests
```

The training split supplies the B22 pilot denominators and starting
controls. Four deterministic placements each allow 100 joint iterations.
If any of the four finishes on a search bound, widen the affected range
within the model's valid domain and rerun all four before rounding.
Their objective averages nine ratios of photographic mean squared ΔE to
the corresponding pilot, with the existing 0.008 Grade travel cost and
a soft regional curvature cost. The discrete search uses 1,024 weighted
training colors per grade, two grouped sweeps, eight retained layouts
and 30 warm iterations. The shortlist includes nearest feasible snaps,
grouped alternatives and exact photographic anchors.

Refit A02_1000, the best continuous placement and up to six rounded
layouts from four matched starts per grade for up to 200 steps on the
full supported training split. All layouts use the tracked 100-scene
profile. The fitted controls minimize penalized training loss. A02_1000
uses the same endpoint cost scale, with the display starts adapted to its
own compression controls. Reports show raw errors. Only **A02_1000**
serves as a comparison baseline. On the 256 holdout, allow increases up to 5% in
the equal-grade mean of paired relative errors and 20% for the worst
single grade. Among eligible layouts within one percentage point of
the best mean, prefer fewer fine ticks, then more photographic anchors.

Disqualify blocked or non-default Grade endpoints. Report active Output
stops separately and ignore Knee and Density while Strength is zero.
Require positive Tone secants and derivatives, valid Warp sectors, a
neutral reset and successful signed open round trips. Regional guides
must keep a single bend direction within each interval. Require shadow
half-widths of at least 0.05, highlight half-widths of at least 0.10 and
full-strength regional curvature at most 15.

`:b25-decision` has no 512-chart inputs. The independent validation and
uniform scores replay the same settings and have no influence on selection.
`summary.md` reports the comparisons. `result.json` contains settings,
paired losses, start dependence, travel, low Tone curvature and two-sided
landmark probes. `selected.json` records the winner and all nine settings.
If the first round has no passing layout, run `:b25-refined-study` once.
It searches around the two closest candidates at ⅛ EV, 2.5 J_A and
0.0125. If both rounds fail, retain B22 Original. The corresponding
`-freeze[spec]` target only exports an accepted layout.

### B25 Follow · One-control saturation experiment

`b25-follow-study` tests the exact A02 Color Follows Contrast gain on
T17's local logarithmic brightness slope. Follow runs just after Tone and
preserves signed H–K brightness. The experiment removes Shadow and
Highlight Saturation and their five landmark constants. T17 Tone and
B22 Original Output keep their existing formulas.

The first fit uses the continuous B25 landmarks. A second fit starts at
the same layout and searches the nine remaining independent positions
from four starts. Every placement start must finish in the interior.
Search bounds with room to widen trigger a repeat of all four starts.
The study reports any remaining bound and omits the unselected refit.
Each reported layout uses four fresh per-Grade starts of up to 200 steps.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:b25-follow-study --show-output
```

`summary.md` reports paired errors against A02_1000 under the tracked
100-scene weights. The independent 512 and uniform scores replay frozen
controls. `follow.html` shows the result of Follow alone for three
incoming saturation levels. Curvature reversals and slope jumps are
diagnostics for future UI work. This target has no release or rounding
effects.

### B25 unified saturation curve

`b25-saturation-study` keeps the original continuous B25 landmarks,
including those for Shadow and Highlight Saturation. It compares the
original global controls, the legacy curve with an editable pivot, and a
rational curve with Gain, Contrast, and Pivot. The rational curve has one
variant that holds signed J_A fixed and one that holds H–K brightness
fixed. Both preserve hue. The regional edit retains its original
lightness behavior and uses the active global curve in saturation-ratio
space. Tone, Warp, Toning, and B22 Output retain their formulas.

The rational variants keep B25's ±3-stop Gain range and use ±2 stops
for Contrast. The Pivot specifies where the curve crosses the uniform
Gain line. All three variants with an editable Pivot start at the
original B25 value and use the same exposure starts. The Pivot range
on the normalized saturation axis is 0.025–0.95. The rational mapping
is smooth along chroma at fixed nonzero J_A. The dependence on the
magnitude of J_A can still create a cusp across zero lightness.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:b25-saturation-study --show-output
```

The study fits both open XYZ grades with four starts of up to 200 steps
and the tracked 100-scene photo weights. It selects settings on the
256-chart training split, then scores the 256 holdout and the independent
512 chart against the refreshed A02_1000 baseline. `summary.md` gives
the scores, incoming photographic weight by saturation, and measured
control response. `saturation.html` shows the frozen curves.
`result.json` contains the full data. The study changes no
release controls, landmarks, or rounding decisions.

### B25 saturation Lift, Gamma, and Gain

`b25-lgg-study` tests three overlapping global controls on incoming
saturation. Lift sets the chroma slope at neutral, Gamma sets it at
normalized saturation 0.15, and Gain sets it at 0.45 and above. Each
control spans ±3 stops. The slopes blend linearly between those
positions. The resulting chroma curve has a continuous tangent and a
closed-form inverse. It preserves hue and signed J_A, including at the
zero-lightness rim. Shadow and Highlight Saturation retain their
existing lightness behavior and use the new curve in their own forward
and inverse mapping.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:b25-lgg-study --show-output
```

The study shares the two open XYZ grades, frozen continuous B25
landmarks, exposure starts, 100-scene training weights, and A02_1000
reference of the unified saturation study. The report compares the
256 holdout and independent 512 chart, plots the fitted curve and each
slider's response, and reports weighted overlap and remaining travel.
Blender, DCTL, and release settings are unchanged.

### A02_1000 effective saturation

`b25-effective-saturation-study` replays the A02_1000, original B25 and
B25 LGG training winners from `b25-lgg-study` on both open XYZ grades.
It uses the same tracked 100-scene weights. It introduces no new Grade
fits, landmark searches or product changes.

```sh
buck2 --isolation-dir b21 build --remote-only //libraries/perceptual-grade-lut-fit:b25-effective-saturation-study --show-output
```

Open `saturation.html` offline to compare the three A02 stages, the three
models on identical rays, or the A02 response at seven lightness levels.
The guide marks the incoming saturation that reaches the fitted Knee
after Contrast and Gain. The strips show the distribution entering A02
across all lightnesses. Select a replay to break down its error by
saturation, compression onset, lightness or hue.

`summary.md` explains the two different gain shapes, the reversal on
8547 between the 256 holdout and independent 512 chart, and the design
implications. `result.json` includes the frozen settings, input fingerprints,
sampled curves, projection knots and joint error contributions. The
corresponding Buck2 subtargets are `[plot]`, `[summary]` and `[result]`.

The study disables Contrast, Gain, compression, compression Slope, Follow
and the full global stage in separate frozen replays. A weighted isotonic
regression on the 256 training split approximates A02 output saturation
from input saturation alone. Crossing this approximation and the exact
response with fixed and native lightness separates the two effects.
The projection measures agreement with A02 saturation. It can have flat
regions and provides no bound on the best achievable perceptual error.

## B22 Original · Fixed landmark fits

Run from the repository root with the [nine graded returns](#grade-a-chart-in-another-application)
in place. The [fitter](src/b22_fit.py) reads the tracked `:current_profile`
without downloading photographs. The smoke target exercises one XYZ and
one ACES grade through independent validation with a short solver budget.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:b22-smoke --show-output
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:b22-fit --show-output
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:b22-score --show-output
```

Append a grade name for an individual result, for example
`:b22-score-ev0-2383fix[result]`. The corresponding `:b24-*` targets
use the experimental C2 model for comparison. Each run records the
model, physical controls, grade, chart, corpus and profile fingerprints.
The solver rejects a snapshot from another model.

These targets optimize each Grade at the existing [T17 landmarks](src/b16_spec.py).
They do not choose or round the landmarks. A new placement study can vary
14 shared quantities independently of each Grade's slider values. They
include three Tone destinations, four Toning positions, the Black Level
endpoint, the Saturation Contrast pivot, four regional saturation positions
and the regional peak. White stays fixed. The original B15 placement code
moves only the three Tone destinations for T17.

The 256 chart supplies training and holdout halves. Only training colors
enter the optimizer. Two 12-step unpenalized pilots start at reset and
+0.25 EV, the second with Strength 0.55 for display grades. Their best
training loss sets the scale for the 0.008 Grade travel penalty. Both
pilots seed the main optimization. Score its frozen winner on the 256
holdout and independent 512 chart without the penalty. The seven ACES
targets have individual graded Rec.709 masks. Normalize each half again
after masking. Both open XYZ targets retain signed and HDR colors.

### Photographic profile

The [corpus](b22_weights.bzl) contains 68 B21 development photographs and
32 more distinct setups from the wider surveys. Exclude all 18 reserve
photographs and related takes, the three fairground shots, the duplicate
green-screen portrait and the original 26 private photographs. There are
52 FilmLight E-Gamut frames from [SRIC](https://github.com/gralk/images)
and 48 ACES2065-1 frames from the [Academy](https://github.com/ampas/ACES_ODT_SampleFrames).
The Academy collection includes 47 frames from a graded sequence. The
profile therefore represents a mixture of camera imagery and creative
looks. The source repositories provide the images and their licensing
information. Only URLs, checksums and the derived weights live here.

Buck downloads each pinned EXR and verifies its SHA-256 before remote
processing. Transform full frames to XYZ D65 with signed values intact.
Each scene contributes 1% of each chart half, divided equally among
pixels. Mix exposures at −2, −1, 0, +1 and +2 stops with weights
10%, 20%, 40%, 20% and 10%. Deposit each color's mass at its four nearest
neighbors in signed modCAM16 UCS, weighted by inverse squared distance.
Exact hits receive the whole mass. Reduce in filename order using float64
and store float32 weights, distances, manifest, recipe and chart hashes in
one [NPZ](b22_photo_weights.npz).

| Chart | Supported colors by half | Effective samples by half | Mean nearest ΔE by half |
| --- | ---: | ---: | ---: |
| Shadow 256 | 32,091 / 32,093 | 2,543 / 2,177 | 2.789 / 2.784 |
| Validation 512 | 122,588 / 122,569 | 6,843 / 6,224 | 1.530 / 1.532 |

The NPZ SHA-256 is `63d467fe20c5488b9e6d86363c65c23fea7f89de873a3d44b82f278f3bb7a2a3`.
The verification target compares the regenerated bytes with the tracked
copy. Use `:b22-corpus` for the complete inventory and exclusions.

```sh
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:weights-b22[coverage]' --show-output
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:b22-weights-tests \
  //libraries/perceptual-grade-lut-fit:b22-weights-verify
# To refresh the tracked copy after an intentional recipe or corpus change
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:weights-b22[profile]' \
  --out libraries/perceptual-grade-lut-fit/b22_photo_weights.npz
```

### B22 Output and Density limits

The [model](src/b22_model.py) retains the 60 T17 Grade controls and
[unrounded landmarks](src/b16_spec.py). Output is forward-only. The
[shoulder](src/b22_capacity.py) uses the shared density ray and three
controls, Strength, Knee and Density. Strength zero bypasses compression.
The historical fitter and its DCTL share the same [constants](src/b22_spec.py).
The fixed curve matches the earlier Pivot design at Shape 0. The fitter
identifies it as `B22-T17-half-power-shared-ray` and rejects snapshots from
the earlier four-control model. Refit those grades before scoring them.

For input chroma `C`, absolute lightness `J`, hue `h`, Density `D` and
peak-independent cone capacity `B`, set `P = C / (C + B(h,J))`. The
boundary lies at `Jb = J × 2^(4 D (0.5 − P))`. Set `Cb = B(h,Jb)`.
For Knee `k`, leave chroma through `k Cb` unchanged. Above that threshold
let `e = C − k Cb`, `w = (1 − k) Cb` and `x = e / w`. The full-strength
result is `k Cb + w x / (1 + √x)²`. Blend from the original chroma to this
result by Strength. The shoulder joins with unit slope, retains a quarter
of the remaining span at the boundary and approaches capacity at infinity.
The implementation evaluates the retained excess as
`min(e,w) / (1 + √(min(e,w)/max(e,w)))²`. The ratio stays within [0,1]
even when the knee is very close to the boundary.

To recover position `t` from compressed chroma, interpolate the inverse of
`C(t) / (C(t) + Cb)` where `C(t) = t B(h, Jb × 2^(4 D (t − 0.5))) / (1 − t)`.
Anchor neutral, boundary and input exactly. Locate a group of eight
intervals on a fixed 64-interval grid and interpolate within that group.
Multiply signed lightness by `2^(4 D (t − P))` and retain the compressed
chroma. Positive Density darkens, negative Density brightens.

The [offline audit](src/b22_audit.py) samples the rate of change of
log capacity with log lightness at and around table knots. The ray's
log-chroma derivative is `1/(t(1−t)) + 4 D ln(2) d ln(B)/d ln(J)`.
Its smallest first term occurs at the boundary. The largest sampled
elasticity, 2.351 near AP1 blue, limits negative travel to **−0.613** at
0.001 resolution. Positive travel reaches **+1**. These are sampled
limits across AP1, Rec.2020 and Rec.709. They carry no formal guarantee.

At the limits the 8, 16 and 32 interval grids all exceed 1% relative
lightness error on knot probes. The 64-interval grid peaks at 0.890%.
Against offline bisection on 304,137 signed samples, the largest error
is 0.392% with no sign or direction errors. These measure interpolation
on the same cone table. They exclude the table's own boundary error.

The [fairground frame](#b21--blind-comparison-of-compression-designs)
remains a signed-input diagnostic. Pixel (679, 843), measured from the
top left, has XYZ D65 approximately (2.297, −0.165, 17.489) before Grade.
Its negative lightness survives compression. Bright blue lamps can still
darken even with Density zero. There is no special highlight correction.

```sh
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:b22-ray-audit[report]' --show-output
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:b22_capacity_tests \
  //libraries/perceptual-grade-lut-fit:b22_model_tests //libraries/perceptual-grade-lut-fit:b22_fit_tests
```

## B24 · Signed blue

This historical study compares B22 Original with B24 variants A, B, C
and C2. The separate `:b24_dctl` preview and [experimental JAX model](src/b24_model.py)
use C2. The private photograph is separate from the historical
Rec.2020 take and the 100-scene weighting corpus.

### Why blue can turn black

The ungraded 6024 × 4024 XYZ D65 photograph has 26,414 pixels outside AP1.
Of its 2,703 pixels with negative achromatic lightness `J_A`, 1,742 have
strictly positive X, Y and Z. All 2,703 have positive signed HK brightness.
The median is 84.4 and the most negative `J_A` is −23.52 at (864, 2797).
The B22 ray preserves the sign of `J_A`. As its absolute value approaches
zero, the estimated gamut radius vanishes. Even at zero Density the
display can lose the blue almost entirely.

For `b = √(66 C)` and `M = hypot(J_A, b)`, signed HK brightness is
`H = M` on the positive branch and `H = 2b − M` on the negative branch.
B24 uses H for the shared Density ray and retains B22's half-power shoulder.
At the new chroma and brightness, `u = H′ − √(66 C′)` determines the
achromatic component through `J_A′ = sign(u) √(|u| (|u| + 2 √(66 C′)))`.
Compression can therefore cross zero. Capacity is zero for nonpositive H.

### What the comparison showed

| Design | Treatment of signed color | Result in the eyes |
|---|---|---|
| A | Hold the original appearance hue and H at Density 0 | Bright cyan highlights |
| B | Turn toward the positive RGB hue as achromatic lightness collapses | Excessively bright blue |
| C | Also limit H toward the positive RGB reference | Cyan speckles in neighboring pixels |
| **C2** | Separate the positive signal from the signed residual before calculating H and hue | Continuous dark blue detail |

B and C multiply Strength by a smoothstep that reaches one at `J_A ≤ 0`
and zero at half the positive reference's `J_A`. The color shift can start
before this protection engages. The affected pixels have median appearance
hue 201° versus 264° for the positive AP1 reference.

For a mixed-sign post-Grade RGB color `r`, C2 computes
`HK_compress(max(r, 0), Strength, Knee, Density) + (1 − Strength) min(r, 0)`
in the selected gamut. At Density 0, the shoulder preserves H of the
positive signal. At Strength 1, variation confined to negative channels
is lost. All-nonpositive colors fade toward their nonpositive peak gray.
Clip Negative remains a final, independent operation.

With Forward AP1, Strength 1, Knee 0.65, Density 0 and clipping off, the
following counts cover negative-`J_A` pixels with a bypass sRGB peak of
at least 32/255. A dropout has every resulting channel below 16/255.

| Region | B22 → C2 under ACES 2.0 | B22 → C2 under OpenDRT 1.1.0 |
|---|---:|---:|
| Eyes | 1,426 → 0 | 2,698 → 0 |
| Wing | 5 → 0 | 5 → 0 |
| Fairground lamps | 92 → 0 | 55 → 0 |

The tradeoff is excessive brightness in the darkest blues. At zero Density
all qualifying eye pixels more than doubled in linear display luminance.
At +0.35 the counts fell to 968 under ACES and 733 under OpenDRT, with
zero dropouts. These are two diagnostic frames, with display-specific
measurements and no blind preference scores.

### Capacity and reproduction

The [offline generator](src/b24_cone.py) measures the first RGB zero at
fixed H and hue. It stores 33 rows of three primary angles and 96 scaled
slopes for each gamut (39,204 bytes total). For the neutral response
`r(H)` the slope is `s = (J_A/H) r(H)/C`. With `t = 33 r(H)/H²`, the
runtime radius is `0.99998 r(H)/(hypot(s,t)+t)`. This uses the positive
root of the HK equation and requires no iterative pixel solver or peak cap.

The audit found no overestimates across 411,657 random, grid and primary
probes. Maximum underestimation was 1.44%. Sampled Density limits are
−0.626 to +1, with worst 64-interval HK interpolation error 0.936% on
the knot probes. Against a separate float64 inversion using the same
table, C2's worst sampled normalized XYZ difference was 0.286%.
The sampled limits are empirical.

Both the C2 preview and the [JAX implementation](src/b24_capacity.py)
use the original float32 HK table and the same 64-interval Density ray.
The Resolve implementation compensates for cancellation in the XYZ to RGB
matrix product near negative primaries. This prevents a rounding residual
from masquerading as the only positive channel during the split.

The optional image targets require the local, ignored file
`photos/xyz-d65/_DSC3252_XYZ_D65_saturated_blue.exr` with linear XYZ D65
in its float32 R, G and B channels. The study uses the existing pinned
B21 fairground scene. Run the following from the repository root.

```sh
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:b24-cone-table[report]' --show-output
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:{b24-study-tests,b24_model_tests} \
  //libraries/perceptual-grade-lut-fit/dctl/tests:{numerical,b24,b24_a,b24_b,b24_c}
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:b24-study --out buck-out/b24-study
```

Open `preview-ACES.png` or `preview-OpenDRT.png` first. The sheets compare
six settings. The `native/` subdirectory contains unscaled crops and
`frames/` contains complete frames reduced after display rendering.
`summary.md` and `metrics.json` record the comparison and pixel traces.
Use `:b24-crops` to omit the full frames. The DCTL build and test targets
work without the private EXR.

The optional C2 Warp probe changes only Cyan Hue on the blue photograph. It
compares the signed chart before Output, positive AP1 after the split and
display luminance with compression bypassed or enabled. Rotating a signed
color at fixed chart lightness can change the amount of positive RGB.
C2 at zero Density preserves the brightness of that positive signal
after Warp, so it can carry the change into the rendered result.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:b24-warp-probe --out buck-out/b24-warp-probe
```

## B23 · Blind review of shoulder Softness

This experiment asks which photographs benefit from changing Softness
and whether the preference survives adjusting B22 Strength and Knee.
The [study host](b23_grade/) uses the archived B22 Pivot DCTL, including
its shared density ray. Only the shoulder changes. The private
`:b23_reference` build preserves the source digest used by both score
sheets. The current release fixes the shoulder at the reference curve.

Above Knee `k`, let `x = (C/Cb − k)/(1 − k)`. Softness `q` sets
`p = −ln(2)/ln(1 − q)`. The [power shoulder](b23_grade/softness.h) retains
`f(x) = x/(1 + x^p)^(1/p)` of the span above Knee. At the incoming boundary
`f(1) = 1 − q`. After blending at Strength `S`, boundary headroom is
`S(1 − k)q`. Full Strength approaches the boundary for arbitrarily large
chroma. Partial Strength preserves some excess chroma.

### Round 1

Use the same 100 undistorted full frames as the B22 photographic profile,
with no exposure or saturation boosts. Render each in Rec.709 with Khronos
PBR Neutral and AgX, and AP1 with ACES 2.0 SDR and OpenDRT v1.1.0 Standard.
Use the reset Grade, Strength 0.72, Knee 0.55, Density 0, clipping and overlay
off. Compare firm (0.30) and soft (0.875) separately against 0.75, which
runs the original B22 Shape 0 code. These steps are unequal in size.

The [selection](src/b23_pack.py) reserves one random frame per view
independently of visibility. It assigns five more distinct photographs to
each view, prioritizing a visible comparison, then two, with preference for
new photographs. The B21 screen measures decoded sRGB JPEGs in 4 × 4 blocks.
An OKLab distance of at least 0.025 must cover 0.5% of the frame or half
of a 64 × 64 region. This screen selects examples and never awards votes.

Of 800 comparisons, 60 passed across 18 photographs. After reservation,
17 qualifying photographs remained. To retain 24 photographs and six per
view, three slots use the closest below-threshold cases. Keep both pairs
per scene, 24 positions apart. **25 of 48 pairs** pass individually.
Only one selected photo comes from the 32 additions to B21. These results
describe an enriched sample, with four unfiltered scenes for comparison.

Run from the repository root. Both archives contain the offline site,
full-frame sRGB JPEGs, instructions, blank score sheet and separate reveal
key. Extraction is verified during packaging.

```sh
study=//libraries/perceptual-grade-lut-fit
buck2 build --remote-only "${study}:b23-inventory[summary]" --show-output
buck2 build --remote-only "${study}:b23-archive[tar-zst]" --out buck-out/perceptual-grade-b23-round-001.tar.zst
buck2 build --remote-only "${study}:b23-archive[zip]" --out buck-out/perceptual-grade-b23-round-001.zip
buck2 test --remote-only "${study}:b23-tests"
```

Extract either archive and open `index.html` on a color-managed SDR screen.
Use **1**, **2** and **3** to view A, B or both. Use **A** or **B** for a
preference, **S** if they look identical, **T** for a visible difference
with no preference and **N** if both are unacceptable. Enter notes before
choosing. Use arrow keys to revisit pairs. Keep the reveal key closed
through both rounds. Export JSON and save it under
`libraries/perceptual-grade-lut-fit/scores/B23-round-001-scores.json`.

### Round 2

The score sheet enables follow-up targets. Each preference for an alternative
triggers a fresh blind repeat and a comparison against a B22 Shape 0 match
for the same photograph and view. If both alternatives won, include their
direct comparison too. Preserve subtle and identical matches. If there were
no alternative wins, the report is complete without another review.

```sh
buck2 build --remote-only "${study}:b23-report[analysis]" --show-output
buck2 build --remote-only "${study}:b23-round-002-archive[tar-zst]" --out buck-out/perceptual-grade-b23-round-002.tar.zst
buck2 test --remote-only "${study}:b23-round-002-browser-tests"
```

The [offline matcher](src/b23_match.py) searches bounded Strength and Knee
on changed and unchanged pixels with population weights. It refines and
checks the result on the full frame using mean squared OKLab distance
after the display transform and before JPEG encoding. The starting controls
remain eligible. This estimates the closest match and records residuals and
slider limits without guaranteeing a global optimum.

Save `B23-round-002-scores.json` beside the first sheet and rebuild
`:b23-report[analysis]`. For each scene, check the initial, repeated and
matched judgments separately. A confirmed alternative wins all three.
Consistent wins in one direction suggest reconsidering the default.
Different confirmed preferences across photographs in comparable views
support independent control. Check direct votes when both alternatives win.

### B23 results

The [first review](scores/B23-round-001-scores.json) yielded 16 preferences
for an alternative on 14 of 24 photographs. The [second review](scores/B23-round-002-scores.json)
repeated those 16 comparisons, tested 16 B22 matches and compared firm
directly with soft on the two photographs where both had won.

| Shoulder | First comparison against B22 | Blind repeat of initial wins | Against retuned B22 |
| --- | --- | --- | --- |
| Firm (0.30) | 11 firm, 10 B22, 3 Same | 7 firm, 3 B22, 1 Same | 11 Same |
| Soft (0.875) | 5 soft, 9 B22, 10 Same | 4 soft, 1 B22 | 4 Same, 1 Neither |

**Every repeatable preference scored Same against its B22 match.**
The following 11 photographs each had one repeatable preference. The
last two columns give the B22 settings that reproduced it for this viewer.
All comparisons started at Strength 0.72 and Knee 0.55. Shape and Density
stayed at zero for the B22 matches. Values below are rounded for reading.

| Photograph | View | Preferred shoulder | Round 2 repeat / match | Strength | Knee |
| --- | --- | --- | --- | ---: | ---: |
| Orange flight suits, ACES 0011 | Khronos | Soft | 009 / 033 | 0.799 | 0.527 |
| Neon street, ACES 0033 | OpenDRT | Soft | 015 / 031 | 0.799 | 0.527 |
| Grass and flowers, ACES 0035 | AgX | Soft | 032 / 016 | 0.767 | 0.515 |
| Dark workshop, SRIC gamut mapping 01003 | AgX | Soft | 008 / 024 | 0.745 | 0.510 |
| Blue-screen portrait, ACES 0058 | ACES | Firm | 007 / 023 | 0.719 | 0.923 |
| Fireplace, ACES 0077 | ACES | Firm | 006 / 022 | 0.658 | 0.793 |
| Glass reflections, SRIC ARRI 01009 | Khronos | Firm | 003 / 019 | 0.695 | 0.810 |
| Festival lasers, SRIC HDM 01005 | Khronos | Firm | 026 / 034 | 0.688 | 0.839 |
| Blue-lit bar, SRIC gamut mapping 01012 | AgX | Firm | 030 / 014 | 0.685 | 0.813 |
| Magenta monitor, SRIC gamut mapping 01016 | ACES | Firm | 011 / 027 | 0.717 | 0.878 |
| Red and blue portrait, SRIC gamut mapping 01018 | OpenDRT | Firm | 021 / 005 | 0.400 | 0.695 |

The direct choices went in opposite directions under the same Khronos
view. In 001 the reviewer preferred soft on the orange flight suits,
describing firm as artificially colorful. The same criticism applied to
firm in Round 1 pair 045 on ACES 0023. In Round 2 the three comments about
deep blue all concerned the festival lasers. Firm beat soft in 010 and
the original B22 settings in 026. The reviewer rejected both soft and its
B22 match in 018, then rated firm and its B22 match Same in 034.

Across all 16 fits, firm always raised Knee and lowered Strength. Soft
did the reverse. No slider reached a limit. The median reduction in
full-frame mean squared OKLab distance was 98.96%. The study supports
keeping the B22 reset shoulder and adjusting Strength and Knee per scene.
It found no additional preferred look from independent Softness. This
single-reviewer study used a selected SDR sample, one initial Strength
and Knee pair, and zero Density. It leaves the usefulness of nonzero
Pivot Shape and the ergonomics of a linked adjustment open.

## Evaluate the reference grade

The [PG 0.1.4 evaluator](src/pg014_reference.py) defines numerical behavior
for Blender and the standard DCTL. It calls the same float64 grading functions as
the fitter and requires no chart, photographs or optimizer run.
The Blender tests use the `:pg014-fixtures[json]` target.
The [physical specification](src/pg014_spec.py) owns the control names, defaults,
ranges and fixed landmarks. Use `parameters` and `slider_values` to translate
between physical settings and the fitter's internal vector.

Depend on `//libraries/perceptual-grade-lut-fit:pg014_reference` and set
`JAX_ENABLE_X64=1` before importing JAX. Inputs and outputs are finite
arrays of shape `(..., 3)`. The open grade preserves signed scene-linear
colors with reference white at 203 nits.

```python
from color_tools.perceptual_grade_lut_fit import pg014_reference as grade

settings = grade.Settings(toe_lift_ev=.5, input_highlights_ev=1., white_contrast=.5, toning_white_b=.25)
forward = grade.evaluate_xyz([[.2, .18, .15]], settings)
recovered = grade.evaluate_xyz(forward, settings, inverse=True)
```

- `evaluate_xyz` takes XYZ D65. `evaluate_ap1` takes ACEScg. `evaluate_rgb`
  also accepts `space="Linear Rec.709"` or `"Linear Rec.2020"`.
- `evaluate_stage` takes XYZ D65 for `linear` and `output`. It takes open
  signed `(J, M cos h, M sin h)` triples for `hue_density`, `tone`, `regional_saturation`,
  `black`, `toning`, `saturation` and `exposure`, in that order.
- `evaluate_stack(values, grades, directions)` takes a list of settings and
  optional per-entry `"forward"` or `"inverse"` directions. Inverting the
  stack reverses the order and flips each direction. Forward stacks apply
  an optional `output` mapping once independently of each entry’s controls.
  An empty stack passes pixels through unchanged or runs just Output when
  a destination gamut is selected.
- Omit `gamut` for an open grade. A final `"ap1"`, `"rec709"` or
  `"rec2020"` shoulder is forward-only. It preserves the input encoding.
  Set `clip_negative=True` to floor negative RGB after compression. Invalid
  settings, nonfinite inputs and singular Linear inverses raise errors.

The `:evaluate` binary reads one JSON object on stdin. It accepts `values`,
`controls`, `inverse`, `space` (default `"XYZ D65"`) and `gamut`. Supply
`grades`, optional `directions` and a separate `output` mapping for a stack,
or `stage` for an isolated operation. This request returns graded `values`
and model ID `PG 0.1.4`.
A malformed request returns a JSON error on stderr and exits with code 2.

```json
{"values":[[0.2,0.18,0.15]],"controls":{"exposure":-1.0}}
```

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:evaluate
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:pg014-fixtures[json]'
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:pg014_reference_tests
```

For PG 0.1 use `:pg01_evaluate`, `:pg01_reference` and `:pg01_fixtures[json]`.
The LUT Editor keeps the [A02_1000 evaluator](src/a02_reference.py).
Use `:a02_evaluate`, `:a02_reference` and `:a02_fixtures[json]` for archived
A02 settings and probes.

The generated synthetic probes include mixed grades, isolated edits,
hue seams, signed and HDR colors, a reachable inverse and all three gamut
limits. Product parity on these public probes is separate from the
[nine-look numerical verdict](#numerical-soundness). The `src/history`
helpers only support older research comparisons.

The [Lean proofs](proofs/PerceptualGrade/Grade.lean) show that every
reachable open Grade or Stack target has a unique inverse under the stated
parameter and domain conditions. They cover real arithmetic. The native
products use independent implementations, so their floating-point results
are measured against the evaluator. The extension's `:pg01_proof` CI target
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
| `xyz` | Scene-linear XYZ D65, including signed and above-one values | Open Grade |
| `aces` | Display-linear XYZ D65 with white Y = 1 | Grade with AP1 Output, then OpenDRT v1.1.0 Standard for PG 0.1.3 and PG 0.1.4 |

The `aces` key comes from the earlier ACES 2.0 SDR 100-nit Rec.709
BT.1886 view. The display chart format is the same for both views.

For display looks, decode normalized BT.1886 codes into linear light before
converting linear Rec.709 to XYZ D65. The nine-look studies retain display
pixels only where all three graded linear Rec.709 channels lie in [0, 1].
Signed and HDR source colors remain eligible in both modes.

Use a single-part EXR with lossless FLOAT RGB where possible. HALF also
works with less precision. Optional alpha is ignored. Both windows must
match the source, all RGB values must be finite and every channel must
cover the full image. Stripped color tags are accepted. Conflicting tags
produce a warning and never trigger conversion.

The [current objective](#fit-the-standard-model) averages three normalized
metrics. Earlier studies used mean squared Euclidean ΔE in modCAM16 UCS
J′a′b′ alone. Both modes use D65 with a 203-nit reference, full adaptation, dark surround,
L_A = 20.3 and Y_b = 10. Lightness is compressed as
`J′ = 1.7 J_A / (1 + 0.007 |J_A|)` and chroma as
`C′ = (2.4 / 0.098) log1p(0.098 C)`, preserving hue.

The original four-look study uses a different 256 chart. Generate
`//libraries/grading-image-study:appearance_space_volume_256[image]`
and put those returns directly in `grades/`. Its sample locations differ
from the shadow chart even though their dimensions match.

### Historical chart photo weights

The tracked `chart_photo_weights.npz` uses all 26 linear Rec.2020 D65 photographs. Each image has equal mass, divided equally among pixels. Exposures at −2, −1, 0, +1 and +2 stops get 10%, 20%, 40%, 20% and 10%. Each exposed color contributes to the four nearest source colors by inverse squared signed modCAM16 UCS distance, separately in each half. Exact hits get the entire mass. Both modes share this distribution. Unvisited colors have zero weight. A missing profile or chart fingerprint mismatch fails the fit.

The original profile reaches 25,663 fitting and 25,633 holdout pixels. Mass concentrates on a small subset. Effective sample counts, computed as `1 / sum(w²)` for normalized weights, are 50.0 and 36.2 respectively. The mean distances from exposed photos to the nearest chart colors are 8.16 and 6.43 ΔE. These measure source coverage, independent of any grading result.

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

The historical model `A02_FINAL = A02_1000` fixes the Tone peak and Toning Highlights to the same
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
gate therefore fails. `A02_1000` was the selected standard for this study.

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

## B01 · Integrated Tone

B01 is an experiment in this fitter. The product standard stays at
`A02_1000`. B01 keeps the same processing order, physical sliders and
signed AP1 scoring. Remap Fit occupies the former ±4 Tangent coordinate.
Shadows, Midtones and White guide the mapping. Only black and Highlights
must land exactly on their destinations.

Let `x` and `y` be input and output H–K brightness, and `e = d log y / d log x`.
The signed Color Follows Contrast response is `s = (e² − 1) / (e² + 1)`.
Each stop of Follow multiplies the saturation ratio by `2^s` before later
Appearance controls. B01 projects the integrated logistic reference onto
a bounded quadratic spline in output brightness. Adjacent intervals share
value and slope. Within each nominal interval the second derivative is
constant, so the response can bow in either direction without an inflection.
Shadow Contrast moves the first two free coefficients. A cubic shoulder
after Highlights returns the response to zero for the linear tail.

The forward and inverse curves come from integrating
`d log(x/y) / d log y = sqrt((1−s)/(1+s)) − 1` from the Highlights pair.
One preparation produces both directions of a 4,096-cell Hermite table.
Training accumulates derivatives across pixel blocks, then differentiates
the shared preparation once per control vector. The FP64 checks compare
the table derivative with the signed response, and test reversibility at
the same 2 × 10⁻⁸ tolerance as A02. Display Output has only forward checks.

### Continuous study

* **A02-1000** supplies 18 matched training denominators and the starting
  controls for placement. The calibration step verifies each loss on the
  current 256 training split. The report checks both weightings on all
  three splits against the archive.
* **B01-Fixed** refits the integrated curve at the A02-1000 landmarks.
* **B01-Continuous** fits ten shared constants independently. The three
  Tone positions and four Toning positions have separate ordered domains.
  The Black Level fade endpoint, Chroma Compression shadow transition and
  Saturation Contrast pivot are also free. White is 203 nits. Maximum
  Black Level is the fade endpoint times `1 − sqrt(0.1)`.

Each of two open XYZ grades and seven ACES display grades contributes
separate photo and uniform fits. The objective averages the 18 ratios of
training modCAM16 UCS ΔE² to the matching A02 loss. Eight joint solves
run up to 350 steps apiece. The two best continue for up to 2,400 steps,
with one further refinement if an expandable limit is reached. Selection
uses training loss alone. The output preserves native FP64 values without
grid selection. Check the stopping reasons, limits and agreement of the
two finalists before interpreting the precision of a fitted value.

Both frozen B01 layouts receive independent 64-start, 1,500-step fits
for all 18 cases. Only then does the report score the held-out 256 pixels
and the independent 512 chart. The main relative metric averages the
within-fit percentage changes. Raw mean ΔE² gives more influence to cases
with large errors. The numerical verdict is separate from both metrics.

### Continuous results against A02_1000

Both B01 layouts passed the numerical checks on all 18 winners. A02
reproduced its existing failure on uniform open Fuji 8547. The table
gives mean matched changes and absolute mean modCAM16 UCS ΔE².

| Layout | Training | Holdout | Validation | Holdout ΔE² | Validation ΔE² |
|---|---:|---:|---:|---:|---:|
| A02-1000 | baseline | baseline | baseline | 11.528376 | 87.016416 |
| B01-Fixed | +8.146% | +7.881% | +3.798% | 12.249499 | 81.342980 |
| B01-Continuous | +4.060% | +4.054% | +2.334% | 11.639037 | 78.738106 |

Independent placement improved B01's own matched holdout and validation
scores by 2.948% and 0.787%. Compared with A02, 8 of 18 holdout cases
and 7 of 18 validation cases improved. The photo-weighted open Fuji 8547
fit had the largest increase in error on both charts, at +40.722% and
+31.214%. Uniform validation on the two open grades improved by 14.697%
and 18.333%. Those grades have large absolute losses, which explains why
the mean raw validation error fell even as matched error rose.

Seed 7 had the lowest mean training ratio after widening the Highlights
range. Both refined solutions converged. The following table records the
selected FP64 values. All positions use Jₐ except the saturation pivot.

| Independent constant | Native value | EV from 203 nits |
|---|---:|---:|
| Tone Shadows | 2.0164263175398274 | −14.3091921069599 |
| Tone Midtones | 53.13195259646328 | −2.348131196302342 |
| Tone Highlights | 127.60401504860299 | +0.9151317315424522 |
| Toning Shadows | 11.441734952798996 | −7.978384472066724 |
| Toning Low Midtones | 36.98126168409944 | −3.6828400609591996 |
| Toning Midtones | 54.151667114785425 | −2.277940539981072 |
| Toning Highlights | 132.25348527556204 | +1.050136894587864 |
| Black fade endpoint | 63.945638662063274 | |
| Chroma Compression transition | 89.53928942427902 | |
| Saturation Contrast pivot | 0.49198586553193663 | |

The resulting lift cap is 43.72425220143906 Jₐ. The two finalists differed
by 0.021 EV at Tone Highlights and 0.754 EV at Tone Shadows. The winning
Shadows position reached the physical 0.01-nit lower limit. This leaves
no downward travel at neutral reset. Shadow Contrast reached its +2 limit
in 8 of the 18 continuous fits. These constraints merit review before
choosing a rounded layout.

### Reproduce B01

With the archived A02 winners from [the validation run](#reproduce-the-validation),
the two sets of nine chart returns and both photo profiles, run

```sh
buck2 --isolation-dir balance build --remote-only -c lut_fit.a02_frozen_1000=true \
  //libraries/perceptual-grade-lut-fit:b01-study \
  --out libraries/perceptual-grade-lut-fit/results/control-study/b01-study
buck2 --isolation-dir balance test --remote-only \
  //libraries/perceptual-grade-lut-fit:{b01_tone_tests,b01_loss_tests,b01_fit_tests,b01_report_tests}
```

Omit the A02 flag to generate a fresh baseline. Open `index.html` offline
to compare the winning curves and Toning weights. The same directory
contains `summary.md` and `report.json`. The latter includes per-start
results, selected settings, placement history and all numerical checks.
For the preliminary training results alone, build `:b01-placement-report`.
It reports the exact selected layout, available slider travel and joint
training scores without running either 64-start study.

To retain a study for replay, build the following targets with the same
configuration. Use `--out` to save each under
`libraries/perceptual-grade-lut-fit/results/control-study/b01-trials/`.

| Target | Relative output |
|---|---|
| `:b01-selection[result]` | `selection.json` |
| `:b01-fixed` | `fixed/` |
| `:b01-continuous` | `continuous/` |

Add `-c lut_fit.b01_frozen=placement` to use just the archived selection,
or `-c lut_fit.b01_frozen=true` to replay all three artifacts.
The `:b01_browser_tests` test uses the same flags and exercises
the published report offline in Chromium.

## B02 · Exact Tone and color controls

This exploration keeps 203-nit White fixed and makes the three movable
Tone inputs pass through their destinations. Shadow Contrast remains an
independent slope multiplier. Each design uses at most eight Tone and
color controls, excluding Black Level and the existing Appearance controls.
The ten B01 shared constants remain independent and continuous throughout.

| Tone | Interpolation | Controls in addition to the three inputs |
|---|---|---|
| T1 | A02 rational quadratic | Shadow Contrast and global Tangent |
| T2 | Rational quadratic | Shadow Contrast |
| T3 | Rational quadratic | Shadow and Midtone Contrast |
| T4 | Rational quadratic | Shadow, Midtone and White Contrast |
| T5 | Integrated C² | Shadow and Midtone Contrast |
| T6 | Integrated C² | Shadow, Midtone and White Contrast |
| T7 | Parametric cubic Bézier | Shadow and Midtone Contrast |
| T8 | Integrated C² | Shadow Contrast and lower and upper bends |

For T2–T8, a contrast control scales the harmonic mean of adjacent
secants by 2 raised to the slider value. T8 adds one intermediate point
in each of the Shadows–Midtones and White–Highlights intervals. A bend
changes the fraction of the rise attained at the midpoint of the run.
All these controls span ±3 stops. T1 keeps A02's ±2 Shadow Contrast and
±4 Tangent. The integrated curves join positive endpoint derivatives
to a positive middle derivative with cubic smoothsteps. Solving for
the middle derivative makes the integral equal the exact required rise.
Only Tone may need a numerical inverse, in families T5 through T8.

### Color in Appearance Distribution

Let `q` be compressed saturation and `v` the plotted H–K lightness.
The color operation is `D(q) = q + d(v) q (1 − q)`. The coefficient stays
within ±0.9, so the derivative is at least 0.1. Its inverse is the
increasing quadratic root. At the center guide, +0.1 moves saturation
right by 2.5 percentage points when the incoming value is 0.5. The
operation preserves hue and H–K lightness along signed rays.

| Color | Low, middle and high coefficients |
|---|---|
| C0 | All zero |
| C1 | Contrast link, `k (e² − 1)/(e² + 1)` with `e = x T′(x)/T(x)` at each Tone anchor |
| C2 | Brightness link, `k (T(x) − x)/(T(x) + x)` at each Tone anchor |
| C3 | Midtone Color, `(0, k, 0)` |
| C4 | Color balance, `(−k, 0, k)` |
| C5 | Shadow and Highlight Color, `(s, 0, h)` |
| C6 | Independent Shadow, Midtone and Highlight Color, `(s, m, h)` |

The three coefficients give the response at black, Midtones and
Highlights. Joined quadratic ramps switch curvature at Shadows and White.
Each interval therefore has one curvature sign, no reversal and no
overshoot. The response is flat beyond the endpoints. For extreme peaks
where the usual 80%-White axis would fold or nearly flatten, the axis blends
toward a straight line just enough to retain 1% of its mean slope.

Late color acts after Saturation and before Chroma Compression. Early
color acts just after Tone. It applies the combined Saturation Contrast
and Saturation transform F, then D, then F⁻¹. This makes the isolated
guides agree in both orders. Intervening Grade operations can still
produce different results on real colors. The offline demo includes
a sample probe for this difference.

### Search and selection

Of 98 designs, each starts from both A02-1000 and B01-Continuous.
For each start, jointly optimize the shared positions and 18 independent
sets of grade controls for up to 100 steps using 2,048 deterministic
samples per training distribution. Rescore both on all training pixels,
then refine the better one for up to 100 full-data steps. A training-only
selection keeps the overall leader, all eight Tone families, C0 and at
least one early/late pair per nonzero color law.

Refit the 16 selected layouts and both references from scratch under
the same budget of four local and four wide starts, capped at 250 steps.
Exact reset competes in every case. Report mean within-fit ΔE² ratios
over the nine grades and both weightings. The four-start comparison keeps
starts 0, 1, 4 and 5. Each omission test also reselects both the candidate
and reference by training loss before scoring on holdout.

The signed open round trip and reversible stages must stay within
2 × 10⁻⁸ normalized error. Display Output has forward checks only.
Within 5% of the best passing holdout ratio, favor control predictability,
then fewer controls and then lower holdout error. Predictability averages
direction agreement, consistency with a small edit, locality, independence
and the fraction of responsive controls. Neutral and fitted states have
equal weight. Travel and bound hits are diagnostics. Validation on the
independent 512 chart has no role in selection.

The scores describe each panel separately. To measure what happens
between panels, the report also shows the largest horizontal movement
of an isolated guide at fixed plotted lightness when a fitted Tone input
or slope moves by up to a quarter stop. The probe in `index.html` shows
the additional effect of changing an individual pixel's lightness.

### B02 continuous results

The control comparison favors **T4 with early C4**. Its three exact inputs
and three independent slopes replace the global Tangent. The seventh
control, Color Balance, adds saturation toward the highlights as it
removes saturation toward the shadows. Negative values reverse the
effect. The midtone response stays fixed. At a given plotted lightness,
the isolated guides stay in place during Tone edits. The largest guide
movements from the same edits in A02 and B01 were 7.203 and 11.955
percentage points. All 288 B02 guide checks passed.

The percentages below average matched changes in modCAM16 UCS ΔE²
against the fresh eight-start A02-1000 reference. Positive values
mean larger errors. Predictability is the within-panel score above.

| Model | Holdout | Independent 512 | Predictability | Passed fits |
|---|---:|---:|---:|---:|
| A02-1000 | baseline | baseline | 0.8276 | 18/18 |
| B01-Continuous | +6.847% | +5.863% | 0.7032 | 18/18 |
| T4 C4 early | +6.127% | +4.314% | 0.9264 | 18/18 |
| T4 C5 early | +2.429% | +6.731% | 0.9083 | 18/18 |
| T3 C6 early | +1.409% | +0.164% | 0.8802 | 17/18 |

Early color won all 45 paired training placements and all six matched
holdout comparisons. It won three of those six on independent validation.
T4 with separate Shadow and Highlight Color (C5) had the best passing
holdout ratio. Its validation error rose 94.190% for uniform direct 2383.
The single Balance control (C4) improved 13 of 18 validation cases, but
the photo-weighted Fuji 8547 with 2383 at EV 0 regressed by 56.542%.
Fifteen C4 fits used negative balance and six reached the lower limit.
Omitting one start at a time moved C4's relative holdout error between
+4.623% and +8.195%. All 98 placements hit the cap. These short runs
support comparing control designs but leave the optimum uncertain.

Nine of the 16 candidates passed all numerical checks. The seven failed
fits were uniformly weighted Fuji 8547 cases. Five exceeded the error
threshold in Hue and Density and two failed only the complete round trip.
The early T3 C6 open Fuji fit had a minimum hue interval ratio of
1.959 × 10⁻⁸ and an AP1 round-trip error of 1.171 × 10⁻⁵. Its Tone
and color stage errors were both below 10⁻¹⁴. The ranking keeps the
original tolerance and excludes the failed designs.

The following values are the continuous T4 C4 early placement. Neutral
landmarks use Jₐ. The last row is the compressed saturation coordinate.

| Independent constant | Native value | EV from 203 nits |
|---|---:|---:|
| Tone Shadows | 6.4943872534872895 | −10.045327537008594 |
| Tone Midtones | 57.94409826403822 | −2.027851031489622 |
| Tone Highlights | 182.53736911898974 | +2.275098681473995 |
| Toning Shadows | 14.220646133548717 | −7.184059902573045 |
| Toning Low Midtones | 38.81348171615262 | −3.5050445300207214 |
| Toning Midtones | 57.98719670629017 | −2.025102566402955 |
| Toning Highlights | 128.36386665352026 | +0.9375156740860332 |
| Black fade endpoint | 59.28152214474972 | |
| Chroma Compression transition | 80.83887835886084 | |
| Saturation Contrast pivot | 0.4550195450123495 | |

### Reproduce B02

With the archived [B01 inputs](#reproduce-b01), use the following
commands to preserve each expensive phase independently. For a fresh
end-to-end study, build `:b02-study` without the `b02_frozen` flag.
Omit the two reference flags as well to regenerate the older fits.

```bash
product=libraries/perceptual-grade-lut-fit
out=$product/results/control-study/b02
refs=(-c lut_fit.a02_frozen_1000=true -c lut_fit.b01_frozen=true)
buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
  "//$product:b02-placements" --out "$out/placements"
buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
  -c lut_fit.b02_frozen=placements "//$product:b02-placement-report[summary]" --out "$out/placement.md"
buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
  -c lut_fit.b02_frozen=placements "//$product:b02-trials" --out "$out/trials"
buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
  -c lut_fit.b02_frozen=trials "//$product:b02-replay" --out "$out/replay"
buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
  -c lut_fit.b02_frozen=replay "//$product:b02-study" --out "$out/study"
buck2 --isolation-dir balance test --remote-only "${refs[@]}" \
  -c lut_fit.b02_frozen=replay "//$product:b02_browser_tests"
buck2 --isolation-dir balance test --remote-only \
  "//$product:"{b02_tone_tests,b02_color_tests,b02_search_tests,b02_report_tests,b02_browser_fixture_tests}
```

The report directory contains `summary.md`, full-precision `report.json`
and a self-contained `index.html`. The browser recomputes plotted curves
and the sample probe after each edit. Its error tables always refer to
the frozen fits. The complete study browser test checks the interactive
curves against FP64 replay across all finalists, grades and weightings.


## B03 · Independent saturation landmarks

B03 asks where local saturation adjustments should act when their support
can move freely of both Tone and Toning. It keeps the early stage order
that won the 45 paired B02 placements. Six Tone families compete with
four saturation profiles. All 24 combinations reach per-grade fitting.

| Tone | Contrast controls in addition to the three input anchors | Interpolation |
|---|---|---|
| T1 | Shadow Contrast and global Tangent | A02 rational quadratic |
| T3 | Shadow and Midtone Contrast | Rational quadratic |
| T4 | Shadow, Midtone and White Contrast | Rational quadratic |
| T5 | Shadow and Midtone Contrast | Integrated C² |
| T9 | Shadow and Midtone Contrast | Rational quadratic with weighted slopes |
| T10 | Shadow, Midtone and White Contrast | Rational quadratic with weighted slopes |

For T9 and T10, let `a, b` be the adjacent input interval widths and
`p, q` their secant slopes, both in left-to-right order. The default
interior derivative is the PCHIP weighted harmonic mean
`3(a+b) / ((a+2b)/p + (2a+b)/q)`. A local contrast adjustment in stops
multiplies that slope by a positive power of two. The terminal secants
still set the linear tails. Only T5 uses numerical inversion.

| Saturation | Controls | Ramp | Continuity |
|---|---|---|---|
| C5 | Shadow and Highlight | Quadratic | C¹ |
| C6 | Shadow, Midtone and Highlight | Quadratic | C¹ |
| C7 | Shadow and Highlight | Integrated smoothstep | C² |
| C8 | Shadow, Midtone and Highlight | Integrated smoothstep | C² |

The shared fit has 15 coordinates. In addition to the ten B02 constants,
it places five ordered heights on the normalized Appearance Distribution
axis. Each neighboring pair has a minimum separation of 0.01. The first,
third and fifth heights carry coefficients for Shadows, Midtones and
Highlights. C5 and C7 keep the middle coefficient at zero. The second
and fourth heights locate the two bends. These five constants do not
add sliders. Flat extensions preserve the outer coefficients.

On consecutive heights `a < b < c`, blend from one coefficient to the
next using the following fraction at plot height `v` inside the transition.

```text
v < b     (b-a)/(c-a) G((v-a)/(b-a))
v ≥ b   1-(c-b)/(c-a) G((c-v)/(c-b))
```

For C5 and C6, `G(t) = t²`. For C7 and C8, `G(t) = 2t³ − t⁴`, twice the
integral of smoothstep. Both reach slope `2/(c-a)` at the bend and zero
slope at the outer endpoints. The smooth version has second derivative
`12t(1-t)` in its local coordinate, zero at both ends. Each half has
one curvature sign. With interpolated coefficient `d`, the guide moves
from `u` to `u + d u(1-u)`. The coefficient limit of ±0.9 keeps the
derivative in `u` positive and preserves the algebraic inverse.

The shape check uses the actual 25%, 50% and 75% guides after the global
saturation adjustments. Replay compares them with signed pixel rays and
checks for overshoot, reversals and curvature changes between **saturation**
anchors. It counts curvature reversals strictly inside each **Tone**
interval separately. Different placements can put multiple saturation
bends in one Tone interval.

### Search and selection

For each combination, place all 15 constants jointly with the 18 sets
of controls. Initialize once from A02-1000 with heights
`[.04, .25, .5, .75, .96]`, and once from the B02 early T4 C5 or T3 C6
fits according to the number of saturation controls. The latter seed
starts on the previous Tone heights. Both seeds get 60 steps on 2,048
deterministic samples per grade and weighting. Compare both on all
training rows using the archived A02-1000 training loss as denominator,
then refine the better one for up to 60 full training steps.

Freeze the shared layouts. Refit all 24 candidates and the fixed layouts
of A02-1000, B02 T4 C4, B02 T4 C5 and B02 T3 C6 on each of nine grades
under both photo and uniform weights. Each fit uses two local and two
wide starts (B02 indices 0, 1, 4, 5), with at most 150 steps per start.
Screen every start and exact reset using retained **training** rows and
fixed stress probes. Choose the lowest feasible training loss, breaking
ties in favor of reset and then the lower start ID. Preserve the rejected
starts, failure details and loss cost. Each two-start and omit-one
sensitivity check uses the same feasibility rule on both sides.

Run final checks on all retained 256 chart pixels and stress probes.
The reversible stages and open AP1 round trip have a normalized error
limit of 2 × 10⁻⁸. Display Output is forward only. Any final failure
excludes a candidate with no retry. Rank eligible models by the mean
of 18 matched holdout ΔE² ratios against the fresh A02-1000 fits.
Break ties by fewer controls and then higher predictability. The second
ranking limits the combined Tone and regional saturation controls to
eight. The independent 512 chart measures the frozen fits and has no
role in selection.

### B03 continuous results

**T4 C6** won on holdout. **T9 C8** won with at most eight controls.
Both have independent Shadow, Midtone and Highlight Saturation. T4
adds White Contrast and uses quadratic saturation ramps. T9 uses
weighted knot slopes and C² saturation ramps. The percentages are
changes in mean matched ΔE² relative to the four-start A02-1000 refit.
Negative values indicate lower error.

| Layout | Controls | Holdout | Independent 512 | Holdout wins | Final checks |
|---|---:|---:|---:|---:|---:|
| B03 T4 C6 | 9 | −12.549% | −10.987% | 15/18 | 18/18 |
| B03 T4 C8 | 9 | −11.994% | −12.676% | 14/18 | 18/18 |
| B03 T10 C6 | 9 | −11.971% | −12.695% | 15/18 | 18/18 |
| B03 T9 C8 | 8 | −11.212% | −13.513% | 17/18 | 18/18 |
| B02 T4 C4 | 7 | −3.150% | −1.191% | 10/18 | 18/18 |

Adding Midtone Saturation reduced holdout error in 11 of 12 pairs.
Smooth ramps won seven of 12 holdout comparisons and four of 12
validation comparisons. All 432 B03 fits passed. Two B02 T3 C6
reference fits failed the open round trip on the full 256 chart.
The highest validation regression for each winner was uniform Fuji
8547, up 20.954% for T4 C6 and 11.898% for T9 C8.

| Fitted coordinate | T4 C6 | T9 C8 |
|---|---:|---:|
| Tone Midtones (Jₐ) | 57.91810282418285 | 58.288400198268754 |
| Toning Midtones (Jₐ) | 56.68245655330135 | 56.423358016633884 |
| Saturation lower endpoint | 0.09216554946884048 | 0.027102961471983537 |
| Saturation lower bend | 0.5995205057010311 | 0.6207862007870076 |
| Saturation midpoint | 0.6573830383409539 | 0.6307862007870076 |
| Saturation upper bend | 0.9358409850651772 | 0.8602702606601443 |
| Saturation upper endpoint | 0.9795530515432018 | 0.9498890895990661 |

The saturation midpoints correspond to 111.71 and 100.01 neutral nits,
respectively. The fitted Tone midpoints are 49.72 and 50.54 nits.
Nineteen layouts including T9 C8 reached the 1% minimum gap between
the lower bend and midpoint. Every winning profile stayed single-bowed
between saturation anchors. Across the 18 profiles the four Tone
intervals contained 0, 0, 27 and 17 inflections for T4 C6, and
0, 0, 29 and 17 for T9 C8, from darkest to brightest.

All 24 placement refinements and 1,358 of 2,016 grade starts reached
the iteration cap. Training screens rejected 773 starts, 759 of them
wide. This changed two winning starts. Omitting a single start can
reverse the order of the two winners. These results
compare short fits and do not establish a converged improvement over
the longer A02 runs.

### Reproduce B03

The commands below use the archived B02 selection, trials and study
report. Save `:b02-selection[result]` as `selection.json` in the B02
results directory if recreating those inputs. To regenerate everything
from source, build `:b03-study` without any archive flags.

```bash
product=libraries/perceptual-grade-lut-fit
out=$product/results/control-study/b03
refs=(-c lut_fit.a02_frozen_1000=true -c lut_fit.b01_frozen=true -c lut_fit.b02_frozen=replay)
buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
  "//$product:b03-placements" --out "$out/placements"
buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
  -c lut_fit.b03_frozen=placements "//$product:b03-fits" --out "$out/fits"
buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
  -c lut_fit.b03_frozen=fits "//$product:b03-trials" --out "$out/trials"
buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
  -c lut_fit.b03_frozen=trials "//$product:b03-replay" --out "$out/replay"
buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
  -c lut_fit.b03_frozen=replay "//$product:b03-study" --out "$out/study"
buck2 --isolation-dir balance test --remote-only "${refs[@]}" \
  -c lut_fit.b03_frozen=replay "//$product:b03_browser_tests"
buck2 --isolation-dir balance test --remote-only \
  "//$product:"{b03_search_tests,b03_replay_tests,b03_report_tests,b03_browser_fixture_tests}
```

Open `index.html` offline to compare the controls and fitted shapes.
Drag a Tone anchor or a saturation guide to preview an adjustment.
Scores remain attached to the frozen fit. The Markdown summary gives
the matched comparisons and the JSON report preserves the unrounded
coordinates, settings, start histories and numerical checks.

## B04 · Short Tone and saturation comparisons

B04 starts from the frozen B03 T9 C8 controls. It explores three
questions. How should White's slope be chosen without adding a control?
Can broader bends or fewer fitted heights give a smoother contour?
Does changing the saturation response help more than widening its range?

### Geometry screen

Every Tone curve passes through the same kinds of anchors, has linear
tails, and exposes three inputs plus Shadow and Midtone Contrast.
Each contrast multiplies its own default derivative by a power of two.

| Family | Interpolation | Interior derivatives |
|---|---|---|
| T3 | Rational quadratic | Harmonic means |
| T9 | Rational quadratic | Weighted harmonic means as in B03 |
| T11 | Rational quadratic | Average of T3 and T9 derivatives |
| T12 | Rational quadratic | T9 with geometric mean at White |
| T13 | Integrated C² | T9 derivatives |
| T14 | Integrated C² | T3 derivatives, equivalent to B03 T5 |

The first screen crosses these families with ten saturation geometries.
The same ten shared Tone, Toning and other constants as in B03 remain
continuous. The five saturation heights move independently of those
constants, subject to the geometry below. All percentages are fractions
of plotted lightness. Every height represents an endpoint or a bend.

| Geometry | Minimum gap | Saturation landmarks and ramps |
|---|---:|---|
| G0–G4 | 1%, 2%, 5%, 8%, 10% respectively | Five fitted heights, C8 ramp |
| G5 | 1% | Outer heights fixed at 0 and 1, three fitted heights |
| G6 | 1% | Each bend halfway across its transition, three fitted heights |
| G7 | 1% | Fixed ends and centered bends, one fitted height |
| G8 | 1% | Five fitted heights, integrated quintic smoothstep |
| G9 | 1% | Five fitted heights, broader curvature distribution |

G5–G7 use the C8 ramp. G8 uses `G(t) = 5t⁴ − 6t⁵ + 2t⁶` in the B03
formula and G9 uses `G(t) = 10t³/3 − 5t⁴ + 4t⁵ − 4t⁶/3`.
Their second derivatives are `60t²(1−t)²` and `2.5(1−(2t−1)⁴)`.
Each stays nonnegative and vanishes at the ends. The reflected half
changes the sign at the bend, so each interval between successive
saturation heights has one curvature sign. Replay measures geometric
curvature on the three actual guides, checks signed pixel agreement,
and counts inflections inside Tone intervals separately.

### Saturation response

Take the four highest-ranked distinct geometries subject to including
an integrated Tone family and a G5–G7 layout. Each gets six additional
response variants. In all cases `u` is normalized saturation after the
global adjustments and `d` is the interpolated regional coefficient.

| Response | Change from R0 |
|---|---|
| R0 | B03 C8 with three regional controls, global Saturation and Saturation Contrast |
| R1 | Fix global Saturation at neutral |
| R2 | Fix Midtone Saturation at neutral |
| R3 | Extend regional limits from ±0.90 to ±0.97 |
| R4 | Favor muted colors with skew +1 |
| R5 | Favor vivid colors with skew −1 |
| R6 | Fit one shared skew in [−1, 1] |

The response is `v = u + d u(1−u)/(a + k u)` with skew `k` and
`a = 1 + max(−k, 0)`. R0–R3 use zero skew. For fixed skew the added
basis has second derivative `−2a(a+k)/(a+ku)³`, so its first derivative
decreases from `1/a` to `−1/(a+k)`. The response derivative is at least
`1−|d|`, and endpoints remain fixed. The inverse solves
`(k−d)u² + (a+d−kv)u − av = 0` with a cancellation-safe branch that
includes the linear case. Only the two integrated Tone families use
numerical inversion.

### Short fitting budget

Each of the 84 layouts gets a fresh copy of the same T9 C8 warm start.
Project the heights into the allowed domain, transfer the regional
coefficients in physical units and reset omitted controls. Fit up to
30 joint steps using 1,024 deterministic samples for each grade and
weighting. Rescore all 18 distributions on their full training inputs
with the archived A02-1000 calibration. Retain the best simpler control
layout (R1 or R2), the best simplified geometry (G5–G7) and the best
remaining designs to fill six places. Refine their continuous locations
and per-grade controls together for up to 40 full-data steps.

Freeze the layouts and discard the placement controls for the matched
comparison. Each finalist and each reference (A02-1000, B03 T9 C8,
T4 C6 and T10 C8) gets the same two local B02 starts, IDs 0 and 1,
for up to 60 steps per grade and weighting. Retain exact reset and
apply the B03 training feasibility rule before looking at holdout.
The full 256 chart and stress probes can disqualify a frozen fit.
Rank passing finalists by mean matched holdout ΔE² ratio against the
fresh A02-1000 refit. The independent 512 chart never selects a winner.
Repeat the winner at minimum hue-sector widths of 0.001° and 0.01°
to compare against the default 0.0001° floor. Those trials affect
neither the landmarks nor the ranking.

### B04 continuous results

All six finalists passed every retained chart and stress check. The
following percentages compare equally weighted pairs of grades and
training distributions against the two-start A02-1000 refit. Lower is
better. Peak curvature is the largest absolute geometric curvature over
all 18 sets of three saturation guides in normalized plot coordinates.

| Layout | Tone + regional controls | Holdout | Independent 512 | Peak curvature |
|---|---:|---:|---:|---:|
| **T12 G2 R0** | 8 | **−19.573%** | −18.221% | 34.42 |
| T12 G2 R3 | 8 | −19.470% | −17.709% | 35.83 |
| T12 G8 R3 | 8 | −18.743% | −17.637% | 193.07 |
| T12 G8 R0 | 8 | −18.303% | −18.788% | 185.65 |
| T12 G5 R3 | 8 | −17.935% | −19.435% | 160.87 |
| T12 G8 R2 | 7 | −14.477% | −15.950% | 31.29 |
| B03 T9 C8 | 8 | −16.919% | −17.952% | 156.21 |
| B03 T4 C6 | 9 | −16.909% | −12.873% | 52.40 |
| B03 T10 C8 | 9 | −16.464% | −13.158% | 150.67 |

**T12 G2 R0** retains all three regional controls at ±0.90. Compared
directly with T9 C8 it lowered holdout error by 3.225% (11/18 wins)
and independent error by 0.306% (8/18 wins). Its largest independent
regression was 25.742% on uniform Kodak 5219 at −1 EV with 2383.
The fixed-endpoint design had the best independent score among the six.
T12 G8 R2 had the lowest peak curvature and fewest controls. It lost
2.458% on holdout against T9 C8. Removing global Saturation placed last
on all four response screens. T12 G8 R3 combined zero training rejections
with the lowest worst-case open round-trip error, 5.26 × 10⁻¹¹.

All three-region finalists put the lower bend against the minimum gap
below Midtones. The winning 5% gap left peak curvature 78% lower than
T9 C8. Measured guide positions agreed with signed pixels within
4.45 × 10⁻¹⁶. The four Tone intervals contained 0, 0, 26 and 18
inflections across the 18 fits. Every interval between successive
saturation heights stayed single-bowed. The fitted positions are below.

| Coordinate | Native value | Neutral nits |
|---|---:|---:|
| Tone Shadows | 6.263423438674 | 0.175303 |
| Tone Midtones | 58.070736723640316 | 50.058915 |
| Tone peak | 157.49350534002326 | 664.985000 |
| Toning Shadows | 14.209064776890232 | 1.393100 |
| Toning Low Midtones | 37.24296947181355 | 16.093639 |
| Toning Midtones | 56.64023349220184 | 46.960291 |
| Toning Highlights | 135.03162386130742 | 443.865426 |
| Saturation low | 0.030399404747123042 | 0.044455 |
| Saturation lower bend | 0.6146275186766206 | 94.182928 |
| Saturation middle | 0.6646275186766206 | 116.217184 |
| Saturation upper bend | 0.9272625627347394 | 428.541471 |
| Saturation high | 0.9877716933392668 | 619.796143 |

Treat these as exploratory results. All six joint refinements and
359 of 360 main grade starts reached their iteration limits. The
remaining start stopped after 56 steps without a certified descent.
Training screens rejected four starts and changed one winner on the
T10 C8 reference. For T12 G2 R0, keeping just the first or second
start plus reset respectively gave −24.259% and −16.655% holdout change
against the same A02 subset. The difference between the best two
finalists was only 0.103 percentage points.

Both stricter hue floors passed all 18 checks with zero rejected starts,
matching the default floor. Worst-case open round-trip error stayed at
4.81 × 10⁻¹⁰. The 0.001° floor raised paired holdout error by 0.433%
and independent error by 0.362%. The 0.01° floor lowered holdout error
by 0.424% but raised independent error by 0.540%. The narrowest final
sector was 16.604° in all three runs. This comparison found no reason
to increase the floor on this layout.

### Reproduce B04

From the repository root, use the archived B03 inputs including
`:b03-selection[result]` saved as `selection.json`. The following
commands save each completed stage separately. Building `:b04-study`
directly without archive flags regenerates all earlier studies too.

```bash
product=libraries/perceptual-grade-lut-fit
out=$product/results/control-study/b04
refs=(-c lut_fit.a02_frozen_1000=true -c lut_fit.b01_frozen=true -c lut_fit.b02_frozen=replay -c lut_fit.b03_frozen=replay)
frozen=false
for phase in geometry responses placements fits trials replay guards study; do
  target=$phase
  if [[ $phase == guards ]]; then target=guard-replays; fi
  buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
    -c lut_fit.b04_frozen="$frozen" "//$product:b04-$target" --out "$out/$phase" || break
  frozen=$phase
done
buck2 --isolation-dir balance test --remote-only "${refs[@]}" \
  -c lut_fit.b04_frozen=guards "//$product:b04_browser_tests"
buck2 --isolation-dir balance test --remote-only \
  "//$product:"{b04_search_tests,b04_guard_tests,b04_replay_tests,b04_report_tests,b04_browser_fixture_tests}
```

For earlier results, build `:b04-screen[summary]` after the responses
checkpoint or `:b04-comparison` after replay with the matching freeze
flag. Open `study/index.html` offline to edit the curves and compare
them with any frozen model. The training screen shows the geometry
and response comparisons separately. The Markdown report includes
individual grade results and the JSON contains unrounded fitted values.

## B05 · Two regional saturation controls

B05 keeps the T12 Tone curve and removes Midtone Saturation. Both models
retain global Saturation and Saturation Contrast. Shadow and Highlight
Saturation have independent amounts in [−0.9, 0.9]. All ten B04 constants
remain continuous and independently fitted. The saturation heights use
the output lightness axis and have no ties to Tone or Toning.

R2 fits five heights. The shadow adjustment reaches zero exactly where
the highlight adjustment starts. R7 fits six heights with two independent
triplets `(a,b,c)` and `(d,e,f)`, ordered with `c ≤ d`. With the B03
interpolation fraction F, the regional coefficient is

```text
shadow × (1 − F(a,b,c)) + highlight × F(d,e,f)
```

Between c and d the global controls act alone. When c equals d the two
triplets are identical to R2 with the repeated height removed. This holds
for both the forward map and its algebraic inverse. The transition slopes
and curvatures vanish at both edges of the band. Replay checks each active
half separately against signed pixel rays. A change of curvature sign
across a finite flat span is reported separately from point inflections
inside Tone intervals.

### Placement and selection

G0, G8 and G9 use the three smooth B04 ramps. U1, U2, U5, U8 and U10 set
the minimum width of each of the four active ramp halves as a percentage
of plot height. L2, L5, L8 and L10 change only the lower bend-to-neutral
minimum on G0 and keep the other three at 1%. R7's neutral band always has
a minimum of zero and starts at 1%. All endpoints and bends remain free.

The 38 screens start from the same B03 T9+C8 settings as B04, transferring
the two retained coefficients in physical units. Each gets 30 steps on
1,024 deterministic training samples per distribution and a full training
rescore. For each response keep G0 U1, G0 U5 and the best remaining
training candidate. Give each finalist up to 40 full-data steps, freeze
the layout, then fit the nine grades with photo and uniform weights from
the two B04 local starts for at most 60 steps each plus exact reset.

The B04 archive supplies matched A02-1000, T12 G2 R0 and T12 G8 R2
references. Rank eligible finalists by the mean of 18 holdout error ratios
against A02-1000. The independent 512 chart scores frozen settings only.
A separate diagnostic replays the B04 winner with only the middle control
zeroed. Its results do not enter selection.

### Short continuous results

| T12 model | Holdout vs A02 | Independent 512 vs A02 | Fitted peak curvature | Neutral band |
|---|---:|---:|---:|---:|
| B04 G2 R0, three controls | −19.573% | −18.221% | 34.42 | — |
| **G0 U5 R7** | **−16.392%** | −16.109% | 22.79 | 0% |
| G0 U5 R2 | −16.306% | −14.863% | 22.84 | — |
| G0 U1 R7 | −15.482% | −17.776% | 26.55 | 0.377% |
| G0 U10 R2 | −14.563% | −14.322% | **14.83** | — |
| G0 U1 R2 | −14.415% | −15.096% | 26.57 | — |
| G0 L5 R7 | −13.571% | −15.147% | 26.54 | 0% |

**Use the R2 formula with the G0 U5 R7 winner's continuous landmarks.**
The winning band closed completely. Its different optimization path
produced a different placement from the independent R2 run. The 0.086
percentage point margin gives little evidence for adding a sixth height.
G0 U10 R2 offers a smoother alternative with a broader highlight shoulder.

The three-control B04 model's lower interval sat at the 5% minimum.
None of the 38 two-control screens hit that lower limit. The winner's
lower interval is 9.976% and its last highlight interval is 6.618%.
The strongest bend was already near the highlight end in B04. It remains
there for 37 of 38 screens and all six finalists. The lower interval's peak
curvature fell from 30.17 to 10.94, and the uppermost interval's from 34.42
to 22.79. Even at U1 both models settled above 5% on all four halves after
refinement. These runs give no reason to prescribe an exact 5% gap.

Simply zeroing the B04 middle coefficient raised mean paired holdout
error by 42.485%. After refitting, G0 U5 R7 was 5.917% worse than B04 R0
on holdout and 4.925% worse on independent validation. Each direct comparison
uses its own paired denominator. Subtracting the A02-relative scores gives
a different statistic.

All 108 frozen fits passed. Four of 216 training starts failed numerical
checks, three in compression and one in hue density and the open round trip.
Two rejections changed the selected fit. Every start reached its 60-step
limit. These are provisional results.

| Winning landmark | Native value | Neutral nits |
|---|---:|---:|
| Tone Shadows | 6.270242581686553 | 0.175786 |
| Tone Midtones | 58.38086453570572 | 50.746823 |
| Tone peak | 159.87057826128574 | 691.779302 |
| Toning Shadows | 14.156268447139524 | 1.380025 |
| Toning Low Midtones | 37.1809705764954 | 16.025460 |
| Toning Midtones | 56.41535258698411 | 46.484225 |
| Toning Highlights | 138.52794466906676 | 474.611404 |
| Saturation low | 0.12937659246206043 | 1.731148 |
| Saturation lower bend | 0.5504467625378742 | 70.258761 |
| Saturation neutral | 0.6502098550314097 | 109.271368 |
| Saturation upper bend | 0.919014905278221 | 415.412423 |
| Saturation high | 0.9851906458616753 | 633.279735 |

### Reproduce B05

Use the same frozen inputs as B04 plus its archived study report.

```bash
product=libraries/perceptual-grade-lut-fit
out=$product/results/control-study/b05
refs=(-c lut_fit.a02_frozen_1000=true -c lut_fit.b01_frozen=true -c lut_fit.b02_frozen=replay -c lut_fit.b03_frozen=replay -c lut_fit.b04_frozen=guards)
frozen=false
for phase in geometry placements fits trials replay study; do
  buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
    -c lut_fit.b05_frozen="$frozen" "//$product:b05-$phase" --out "$out/$phase" || break
  frozen=$phase
done
buck2 --isolation-dir balance test --remote-only "${refs[@]}" \
  -c lut_fit.b05_frozen=replay "//$product:b05_browser_tests"
buck2 --isolation-dir balance test --remote-only \
  "//$product:"{b05_search_tests,b05_replay_tests,b05_report_tests}
```

Open `study/index.html` offline to compare grades and standardized
slider settings. `study/report.json` contains the full-precision training
and validation results. Under `models[best]`, `design` records the
actual fit and `effective_design` drops a redundant height only when
both neutral boundaries match exactly. No rounding is applied.

## B06 · Tone and Appearance control limits

### Reading the control audit

The audit replays the archived B05 winner and each frozen B06 design.
It counts the 18 selected fits separately from both optimizer starts,
including rejected starts with their feasibility flags. For every active
control, **exact** means within 10⁻⁶ of either end of its normalized range.
**Near** includes exact hits and extends to 5%. Independent travel also
accounts for neighboring Tone anchors, the Knee–Density constraint and
Warp hue order.

An exact hit counts as problematic unless the control is at reset or
inactive. For example, zero Strength disables compression and makes Knee
and Density inactive. A zero Knee with positive Strength still counts.
Wider controls also count when they reach the old physical limit. For
regional saturation the comparison uses displacement of ±0.225 at 50%
saturation. This matches one point on the response. The two tails can
still behave differently. Total pressure includes problematic hits in
Linear, Warp, Toning and Output to expose possible compensation.

For each near hit or previous limit on a selected fit, move the control
5% inward or as far as feasible, keeping the other physical settings
fixed. Positive loss changes on the full retained training and holdout
rows mean the endpoint helped on those pixels. A negative holdout change
means backing off helped. Neither result predicts what a refit would do.

At reset and after fitting, measure a 0.5% step toward the longer travel
on 1,024 evenly spaced retained pixels of the shuffled chart. RMS reports
the estimated effect per 1% travel. Overlap measures absolute cosine
similarity between two controls' pixel changes. Cancellation estimates
how much their opposing changes from reset offset each other using those
local sensitivities.

For Tone and Appearance, compare the local direction with feasible ±5%
steps on the chart and on isolated stage probes. Increasing an input
anchor should darken its adjacent spans. A steeper tangent should darken
the span before it and brighten the span after it. Regional saturation
should increase only on its side of the neutral height. Contrast should
push saturation away from the pivot. Strength should reduce chroma above
the Knee, raising the Knee should restore it, and increasing Density
should darken the compressed region.

Predictability multiplies the fraction of isolated response energy in the
intended region and direction by both direction cosines clipped to [0, 1].
It averages active controls, weighting reset and fitted states equally.
These probes can flag unintuitive behavior for preview. They cannot
establish how a person will use a control in a real grade.

### B06 designs and fit budget

Each code gives the Tone, regional saturation and global Appearance
choices in that order. `base/base/base` refits T12 with two saturation
controls and a 5% minimum spacing on each half of each fade. The
archived B05 winner's neutral interval closed exactly, so its two fades
meet at one height. The five saturation heights, Tone destinations,
Toning positions, Black endpoint and compression transition all move
independently. The saturation pivot is a shared fitted constant except
in the `pivot` variant, where it becomes a per-grade setting.

- Tone keeps Shadow Contrast in every design. `sc4`, `sc5` and `sc6`
  lower its floor to −4, −5 and −6 stops. `high40` extends Input Highlights
  to 40,000 nits. `black`, `white` and `peak` multiply one anchor's
  tangent by 2 raised to the slider value. The peak tangent also controls
  the continuation past the last anchor. `no-mid` removes Midtone Contrast.
  The three `swap-` cases replace that slider with one endpoint tangent.
  `spline` and `signed` compare a positive and a two-sided Black Level
  against the existing rational lift. Both splines have a minimum slope
  of 0.1 at maximum travel.
- Regional saturation keeps separate Shadow and Highlight controls.
  `wide` extends ±0.90 to ±0.97. `muted` and `vivid` bias the response
  toward opposite ends of the saturation axis. At 50% saturation their
  travel is ±0.15, compared with ±0.225 in the baseline. For `odds-match`,
  `odds2` and `odds3`, full regional strength multiplies saturation odds
  by 2 raised to the slider value. The first range matches ±0.225 at
  50% saturation. The others allow ±2 and ±3 stops. Fading the resulting
  displacement by lightness preserves the C² single bow on each half and
  a quadratic inverse. The `h1` through `h15` cases change just the
  upper bend to high endpoint minimum, keeping the other three floors
  at 1%. Actual widths remain continuous.
- Global Appearance compares gain plus a muted or vivid edit, two
  independent end slopes, adjustable pivot, fixed Knee at 0.65,
  fixed Density at zero, both fixed, and three alternative compression
  curves. Positive Density darkens compressed colors. The global
  slope alternatives have different responses, so the warm-start
  transport preserves common settings and approximate edit direction.
  It cannot preserve the full original curve.

The first 36 screens include the baseline. In each group retain the
baseline, the lowest full training ratio, and a different family with
the best training tradeoff. The tradeoff adds 0.005 per flagged limit
across all panels, 0.01 per extra slider and
`0.01 log2(1 + standardized peak curvature / 20)` to the training ratio.
Standardized curvature uses the same guide displacement on each layout.
The 27 combinations reuse seven screens. These preferences only
allocate the short screening budget.

Each of the 56 distinct designs starts from the archived B05 controls
and uses at most 30 steps on 1,024 deterministic samples per distribution,
then a full training rescore. Training ratios use the archived full-budget
A02 calibration. Eight finalists receive up to 40 additional full training
placement steps. Discard the placement controls and use the same two local
starts and exact reset as B05 for every grade and weighting. Both starts
are close to reset, especially on the seven display grades where the
initial Output settings differ. Each has at most 60 optimizer steps.
The holdout and 512 comparisons against A02 and B04 use the matched
short-budget fits.

The ergonomic and simplicity rankings admit only designs passing all
18 checks and within 5% of the archived B05 winner on mean paired
holdout loss. Ergonomics minimizes flagged limits across all panels,
then within Tone and Appearance. Ties favor predictability, fewer
controls, then lower holdout loss. Simplicity puts the control count
first. The independent 512 chart has no role in those decisions.

### B06 results

The refitted B05 layout won on holdout loss and the ergonomic ranking.
It improved 14 of 18 holdout pairs, with an 11.789% mean reduction on
photo-weighted fits and a 1.658% reduction on uniform fits. It retained
13 Tone and Appearance controls, 63 open or 67 display controls in total,
and 15 fitted constants. The Shadow destination moved from about 0.176
to 0.026 nits. The full-precision positions are in the report.

| Candidate | Holdout vs B05 | 512 vs B05 | Exact in scope | Flags in scope | Flags in all panels |
|---|---:|---:|---:|---:|---:|
| Archived B05 | 0% | 0% | 27 | 27 | 47 |
| base/base/base | −6.723% | −4.640% | 26 | 26 | 44 |
| peak/odds3/pivot | +1.605% | −2.569% | 25 | 30 | 49 |
| no-mid/odds3/base | +3.913% | +8.302% | 26 | 38 | 58 |
| no-mid/odds3/pivot | +5.967% | +10.867% | 24 | 34 | 49 |
| no-mid/h10/base | +10.849% | +12.725% | 25 | 25 | 46 |
| no-mid/base/base | +11.162% | +11.330% | 23 | 23 | 47 |
| no-mid/base/rational | +14.451% | +16.281% | 24 | 24 | 39 |
| no-mid/h10/rational | +14.519% | +14.347% | 24 | 24 | 41 |

All 144 frozen winners passed. All 288 optimizer starts reached the
60-step ceiling, so these comparisons are provisional. The B06 refit
improved on A02-1000 by 21.291% and B04-T12-G2-R0 by 1.656% in direct
paired holdout comparisons. Repeating the comparison against B05 with
just the first or just the second start still favored the refit.

- **Shadow Contrast** reached −3 in 10 of 18 refits, up from six. Both
  starts reached the same stop in eight cases. In those ten selected
  fits, its closest local response was Input Shadows, with absolute
  cosine 0.940–0.985. Moving 0.3 stops inward increased holdout loss
  by a median 0.124%. The repeated stop has little marginal value
  in these fits. A useful next experiment is a shadow-detail control
  that changes separation on either side of the anchor while limiting
  movement of the surrounding exposure. Merely extending the floor
  to −4, −5 or −6 left five settings at or beyond −3 in each screen.
- **Regional saturation** reached an endpoint ten times in the refit,
  four in Shadows and six in Highlights. The simplest eligible design,
  `no-mid/odds3/base`, reached just four regional endpoints, but 16
  regional settings met or exceeded the old midpoint displacement.
  Its 512 loss and peak curvature also increased. Retain Midtone
  Contrast for now.
- **Highlight smoothness** remains a tradeoff. Peak guide curvature
  rose from 22.79 to 26.45 in the accuracy winner. Among matched
  `no-mid` finalists, changing the last spacing minimum to 10% brought
  it from 27.51 to 15.46 with soft compression and from 26.60 to 14.95
  with rational compression. The same spacing rule with all baseline
  controls received a short screen only. All winning profiles passed
  the single-bow checks between saturation anchors. Bends can still
  fall inside a Tone interval because the landmarks are independent.
- **Compression** kept two zero Knee and two maximum Density hits in
  the refit. Moving inward cost a median 3.843% and 4.369% on holdout
  respectively. These stops materially help the fitted grades. The
  alternative rational compressor with Midtone Contrast removed had
  fewer total flags and six zero Knee hits.
- **Other panels** deserve follow-up. On the uniform 8547 negative,
  Exposure reached −6 EV. Moving inward raised holdout loss by 29.88%.
  Its estimated cancellation with Input Midtones was 0.88. The largest
  cost among four Warp Neutral Protection stops was 27.77%. A change
  to the Tone controls alone could move this pressure elsewhere.

### Reproduce B06

Use the B05 archive above. Each completed phase can be resumed at
the next one with its name as the frozen checkpoint. The direct target
`//libraries/perceptual-grade-lut-fit:b06-study` also works without
frozen checkpoints by rebuilding the upstream studies.

```bash
product=libraries/perceptual-grade-lut-fit
out=$product/results/control-study/b06
refs=(-c lut_fit.a02_frozen_1000=true -c lut_fit.b01_frozen=true -c lut_fit.b02_frozen=replay -c lut_fit.b03_frozen=replay -c lut_fit.b04_frozen=guards -c lut_fit.b05_frozen=replay)
frozen=false
for phase in singles cross placements fits trials replay study; do
  buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
    -c lut_fit.b06_frozen="$frozen" "//$product:b06-$phase" --out "$out/$phase" || break
  frozen=$phase
done
buck2 --isolation-dir balance test --remote-only "${refs[@]}" \
  -c lut_fit.b06_frozen=replay "//$product:b06_browser_tests"
buck2 --isolation-dir balance test --remote-only \
  "//$product:"{b06_appearance_tests,b06_model_tests,b06_audit_tests,b06_search_tests}
```

Open `study/index.html` offline to try one-control edits from reset and
a fitted grade on two photographs, inspect the saturation guides and
compare the exact and near limits for either start. `study/summary.md`
gives the comparisons and screening table. `study/report.json` retains
per-fit settings, full-precision landmarks, diagnostics, training and
holdout statistics and independent validation results.

## B07 · Shadow Contrast

B07 asks whether a shadow control can keep useful editing range after
fitting without duplicating Input Shadows. It keeps T12's five anchors,
B06 Appearance, the ±3 stop contrast range and the 15 independent
continuous placement coordinates. Toning and regional saturation retain
their own landmarks. The study changes only the LUT-fit model.

### Control laws

Let `s` and `m` be the output Shadows and Midtones coordinates. For
adjacent secants `a` and `b` meeting at Shadows, the additional automatic
factor on the T12 tangent is `2^(-β ((a-b)/(a+b))²)`. It approaches one
when the intervals have equal contrast. The automatic factor does not
introduce a slider. The code suffix records β and the geometry seed.

| Family | What the operator adjusts | Extra fitted coordinates |
|---|---|---:|
| S0 | Original T12 tangent at Shadows | 0 |
| off | No shadow edit | 0 |
| S1 | Original tangent with automatic compensation | 0 |
| S2 | Local contrast around Shadows with independent left and right extents | 2 |
| S3 | Contrast around a pivot between Shadows and Midtones | 2 |
| S4a | Separate contrast below and above Shadows | 2 |
| S4b | Two independent contrast regions between Shadows and Midtones | 3 |
| S5 | Contrast and brightness around the same pivot between Shadows and Midtones | 2 |

S2 through S5 first compute T12 with its manual shadow tangent at
neutral. The localized map then changes nominal output brightness.
For S3 and S5 the pivot is `p = s + f (m-s)` and the width fraction
`w` selects the interval `[p-w(p-s), p+w(m-p)]`. Increasing contrast
darkens below the pivot and lifts above it. The pivot derivative of
the edit is `2^q` for contrast `q`. At both outer edges the edit is
the identity with unit derivative. Brightness changes the ratio of
the two rises by up to ±2 stops.

The rational variant uses two monotone rational quadratics with an
algebraic inverse. The smooth variant applies three passes of
`t + (2^(q/3)-1) t (1-t²)³` to signed distance from the pivot, measured
in the width of that half. The added edit has continuous curvature at
its joins. The underlying T12 curve still has its own curvature changes.
Only the smooth Tone edit needs numerical inversion. Inverse checks
trace all stages and also probe each added join and its neighboring
slopes.

### Selection and travel

1. Start the two diagnostic models and 38 redesigns from B06 with
   shadow controls neutral. Run up to 30 placement steps on 1,024
   training samples per fit, then rescore all retained training rows.
   Reserve competitive members of sufficiently strong families, a
   low-overlap option and the best smooth and rational single controls.
   Fill remaining slots using training error and limit pressure.
2. Refine eight redesigns and both diagnostics for up to 40 full
   training placement steps. Fit the frozen designs from the same two
   starts per grade and weighting as B06. Only feasible training scores
   choose the settings. Every start, including a rejected one, counts
   toward the boundary audit.
3. Use 65 equally spaced positions over each slider and 257 fixed
   neutral rays from −16 to 0 EV relative to 203 nits. Accumulate
   RMS change between successive curves before Black Level. A fit is
   near a limit if either the nominal position or this response path
   leaves at most 5% on one side. Exact means within one millionth of
   an endpoint. Both shadow sliders together may have at most two
   exact hits and four near hits including exact in 18 chosen fits,
   four exact hits across 36 starts and one same-end repeat.
4. Require each slider's median endpoint separation to reach a quarter
   of B06's fitted RMS. Limit mean absolute cosine with Input Shadows
   and with the other shadow control to 0.90. These local differences
   use the actual Grade on 1,024 fixed retained chart samples. Flag
   active, non-neutral stops, including blocked independent travel.
   Require fewer than 44 flags overall and no more than 34 outside
   the redesigned shadow controls.
5. Require reset and all 18 numerical and shape checks to pass. Average
   direct paired holdout changes against archived B06, allowing at most
   +10%. Break ergonomic ties by lower overlap, higher predictability,
   fewer sliders and lower holdout error, in that order after total flags.
   Report lowest eligible error and best single slider separately.
   The 512 chart is an independent check only.

A first round without an eligible redesign releases one additional
batch. It uses only the binary result of eligibility and the first
round's training data. Six competitive parents each contribute four
continuous blends of geometry and tangent compensation. Eight new
finalists follow the same procedure and thresholds. No further
rounds or longer fits are part of B07.

### B07 results

Two of eight redesigns passed in the first round. The strongest choice
for a preview is **B07-S3-smooth-b4-03**. It won on both the ergonomic
ranking and eligible holdout accuracy and requires just one slider.
No adaptive round was needed.

| Model | Holdout vs B06 | 512 vs B06 | Exact / near | Exact across starts | Other / total flags | Input Shadows overlap |
|---|---:|---:|---:|---:|---:|---:|
| Archived B06 | 0% | 0% | 10 / 13 | 19 | 34 / 44 | 0.968 |
| Fresh S0 | +8.99% | +9.24% | 8 / 11 | 18 | 35 / 43 | 0.978 |
| Shadow edit disabled | +11.62% | +7.29% | — | — | 32 / 32 | — |
| S3 smooth b4-03 | +3.79% | +0.36% | 0 / 0 | 0 | 29 / 29 | 0.634 |
| S3 rational b0-01 | +6.83% | +3.76% | 1 / 2 | 2 | 34 / 35 | 0.818 |
| S4b smooth b2-02 | −0.26% | −0.47% | 1 / 1 | 5 | 33 / 34 | 0.399 |

The smooth winner covers the entire Shadows to Midtones interval
with a pivot fraction of `0.6582615492910866`, width `1.0` and β = 4.
The fit placed width at its upper bound. Width is a model constant,
so this leaves the user-facing slider free. The 18 chosen contrasts
ranged from −0.4035 to +0.9383 stops. Every fit retained at least 32%
of the measured response in each direction. The median full-range
response was 8.851 H–K RMS against B06's 9.809. The model uses 17
fitted placement coordinates plus the selected compensation setting.
It has 63 open and 67 display controls, the same as B06.

The rational alternative uses a pivot fraction of `0.12481820883523581`,
width `1.0` and β = 0. Its closed-form inverse may be useful where
iteration cost matters. The split S4b had the best raw holdout score
but its deeper control hit five stops across starts and delivered only
1.525 RMS against a required 2.452. The two contrast-plus-brightness
finalists hit 28 and 30 exact limits across starts. The rational b4
version of S3 avoided every shadow stop but left 39 flags elsewhere.

The short fits leave meaningful uncertainty. Every start reached 60
steps. Against the corresponding single B06 start, the smooth pick's
holdout changes were −0.80% and +7.66%. With both starts, mean
photographic loss changed by +0.05% and uniform loss by +7.53%.
The largest regression was uniform `ev0-rgc-5219` at +63.58% on
holdout and +62.05% in training. The 512 chart gave −19.41% on
that pair, so the size and direction of this effect depend on the chart.
The winner improved on 8 of the 18 B06 pairs. It beat A02-1000 by
17.02% on mean paired holdout error. Its remaining 29 flags include
13 in Appearance, nine in Warp, four in Output, two in Tone and one
in Linear. Shadow and Highlight Saturation together account for nine
of the Appearance flags.

### Reproduce B07

With the B06 archive above, the following builds the first round,
publishes the report and exercises the offline viewer.

```bash
product=libraries/perceptual-grade-lut-fit
out=$product/results/control-study/b07
refs=(-c lut_fit.a02_frozen_1000=true -c lut_fit.b01_frozen=true -c lut_fit.b02_frozen=replay -c lut_fit.b03_frozen=replay -c lut_fit.b04_frozen=guards -c lut_fit.b05_frozen=replay -c lut_fit.b06_frozen=replay)
frozen=false
for phase in screens placements fits trials replay verdict; do
  buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
    -c lut_fit.b07_frozen="$frozen" "//$product:b07-$phase" --out "$out/$phase" || break
  frozen=$phase
done
refs+=(-c lut_fit.b07_frozen=replay)
buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
  "//$product:b07-study" --out "$out/study"
buck2 --isolation-dir balance test --remote-only "${refs[@]}" \
  "//$product:"{b07_tone_tests,b07_model_tests,b07_audit_tests,b07_search_tests,b07_adaptive_tests,b07_browser_tests}
```

If the first verdict has no winner, use `-c lut_fit.b07_adaptive=true`
when building and testing the study. The retry targets also support
checkpoints with `b07-retry-`, `lut_fit.b07_retry_frozen` and
`$out/retry/`. The build blocks retry proposals after a qualifying
first-round result.

Open `study/index.html` offline to compare actual edits on photos,
inspect slopes and neutral exposure contrast, and audit both starts.
`study/summary.md` lists every gate failure, landmark placements and
all screens. `study/report.json` includes full-precision settings,
remaining travel, matched loss changes and stage diagnostics.

## B08 · Audit before rounding S3

B08 keeps Tone, Toning and Regional Saturation independent. It fits only
the LUT study. The Blender and DCTL implementations are unchanged.
The original reference is the continuous B07-S3-smooth-b4-03 winner.

### What the original fit was doing

The high endpoint and its adjacent bend have to be examined together.
With a minimum separation of 0.05, B07 left only 0.000203 of plot height
for the plateau and any additional width in that final half of the fade.
Across ten different B07 placements the high endpoint lay between
0.999568 and 1. Six repeat fits using three initial layouts and two
orders of fitting the endpoint all put the high endpoint above 0.982
and the last interval between 0.050 and 0.0545. The original order
made it harder to move the endpoint away from the top once the bend
was high. Both orders favored the same corner.

The fixed-setting probe uses all 18 training losses at the archived
normalized sliders. It replays those scores before making any change.
The following measurements isolate the immediate effects of editing
the geometry. The grade controls can compensate during refitting.

| Highlight treatment | Upper bend | High | Standard peak curvature | Training ΔE² change |
|---|---:|---:|---:|---:|
| Original S3 | 0.949797 | 0.999901 | 27.96 | 0% |
| End exactly at peak | unchanged | 1 | 27.90 | −0.000036% |
| Widen last half | 0.90 | 1 | 14.01 | +0.335% |
| Center bend | 0.813886 | 1 | 11.00 | +2.318% |
| Visible plateau | 0.84 | 0.94 | 15.85 | +3.065% |

The three previous S3 designs all used the full Shadows–Midtones
interval. Narrowing the smooth winner to 80% increased mean error by
2.09%. Its Input Shadows reset has just 0.182 EV of downward travel.
All ten previous Tone Shadows placements were in the bottom 5% of
their feasible brightness range. The audit reports both the independent
physical interval and the effect of moving each of the 17 constants.
Quarter-stop shifts in Tone Midtones and changes of 2.5 brightness
units at the Black endpoint had particularly high immediate costs.
Black Level uses the endpoint in its scale, so changing it at a fixed
normalized setting also changes the physical lift.

### Continuous design search

The 66 redesigns compare a structural high endpoint of 1 with a
continuously placed endpoint below the top. A centers neither bend.
C centers only the upper bend between the neutral crossover and high
endpoint. F fixes the shadow edit to the full interval. V allows a
shorter support. These constraints remove parameters from the search
and the constant count. They do not snap any fitted coordinates.
The low endpoint and lower bend always fit independently.

Each side has its own choice of quadratic (Q) or odds (O) saturation
law. Both have the same maximum 0.225 displacement at half saturation.
For odds, a slider value of s stops multiplies u/(1−u) by 2^s at full
strength. A C² fade scales the displacement of the chosen map. This
keeps the inverse algebraic outside Tone and preserves one curvature
sign on each of the four halves. X adds a movable crossover, rescaling
both bends proportionally at fixed endpoints. Its limits count jointly
with both regional sliders whenever either one is active. The full
strength check uses the midpoint displacement, including both extremes
of crossover travel. The separate fitted curvature check uses the
actual guide positions after the global saturation controls.

The 72 screens use 30 steps on 1,024 sampled training rows per pair,
then score all training rows. The six repeat fits are diagnostics.
Six designs from each endpoint family advance to 40 steps on the full
training data. Soft costs protect curvature, reset travel, crossover
travel and plateau width only during placement. Reported loss ratios
exclude these costs. The choice of finalists uses only training
information. The short comparison freezes the landmarks and fits
each of nine grades under photographic and uniform weights from
two local starts of 60 steps. Three finalists and the same S3 control
then use those two starts and two wider Sobol starts for up to 200
steps each. The independent 512 chart has no vote. No optimizer run
in the confirmation round may change a shared constant.

The acceptance criteria are study preferences. Peak curvature must
stay at or below 20, the last half of the highlight fade must cover
at least 8% of plot height and an independent plateau must cover at
least 5%. Input Shadows needs at least two stops below reset.
A free parameter at a physical limit disqualifies a design.
Numerical and reset checks must pass and mean paired holdout error
may rise at most 5%. The two regional sliders and any active crossover
share a budget of four exact and eight near limits, four exact per
start on average and two repeated same-end stops. Near includes the
outer 5% of either position or measured response. We also check
Shadow Contrast strength, its overlap with Input Shadows, other
control limits and the total number of flags. The generated summary
lists every reason for exclusion. If no design passes, the best
numerically valid alternatives remain visible for diagnosis.

### Starting-point diagnostic

The short fits showed a large error on the photographic
`evm2-rgc-8547-evp2-rgc-2383fix` target. Eleven redesigns took
Input Shadows to its lower stop. The following 60-step diagnostic
swaps only the Tone Shadows destination between B07 and the centered
QO plateau design. The local column uses the lower training loss of
the original two starts. The other two columns give the result of
starting with just Input Shadows changed to 1 nit or with the whole
archived B07 fit. The numbers are holdout ΔE² on this one pair.

| Other constants | Reset travel | Local | Start at 1 nit | Start from B07 fit |
|---|---:|---:|---:|---:|
| B07 | 0.182 EV | 0.602 | 0.829 | 0.464 |
| B07 | 2.352 EV | 2.900 | 1.051 | 0.520 |
| QO plateau | 0.182 EV | 0.619 | 4.629 | 0.486 |
| QO plateau | 2.352 EV | 3.357 | 1.268 | 0.535 |

Moving the shadow destination changes both the transform and the
initial value of Input Shadows. The poor local solution follows that
destination across the swap. Both designs admit much better solutions
from the transferred controls. A universal 1 nit start also has a bad
case. These diagnostic fits never enter the ranking.

### B08 results

**Keep the landmarks continuous. No redesign passed all the checks.**
The short comparison reduced nine exact regional stops to six on two
plateau variants. With more optimizer steps, every layout used the
regional extremes more often. The following numbers compare each
finalist with S3 at four starts of up to 200 steps each. Each group
has 18 selected fits. A selected fit can hit both regional limits.

| Layout | Holdout | Independent 512 | Regional exact / near | All flags | Reset travel | Fitted peak curvature |
|---|---:|---:|---:|---:|---:|---:|
| Original S3 | 0% | 0% | 17 / 20 | 68 | 0.182 EV | 27.92 |
| Peak CF QO β4 | +18.11% | +16.39% | 12 / 17 | 67 | 2.323 EV | 9.19 |
| Plateau CF QO β4 | +3315.39% | +3430.57% | 9 / 14 | 84 | 2.352 EV | 15.08 |
| Plateau AF QQ β6 | +22.19% | +20.83% | 11 / 13 | 79 | 2.358 EV | 15.98 |

The peak CF QO candidate has the strongest geometry. It ends exactly
at the peak, centers the upper bend and uses the full shadow interval.
It has 14 free constants. Both saturation controls stopped six times,
and all selected Shadow Contrast settings retained more than 5% travel.
Four additional flags appeared outside the regional controls. The
photographic pair in the diagnostic above accounted for a large part
of its holdout regression. The other 17 pairs averaged +3.12%.

All selected grades passed the numerical checks, but the wide starts
were unreliable even on S3. Of 36 wider starts per model, 29, 28, 29
and 28 respectively failed training feasibility. The centered plateau
also lost three local starts. On the difficult pair its three
lowest-error solutions failed the open round trip at a tolerance of
2 × 10⁻⁸. The surviving start scored 262.575 holdout ΔE² against
0.440 for S3. This one pair dominates its reported loss. The table
keeps the failed optimization visible and never substitutes a rejected
fit. The first priority for another study is reliable initialization
and recovery of feasible fits before judging a new Shadows destination.

### B08 against A02_1000

For each grade and weighting, divide the candidate’s ΔE² by A02_1000’s
ΔE² on the same chart and average the 18 percentage changes. Negative
values favor the candidate. All candidates retain their continuous
landmarks. The short round uses the archived two-start, 60-step A02
refit. Confirmation refits A02 with the same two local and two wider
Sobol draws as S3 and the challengers, up to 200 steps each. Both
rounds choose feasible settings using only training data. S3 remains
the reference for the design criteria.

| Four-start fit | Holdout vs matched A02 | Independent 512 vs matched A02 | Holdout wins | 512 wins |
|---|---:|---:|---:|---:|
| Original S3 | −4.37% | −7.56% | 12/18 | 17/18 |
| Peak CF QO β4 | +12.24% | +7.01% | 10/18 | 15/18 |
| Plateau AF QQ β6 | +16.26% | +11.36% | 6/18 | 13/18 |
| Plateau CF QO β4 | +3006.95% | +3090.65% | 12/18 | 16/18 |

All 18 selected A02 settings passed. The wider starts failed training
checks in 28 of 36 attempts, exactly as often as for Peak CF QO.
Both models chose a local start every time. Color Follows Contrast
hit a limit twice for A02. Peak’s Shadow and Highlight Saturation
each hit a limit six times. These are raw slider endpoints, counted
separately for each control.

In the photographic −2 EV 8547 to +2 EV 2383 case, holdout ΔE² was
0.484 for A02, 0.440 for S3, 1.640 for Peak CF QO and 262.575 for
Plateau CF QO. Excluding just this pair for diagnosis gives Peak
−1.07% on holdout and −6.98% on the independent chart compared with
matched A02. The table and the design decision retain it.

The original A02_1000 archive answers a separate question. How close
are the four-start fits to the standard after 64 starts of up to 1,500
steps? The chart digests, grade IDs, modes, retained validation counts
and validation file hashes match. The table includes the uniform
`ev0-rgc-8547` fit, which failed A02’s open round-trip and hue density
checks. All 18 selected fits passed for each of the four candidates.

| Four-start fit | Holdout vs archived A02 | Independent 512 vs archived A02 | Holdout wins | 512 wins |
|---|---:|---:|---:|---:|
| Original S3 | +6.18% | −0.66% | 4/18 | 9/18 |
| Peak CF QO β4 | +23.95% | +15.23% | 3/18 | 9/18 |
| Plateau AF QQ β6 | +28.24% | +19.49% | 1/18 | 7/18 |
| Plateau CF QO β4 | +3215.12% | +3301.92% | 2/18 | 9/18 |

### Reproduce B08

Use the frozen B07 study above. Set each checkpoint only after that
step has completed. The optional short report can be built at the
`replay` checkpoint with the `b08-short-study` target.

```bash
product=libraries/perceptual-grade-lut-fit
out=$product/results/control-study/b08
refs=(-c lut_fit.a02_frozen_1000=true -c lut_fit.b01_frozen=true -c lut_fit.b02_frozen=replay -c lut_fit.b03_frozen=replay -c lut_fit.b04_frozen=guards -c lut_fit.b05_frozen=replay -c lut_fit.b06_frozen=replay -c lut_fit.b07_frozen=replay)
frozen=false
for phase in screens placements fits trials replay long-fits long-trials long-replay; do
  buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
    -c lut_fit.b08_frozen="$frozen" "//$product:b08-$phase" --out "$out/$phase" || break
  frozen=$phase
done
refs+=(-c lut_fit.b08_frozen="$frozen")
for phase in constants shadow short-study study; do
  buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
    "//$product:b08-$phase" --out "$out/$phase" || break
done
buck2 --isolation-dir balance test --remote-only "${refs[@]}" \
  "//$product:b08_"{model,layout,audit,replay,metrics,constants,search,view,short_browser,browser}_tests
```

The final `study/summary.md` covers both budgets, the shadow probe,
all 17 constants and the 72 initial screens. The two self-contained
offline viewers are `short-study/index.html` and `study/index.html`.
Each uses the same two linear Rec.2020 photos, magnified shadow crops
and four ramps. The sweep previews visualize controls at reset and
at the fitted settings. Every scored pair and every independent start
is available in the control-limit grid. The JSON records retain the
full precision of each continuous placement.

## B09 · S3 travel and fade

B09 asks whether the B07 S3 controls can keep editing room on **every**
panel. The study keeps the continuous Tone and Toning destinations
independent. Regional Saturation has its own five landmarks and two
sliders. No coordinate is rounded. Blender and DCTL use their existing
models throughout this experiment.

### Source range and shape

Input Shadows uses a logarithmic source coordinate. The old floor of
0.01 nit leaves 0.182 EV below S3's neutral Shadows destination. Floors
of 0.0025, 0.00125 and 0.000625 nit add exactly two, three and four
stops, respectively. All four floor screens use identical destinations,
shadow shaping, saturation landmarks and physical starting settings.
The lower bound for Input Midtones is recomputed from the actual
Shadows source. Editing Shadows alone preserves the physical Midtones
setting until the minimum separation is reached.

A fifth fixed screen uses 0.00125 nit, puts the upper saturation endpoint
at peak and moves its bend to 0.90. This gives a 10% terminal fade and
reduces the largest guide curvature from 27.97 to 14.01. The other
layouts fit both halves of the highlight ramp subject to a 10% or 12.5%
minimum width, or place the upper bend at the midpoint. The minimum
does not determine the independently placed lower bend.

The regional plateau map adds `d u (1-u) / (1 + κ d (2u-1))` to saturation
`u` after the global saturation controls. Each side can have its own
skew κ and amplitude bound on |d|. A C² ramp scales this displacement.
The two ramps use disjoint lightness intervals and meet at neutral.
The map stays increasing, and the conjugate quadratic inverse applies
for all allowed skew values. Only Tone uses a numerical inverse.
The curvature check uses the largest displacement over all saturations,
then solves for curvature extrema within each ramp half. It also checks
the actual guides at 25%, 50% and 75% saturation against rendered rays.
A Tone interval can span an independent saturation bend. The JSON
records these inflections separately.

### Comparisons

The 46 individual screens include range changes, shadow compensation,
regional responses, alternate compression laws and removal or sharing
of selected controls. Twenty-four combinations cross the stronger
responses with range and control changes. Each uses 30 steps on 1,024
training pixels per pair, followed by full training scoring. Twelve
placements get up to 40 further steps on the full training split.
The ranking for placement uses only training information. The nominal
endpoint counts here are early indicators. The later decision uses
independent edits and rendered response.

The short round fits the 12 designs without penalties. Two of those
designs also get λ = 0.001, 0.005 and 0.02. Each penalty is the squared
distance into the outer tenth of the unit slider, divided by 0.1²,
summed over the participating controls and multiplied by λ and that
pair's A02_1000 training loss. The cost is zero at reset. Each penalized
model uses the same landmarks and initial settings as its raw parent.
Only the optimizer and the training choice of start use the penalty.
All reported errors and inward edits use the actual pixel loss.

Two local starts get up to 60 steps each. Four challengers and fresh
S3 and B08 Peak CF-QO references get the same local starts plus the
two wider Sobol draws at 25% and 50% of their original offsets from
reset, with a 200-step cap. Moderation happens in the original box
before mapping to the wider ranges. The reference for the short round
uses the original matching B08 two-start trials. Both rounds re-audit
the reference settings using B09's definition of travel.

The zero target counts an active, non-neutral control once per selected
grade and weighting if any of the following hold.

- Its position is within 10⁻⁶ of an endpoint.
- An independent edit is blocked in either direction by coupling,
  a Warp constraint or an exhausted response.
- It reaches or crosses a former S3 limit on a widened axis and
  has less than 5% remaining in that direction in position, isolated
  stage response or chart response.

For each selected fit, the audit measures integrated RMS movement
on both sides of the actual setting. It checks whole-stage probes
and rendered UCS on a deterministic chart sample. A suspected
depleted old crossing or dead chart direction gets a full retained
chart check when motion is physically available. Confirmation also
checks every apparently passing old crossing on the full retained chart.
The audit records missing chart coverage separately. Deliberate neutral
endpoints and bypassed controls are exempt. Near-only counts exclude
exhausted controls.
The diagnostic inward move changes one control by up to 5% of its
slider and rescores the whole retained chart with no refit. The JSON
also includes every optimizer start, rejection, shared geometry limit,
and omitted-start comparison.

A candidate must pass all 18 selected fits and the reset checks.
Open round-trip error must stay within 2×10⁻⁸. Input Shadows needs
at least 2 EV down from neutral, preferably 3. Terminal fade must be
at least 10% of the lightness axis. Curvature must be at most 20,
preferably 15. Against matched S3, mean paired holdout ΔE² may rise
by at most 5% overall and on the nine photographic pairs. The worst
single pair may rise by at most 20%. The independent 512 chart has
no vote. A design failing any gate remains diagnostic only.

### B09 results

**No design met the zero-exhaustion target.** All 72 selected challenger
fits passed the numerical and curve checks. B09-024 and B09-043 also
met the accuracy, travel, fade and curvature requirements. B09-024 had
the lowest mean holdout error and fewer exhausted controls than B09-043.

The four-start comparison below reports changes in paired ΔE² relative
to the matched S3 fit. Lower is better. Flags count control and fit
combinations across all six panels. The archived B08 comparison counted
68 flags for S3. With the new starts and audit, S3 has 70 exact stops
and four blocked Output Magenta Threshold directions.

| Design | Holdout | Photo | Worst pair | Independent 512 | Flags | EV down | Terminal fade | Peak curvature |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B07 S3 | 0% | 0% | 0% | 0% | 74 | 0.182 | 5.01% | 27.97 |
| B08 Peak CF-QO | +2.49% | +3.87% | +14.16% | +3.24% | 64 | 2.323 | 16.74% | 9.37 |
| B09-024 | −0.72% | −0.69% | +7.90% | +2.81% | 63 | 3.079 | 11.59% | 15.82 |
| B09-043 | −0.64% | −1.43% | +12.65% | +5.74% | 70 | 3.069 | 10.00% | 13.74 |
| B09-105 | +5.15% | +14.72% | +37.75% | +8.14% | 31 | 3.110 | 16.37% | 12.19 |
| B09-057 | +6.90% | +16.83% | +52.39% | +11.06% | 58 | 3.110 | 16.37% | 12.19 |

Lowering the Input Shadows floor to 0.00125 nit alone gave S3 3.182 EV
down from neutral. Replaying all 18 original physical settings changed
XYZ by at most 5.77×10⁻¹⁵. Moving the upper saturation bend to 0.90
and its endpoint to 1 as well gave B09-004 a 10% fade and peak curvature
of 14.01. Holdout rose 0.33% on average and 3.03% at worst. This
comparison held the settings fixed. B09-004 did not reach confirmation.

B09-024 kept the S3 shadow controls and used κ = 0.5 and |d| ≤ 1.2 on
each regional saturation ramp. Neither Input Shadows nor Shadow Contrast
ran out of travel in any selected fit. Appearance accounted for 28 of
the 63 flags and Warp for 20. Moving Saturation inward by 5% of its
range raised holdout by a median 15.02% across its six flagged fits.
The same probe on Output Limit cost only 0.09% across five fits.

B09-105 added a travel penalty of λ = 0.02 to B09-057. This removed
27 flags and reduced mean holdout error by 1.35% relative to its parent,
but missed all three accuracy targets against S3. Five settings hit an
exact stop and 30 had too little travel or response beyond a former
limit. Four met both conditions. Of the 31 flags across 16 fits, 16
were in Warp and ten in Appearance.

The compression inverse now uses the common transition value at the
intersection of the saturation knee and the lightness transition.
Regression tests cover the three previously failing starts and the
adjacent floating-point values. The confirmation still rejected 54 of
288 challenger starts, including 45 from the widest draw. One B09-024
start reached −100% YB Spread, which collapsed a color direction onto
white and made the Linear matrix singular. That start was excluded. The
endpoint remains a design issue.

### B09-024 and A02_1000

The optional comparison refits the fixed A02_1000 model with the same
four Sobol rows and 200-step limit as B09-024. Each model uses its own
control coordinates. The two wider draws use 25% and 50% of their
offsets from reset. The A02 confirmation in B08 used the full offsets.
The comparison keeps the selected B09-024 settings frozen and has no
effect on the B09 ranking.

| Control | A02_1000 | B09-024 |
|---|---|---|
| Open / display controls | 62 / 66 | 63 / 67 |
| Input Shadows floor | 0.01 nit | 0.00125 nit |
| Downward travel from reset | 4.31 EV | 3.08 EV |
| Tone Shadows / Midtones / Highlights in nits | 0.19824 / 50.75 / 1,000 | 0.01056 / 62.12 / 436.51 |
| Toning Highlights | Shared with Tone | Independent at 440.14 nits |
| Contrast | Tangent and Shadow Contrast | Midtone Contrast and local Shadow Contrast |
| Lightness-dependent saturation | Color Follows Contrast | Independent Shadow and Highlight Saturation |
| Tone inverse | Algebraic | Numerical for the local shadow edit |

Both models passed all 18 numerical checks. The following changes
average B09-024’s percentage difference from A02_1000 within each
grade and weighting. Negative changes favor B09-024.

| Matched fits | Holdout | B09 wins | Independent 512 | B09 wins |
|---|---:|---:|---:|---:|
| All | +0.02% | 10/18 | −1.19% | 12/18 |
| Photographic | +0.12% | 5/9 | −0.64% | 6/9 |
| Uniform | −0.08% | 5/9 | −1.75% | 6/9 |

The paired report counts exact non-neutral slider stops the same way
for both models. A02_1000 had 52 across 16 fits. B09-024 had 58
across all 18. Color Follows Contrast hit a stop three times. Shadow
and Highlight Saturation hit stops three and six times respectively.
Neither model hit an Input Shadows or Shadow Contrast stop. The B09
audit also checks blocked edits and remaining response beyond former
limits. Its 63 flags for B09-024 are a separate measure.

Against the archived 64-start A02_1000 fits with a 1,500-step cap,
the same B09 settings scored +4.19% on holdout and +0.26% on the
independent chart. Excluding the one pair where archived A02 failed
numerical checks (uniform `ev0-rgc-8547`) gives +3.93% and −0.40%.

### Reproduce B09

Use the archived B08 short and confirmation studies. Each frozen flag
refers to a completed checkpoint under `results/control-study/b09`.
The two reference replays use the same nine grades as the challengers.

```bash
(
  set -e
  product=libraries/perceptual-grade-lut-fit
  out=$product/results/control-study/b09
  refs=(-c lut_fit.a02_frozen_1000=true -c lut_fit.b01_frozen=true -c lut_fit.b02_frozen=replay -c lut_fit.b03_frozen=replay -c lut_fit.b04_frozen=guards -c lut_fit.b05_frozen=replay -c lut_fit.b06_frozen=replay -c lut_fit.b07_frozen=replay -c lut_fit.b08_frozen=long-replay)
  frozen=false
  build_b09_phase() {
    buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
      -c lut_fit.b09_frozen="$frozen" "//$product:b09-$1" --out "$out/$1"
  }
  build_b09_phase refs-replay
  refs+=(-c lut_fit.b09_refs=true)
  build_b09_phase short-refs
  build_b09_phase long-refs
  refs+=(-c lut_fit.b09_short_refs=true -c lut_fit.b09_long_refs=true)
  for phase in singles cross placements fits trials replay long-fits long-trials long-replay; do
    build_b09_phase "$phase"
    frozen=$phase
  done
  build_b09_phase short-study
  build_b09_phase study
  # Optional matched A02_1000 comparison and offline viewer
  build_b09_phase a02-replay
  build_b09_phase a02-comparison
  buck2 --isolation-dir balance test --remote-only "${refs[@]}" -c lut_fit.b09_frozen="$frozen" \
    "//$product:b09_"{model,layout,fit,compression,audit,report,browser_fixture,short_browser,browser,a02_browser}_tests
)
```

Open `short-study/index.html` or `study/index.html` offline to switch
between designs, grades and weightings. Each publication includes a
`summary.md` and a full-precision `report.json`. The latter preserves
the control sweeps, training and replay diagnostics and settings
used to render every preview.

Open `a02-comparison/index.html` to see both models alongside each
other on the same grades. The paired scores and exact slider stops
are available in `a02-comparison/report.json`.

## B10 · Continuous fit before rounding

B10 starts with B09-024. The regional saturation high endpoint stays at
the Tone peak and the local Shadow Contrast edit uses the whole shadow
interval. The other 15 coordinates remain free. Tone, Toning and the
regional saturation bends each have independent locations. The placement
step first checks that the new controls reproduce all 18 sets of B09-024
physical coefficients, then optimizes the shared coordinates and grade
settings together for up to 40 iterations on training pixels.

The Linear controls use positive CR and YB radii from 0.04 to 2.5, a
common rotation of ±90° and a separation offset of ±50°. This prevents
both a zero radius and parallel axes. Compression Density is a signed
fraction of the safe slope at the current Knee. Moving Knee preserves
that fraction. The slope magnitude is at most 2 and the magnitude of
its product with the decoded Knee is at most 0.9. Only Tone requires a
numerical inverse.

Global Saturation spans ±3 stops, Warp Exposure spans ±2 stops and Warp
Neutral Protection spans 0.008 to 1.5 on a logarithmic scale. Two
placements compare regional saturation amplitudes of ±1.5 and ±1.6,
both with κ = 0.5. A soft training cost increases near the ends of the
slider ranges. The solver can still select any feasible endpoint. Each
reported loss uses the original pixel metric with the cost removed.

The two warm starts come from the transported B09-024 settings and the
joint placement settings. They are diagnostics with a 60-step cap. The
independent comparison uses the same four Sobol starts and 200-step cap
as B09-024 and the matched A02_1000 run. It tests every active crossing
of a widened limit on all retained pixels unless the slider is already
at a stop or blocked. Other controls use a 256-pixel sample with a full
recheck for a missing direction. Each report preserves the continuous
coordinates, separate counts of nearby settings and actual exhaustion,
and sensitivity to dropping a start.

The first four-start runs use two local draws and 25% and 50% of the
offsets of Sobol rows 4 and 5. The last draw projects onto the safe
Linear separation limit in both modes. B10-004 passed the accuracy
checks but retained six exhaustion flags. Three came from low Neutral
Protection, one from Compression Density and two from neighboring
Warp handles nearly meeting. Dropping start 2 raised mean holdout loss
by 21.83%.

The second set of placements changes the soft curvature target from
15 to 13. B10-005 through B10-008 also charge for small gaps between
adjacent Warp hues and for using ranges with little remaining response
in the first runs. The extra cost for a high Magenta Threshold fades
to zero at the Output bypass. All these costs apply only during fitting.
The eligibility checks still use the original limits and measure the
remaining response of each selected grade.

| Run | Design | Regional amplitude | Travel weight | Initial settings |
|---|---|---:|---:|---|
| guarded | B10-006 | ±1.6 | 0.004 | Original four draws |
| moderated | B10-005 | ±1.5 | 0.004 | Revised four draws |
| moderated | B10-007 | ±1.6 | 0.004 | Revised four draws |
| moderated | B10-008 | ±1.6 | 0.008 | Revised four draws |

The revised starts use 20% of the offset of Sobol row 4, local row 1,
25% of row 4 and 12.5% of row 5, in that order. They use no previous
grade solution. The paired B10-006 and B10-007 runs isolate this change.
The revised starts have the same iteration budget as the references
but use different starting points. The holdout has informed several
rounds of design. The results remain exploratory.

For the rounding review the report checks all three accuracy references
and keeps any numerical or travel failure visible. It also calls out
placement limits, missing chart response, less than 1% independent
slider travel, less than 3 EV of downward shadow travel, curvature
above 15 and more than 5% mean holdout increase when omitting one
start. The two continuous bend intervals assume fixed neighboring
landmarks. No snapping or search over discrete values takes place.

### B10-008 results

B10-008 is the only design that passed the review. All 18 fits passed
the numerical and shape checks. The largest open round-trip error was
3.50×10⁻¹⁰. The saturation guides had zero measured overshoot or
wrong-way bending within their own intervals. All 18 fits had at least
one inflection inside a Tone interval because the two sets of landmarks
move independently.

| Reference | Mean holdout | Photo holdout | Worst pair | Independent 512 |
|---|---:|---:|---:|---:|
| B09-024 | −0.33% | +1.52% | +7.13% | −2.72% |
| B07 S3 | −1.06% | +0.81% | +9.19% | −0.16% |
| A02_1000 | −0.28% | +1.62% | +14.62% | −4.55% |

Raw ΔE² changes are averaged across the grade and weighting pairs.
Lower is better. B10-008 beat B09-024 in seven of 18 holdout pairs.
The overall gain came from the uniform fits. The largest increase
against A02_1000 was photographic `ev0-rgc-8547-ev0-rgc-2383fix`.
All 72 starts passed training screens and all used the full 200 steps.
Omitting any one raised mean holdout loss by at most 1.03%.

The 1,190 active settings included zero exact stops, zero blocked edits
and zero depleted former limits. Of 56 nearby settings, nine were
within 5% of a position limit. The least remaining position travel was
1.50% toward zero Compression Strength. All 18 Input Highlights settings
were near one end of the isolated response, three on the rendered chart
and one by position. Across 28 crossings of earlier limits, the smallest
remaining chart response was 5.33% for Warp Neutral Protection on
uniform `ev0-rgc-5219`. B10-007 had 4.39% on this same check. The two
unpenalized pilot layouts each had 50 flags in the warm study. Keeping
travel available depends on the training cost.

Input Shadows has 3.323 EV below reset. Terminal fade is 17.53% and
full-strength curvature peaks at 13.846. No free coordinate hit a
placement bound. The upper saturation bend can move only within
0.801479–0.838229 at the preferred curvature ceiling with the current
neighbors. Recompute that interval and recheck the 5% response floor
when changing landmarks. The full continuous settings are in
`results/control-study/b10/moderated/report.json` under
`models.B10-008.coordinates`. The individual grades and all four starts
are in `results/control-study/b10/moderated-replay/8.json`.

### Reproduce B10

First finish B09 including the matched A02 replay. From the repository root run

```bash
(
  set -e
  product=libraries/perceptual-grade-lut-fit
  out=$product/results/control-study/b10
  refs=(-c lut_fit.a02_frozen_1000=true -c lut_fit.b01_frozen=true -c lut_fit.b02_frozen=replay -c lut_fit.b03_frozen=replay -c lut_fit.b04_frozen=guards -c lut_fit.b05_frozen=replay -c lut_fit.b06_frozen=replay -c lut_fit.b07_frozen=replay -c lut_fit.b08_frozen=long-replay -c lut_fit.b09_frozen=long-replay -c lut_fit.b09_refs=true -c lut_fit.b09_short_refs=true -c lut_fit.b09_long_refs=true)
  build_b10_phase() {
    buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
      -c lut_fit.b10_frozen="$1" "//$product:b10-$2" --out "$out/$2"
  }
  build_b10_phase false placements
  build_b10_phase false curvature
  for study in warm cold guarded moderated; do
    build_b10_phase placements "$study-replay"
    build_b10_phase "$study-replay" "$study"
  done
  buck2 --isolation-dir balance test --remote-only "${refs[@]}" -c lut_fit.b10_frozen=placements \
    "//$product:b10_"{model,report}_tests
)
```

## B12 · Forward-only node Output

B12 keeps the 60 open controls of B10-008 that precede or follow the
compression shoulder. The open Grade applies Linear, Warp Hue and Density,
Tone, Regional Saturation, Black Level, Toning, Saturation Contrast,
Saturation and finally Warp Exposure. Only Tone needs a numerical inverse.

The consuming node applies an optional Output once to the final signed
perceptual coordinates. The fitter and archived comparisons below use
`OutputSettings` with Chroma Compression Strength, Saturation Knee and
Compression Density. To shape the knee and limit together, pass
`CapacityOutputSettings` instead. Both support `clip_negative`, which
defaults to false and clamps negative AP1 channels to zero after conversion
back to RGB when enabled. This switch leaves HDR values above one intact.

Use `b12_model.evaluate_stack` with AP1 pixels, the continuous design and
a sequence of pairs of optimizer coordinates and inverse flags. The fitter
keeps the historical vector indices so that Sobol draws still match. Every
entry uses only the open mask. An empty sequence can still receive Output.
Inverting a stack reverses entry order and flips directions. Requesting an
inverse with Output raises an error. The report stores physical Grade and
node settings separately under `models[code].settings[grade][weight]`.

### Capacity-based Output

The offline comparison shows the archived B12-001 shoulder and editable
Capacity on the same hue slice. The selected HDR range changes the axes
and sample sliders. It never limits the model's chroma. The right panel
starts at full Strength and Density 0.25 to make the effect visible.
**Reset output** restores the defaults below.

Build the comparison from the repository root. With the B12 study report
in `results/control-study/b12/study/report.json`, add
`-c lut_fit.b12_compare=true` to both commands to load all 14 fitted
settings. Without the report the left panel shows a labeled example.

```bash
buck2 build --remote-only //products/perceptual-grade-blender:capacity_comparison --out /tmp/b12-capacity.html
buck2 test --remote-only //products/perceptual-grade-blender/tests:capacity_comparison
```

Both panels use the B12-001 shadow transition and Density range. With the
report, the left panel loads the photographic or uniform Output fit for
each of the seven ACES looks. The two XYZ looks bypass Output.
The panels isolate the shoulder on a common chart sample without refitting
either model.
The AP1 outline on the left is a guide. B12-001 computes the intersection
of the Density path and its equal-saturation knee analytically.

| Storage for Output | B12-001 | Capacity |
|---|---:|---:|
| Shared capacity atlas | 0 B | 528,384 B (129 × 1024 float32) |
| Numeric settings per node, packed as float32 | 3 × 4 B | 5 × 4 B |

These figures exclude the common clip switch, open Grade controls, runtime
object overhead and preview data. All nodes can share one atlas.

To reproduce the editable example at the AP1 boundary, use these settings.

```python
from color_tools.perceptual_grade_lut_fit import b12_model

output = b12_model.CapacityOutputSettings(
    compression_strength=1.,
    compression_knee=.65,
    compression_limit=1.,
    compression_transition=1.,
    compression_density=.25,
)
result = b12_model.evaluate_stack(rgb, design, entries, output=output)
```

| Control | Default | Range | Effect |
|---|---:|---|---|
| Strength | 0 | 0 to 1 | Blend from unchanged chroma to the full shoulder. |
| Knee | 0.65 | 0 ≤ Knee < Limit | Start compressing at Knee times the local scale. |
| Limit | 1 | Knee < Limit ≤ 2 | Set the full-strength asymptote as a multiple of the same scale. |
| Transition | 1 | 0 to 1 | Interpolate the shape of both contours at the incoming hue and lightness. |
| Density | 0 | −1 to 1 | Steer lightness along the signed B12 compression slope. |

Let `j = |J_A|`, `h` be hue in degrees and `t` be Transition. The scale
is `(1 − t) j + t capacity(h, j)`. At zero, Knee and Limit are ratios of
chroma to absolute lightness. At one, the contours follow the first zero
channel in linear ACEScg at the incoming hue and absolute lightness.
Capacity is positive at every nonzero lightness. Both signs use the same
boundary, with the sign preserved on output.

For local thresholds K and L, chroma C at or below K passes through.
Above K, the full shoulder maps excess `x = C − K` to
`x / (1 + √(x / (L − K)))²` and adds K back. A collapsed contour
removes all chroma at full strength. Partial strength can exceed L.
The shoulder preserves hue wherever chroma remains. Density uses the
existing design bound for the equal-saturation knee, independent of
Transition. It preserves `F(j) − slope × C` on the reciprocal shadow
axis and keeps the sign of J_A, including the zero plane. Positive
Density reduces j as chroma falls. Negative Density increases it.
The thresholds stay fixed during this lightness change.

The reference is the cone of nonnegative AP1 values with no upper bound.
The chart uses 203-nit reference white. The Stack LUT endpoint of 1024
does not enter the Output equations. Scaling a single reference slice by
exposure would miss the changing hue and relative capacity of AP1 primaries
through the nonlinear response and its open highlight extension.

At fixed hue and lightness, `b12_cone.boundary` bisects the chroma ray
from neutral to its first zero cone response, looking for the first AP1
channel to reach zero. The search uses the inverse open response, including
the linear continuation of its power above response magnitude 200. Let
`r = (AW / 3.05) (j / 100)^(1 / GAMMA)`. The table stores `C / r` at
1024 periodic hues and 129 evenly spaced values of `u = r / (r + 200)`.
The limiting ratios at black and infinity are identical. At runtime
`b12_capacity.capacity(hue, ja)` multiplies the bilinearly interpolated
ratio by `r`. No per-pixel root search is required.

The generator writes `accuracy.json` alongside `ap1_cone.npy`. The table
below compares interpolated chroma to direct crossings or known primary
chromas. The primary check spans linear AP1 values from 10⁻⁸ to 10¹⁸.

| Samples | Count | p99 relative error | Maximum relative error |
|---|---:|---:|---:|
| Cell centers | 131,072 | 0.1837% | 1.3172% |
| Random hue and compact response | 65,536 | 0.0889% | 0.9500% |
| AP1 primaries | 3,075 | 0.5775% | 1.4796% |

The worst primary sample was near blue at hue 270.23° and J_A 1549.29.
Direct bisection there and across all sampled primaries agreed with the
known chroma within 1.83 × 10⁻¹¹ relative error. These are sampled results.
The largest observed overestimate was 0.257%. Interpolation and the Density
shift can leave negative AP1 channels even with Strength, Transition and
Limit at one. Use Clip Negative if nonnegative linear AP1 is required.

```bash
buck2 build --remote-only //products/perceptual-grade-blender:capacity_accuracy --out /tmp/b12-capacity-accuracy.json
```

### Why test the inverse first

With positive square-root Strength s, the original shoulder maps excess
chroma x to x / (1 + s √(x / 100))². Its range ends below 100 / s².
For example, at maximum strength, excess chroma of 12.5 or greater cannot
be inverted. Forward followed by inverse only samples reachable targets.
The independent test starts from a target, applies the open inverse and
then tries to reconstruct the target. It counts unreachable samples,
other nonfinite results and finite reconstruction failures separately.

Each fit receives the same 65³ AP1 vertices as the Blender CPU Stack
baker, including the float32 rounding of the log-spaced axis from zero
to 1024. The remaining probes include all 256² chart pixels, an 11³
signed grid and 4,096 signed Sobol colors. Mixed-direction stacks use
both signed sets and the next grade in alphabetical order at the same
weighting. The study evaluates the model in float64. It measures the
equations at Stack vertices, without LUT interpolation or GPU arithmetic.

The inverse-first tolerance is the larger of 3 × 10⁻⁵ and 10⁻⁴ times
the target's maximum absolute channel. The report also shows strict
normalized errors at 2 × 10⁻⁸. This stricter bound remains a requirement
for forward-then-inverse checks. Output is tested separately for finite
values and gradients, unchanged pixels below the knee, hue preservation,
the density path and signed lightness.

### Short continuous comparison

The fixed-setting comparison starts from the archived B10-008 solutions.
It removes the RGB limiter alone, moves the chroma shoulder after Warp
Exposure and also measures a complete Output bypass. Exposure uses
saturation-dependent neutral protection, so changing the order can change
both the chroma and lightness of a pixel.

The three short fits use the first two moderated B10 draws (20% along
Sobol row 4 and local row 1), a 60-step limit per start and the same
0.008 travel weight. Each of the nine looks uses both photographic and
uniform weights. B12-000 retains the B10-008 landmarks. B12-001 places all
15 continuous constants independently in a joint training fit with up to
40 iterations before fitting the same cold starts. No landmark is rounded.
The two scene-linear XYZ looks bypass Output. The seven ACES looks use
the three numeric Output controls, followed by the existing ACES view
transform with its own input clipping. The optional AP1 clip stays off.

The comparison uses raw paired losses after training selection. The two
archived references use four starts and 200 steps. The independent 512
chart is descriptive. Inverse coverage, strict forward checks, smooth
guides, shadow headroom, fade, curvature and control travel determine
eligibility. Accuracy orders the eligible layouts and has no rejection
threshold. A short fit cannot establish convergence.

### B12 short results

Both B12 designs reconstructed all 6,318,270 inverse-first targets per
design at Blender's tolerance. On the 65³ grid, 2,492,019 of 4,943,250
targets were outside the short B10 shoulder and another 12,490 exceeded
the reconstruction tolerance. The archived B10-008 fit failed 57.53% of
the grid. These percentages describe uniformly counted LUT vertices,
whose distribution differs from a photograph.

| Design | Grid failures | Strict inverse-first failures across all probes | Mean holdout | ACES | XYZ | Independent 512 |
|---|---:|---:|---:|---:|---:|---:|
| B10-008 short | 50.67% | 2,711,440 | reference | reference | reference | reference |
| B12-000 | 0% | 206 | +3.04% | +2.64% | +4.43% | +3.46% |
| B12-001 | 0% | 36 | +2.54% | +3.56% | −1.02% | +0.11% |

Each percentage change averages paired raw ΔE² ratios relative to
the matched short B10 run. All 54 fitted settings passed the original
forward-then-inverse tests. B12-001's strict inverse-first exceptions
were 19 grid vertices and 17 mixed Stack targets. Its maximum residual
used less than 1.16% of Blender's tolerance across all groups.

Neither design passed the zero-exhaustion requirement. Both retained
slider travel on every active control, but Magenta Warp Exposure had
less than 5% of its isolated response left in the photographic
`ev0-rgc-8547` fit. B12-000 retained 2.71% and B12-001 retained 3.70%.
Moving that slider inward by 5% of its range in B12-001 reduced both
training and holdout loss. All starts reached 60 steps, and omitting
the first start raised B12-001 mean holdout loss by 113.13%. Treat these
short-run results as exploratory. No design was selected for rounding.

### Reproduce B12

After completing B10, run from the repository root. Each phase consumes
the preceding saved artifacts. The final report and paired measurements
are in `results/control-study/b12/study/`.

```bash
(
  set -e
  product=libraries/perceptual-grade-lut-fit
  out=$product/results/control-study/b12
  refs=(-c lut_fit.a02_frozen_1000=true -c lut_fit.b01_frozen=true -c lut_fit.b02_frozen=replay -c lut_fit.b03_frozen=replay -c lut_fit.b04_frozen=guards -c lut_fit.b05_frozen=replay -c lut_fit.b06_frozen=replay -c lut_fit.b07_frozen=replay -c lut_fit.b08_frozen=long-replay -c lut_fit.b09_frozen=long-replay -c lut_fit.b09_refs=true -c lut_fit.b09_short_refs=true -c lut_fit.b09_long_refs=true -c lut_fit.b10_frozen=placements)
  build_b12_phase() {
    buck2 --isolation-dir balance build --remote-only "${refs[@]}" \
      -c lut_fit.b12_frozen="$1" "//$product:b12-$2" --out "$out/$2"
  }
  build_b12_phase source ablation
  build_b12_phase source selection
  build_b12_phase selection fits
  build_b12_phase fits trials
  build_b12_phase trials replay
  build_b12_phase replay coverage
  build_b12_phase coverage study
  buck2 --isolation-dir balance test --remote-only "${refs[@]}" \
    "//$product:b12_"{capacity,browser,model,checks,coverage,report}_tests
)
```

## B13 · Tone families in the Blender preview

B13 crosses two interpolants with two White tangents. All four curves
interpolate the anchors. Shadow Contrast and Midtone Contrast each multiply
one local PCHIP tangent by `2^stops`, from −3 through +3 stops.

| Curve | Interpolant | White tangent |
| --- | --- | --- |
| T12 | Rational quadratic | Geometric mean of adjacent secants |
| T9 | Rational quadratic | PCHIP |
| T13 | Integrated cubic transitions | PCHIP |
| T12_C2 | Integrated cubic transitions | Geometric mean of adjacent secants |

Each family starts from the B12-001 training winners. A 40-step joint fit
adjusts three shared Tone destinations in raw neutral J_A and the sliders of
each grade. White stays at 203 nits. The B12-001 stage order, Toning landmarks,
Regional Saturation levels and its 127.26203107128542 J_A lightness axis stay
fixed. The Tone peak can move independently.

After placement, all families use the intersection of the four input EV
ranges. The minimum gap from Shadows to Midtones is 0.1 J_A in every family
at the same EV settings. Two matched cold starts per objective run for up to
60 steps each. The Grade travel penalty has weight 0.008. The solver selects
by penalized training loss and reports raw squared perceptual error on the
training half, holdout half and independent 512 chart.

The main comparison uses 60 Grade controls across nine grades and photo
and uniform weights. The seven display grades also fit five Capacity Output
controls with Clip Negative off. A companion run fixes Transition at one
and refits the other four Output controls on those same 14 objectives.
For both runs the solver reserves a minimum gap of 0.00001 between Knee
and Limit. Percentage comparisons average paired relative loss changes.
Remaining travel measures independent slider position, including limits
imposed by neighboring controls. Response along the slider is a separate
measurement. The round trip covers the open Grade forward then inverse.

The short fits with free Transition yielded these mean paired changes
relative to T12. A negative value indicates lower loss.

| Curve | Photo holdout | Uniform holdout | Combined holdout | Independent | Holdout wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| T9 | −0.23% | +0.27% | +0.02% | −1.79% | 10/18 |
| T13 | −3.21% | −0.39% | −1.80% | −1.09% | 12/18 |
| T12_C2 | −5.66% | −0.42% | −3.04% | −4.09% | 15/18 |

T12_C2 led on both combined comparisons. Its largest holdout regression
was +11.63% on the uniform `ev0-rgc-8547` fit. No fitted Grade slider hit
an active endpoint. T9 placed the shared Shadows destination at the 0.01-nit
floor. Output still reached active endpoints in every family. T12_C2 had
five Transition hits, two Density hits and three Knee/Limit collisions,
each of which blocked one direction on both controls. Fixing Transition
at one changed its matched display holdout by +0.18% and independent
loss by −1.99%. These short runs leave the choice of default provisional.

With the source photos, chart returns and B12 training fits in
`results/control-study/b12/fits/2/`, generate the data and illustrated
comparison from the repository root.

```bash
buck2 build --remote-only --show-output -c lut_fit.b13_compare=true \
  '//libraries/perceptual-grade-lut-fit:b13-study[result]' \
  //products/perceptual-grade-blender/tools/reports:tone_comparison
```

## B14 · Toe Slope at black

The [B14-T14 experiment](src/b14_model.py) removes the Shadows knot and
Input Shadows. This name is local to B14. The older B04 family numbered 14
still uses its original integrated curve.

Tone now interpolates Black, Midtones, White and Highlights with three
monotone rational quadratics. Let the secant slopes be `p, q, r` and the
first two input widths be `a, b`. The endpoint derivatives are

| Knot | Slope |
| --- | --- |
| Black | `p × 2^ToeSlope` |
| Midtones | `3(a+b) / ((a+2b)/p + (2a+b)/q) × 2^MidtoneContrast` |
| White | `sqrt(qr)` |
| Highlights | `r`, continued linearly above the knot |

Toe Slope uses ±3 stops. At positive settings the curve leaves black
faster while preserving the Midtones destination and tangent. Black Level
remains a separate later edit. There are 59 open Grade controls. Capacity
still runs once at forward Output with five numeric controls on ACES looks.
The solver keeps the historical vector layout for matched starts. It masks
the old Input Shadows slot and drops the old knot before computing any
widths or tangents. The inherited B12 shadow geometry fields are inactive.

The matched run retains B13-T12’s Midtones and Highlights. The second run
fits only these two shared destinations continuously with a 40-step joint
training fit. Both use the same two starts, 60-iteration ceiling, 0.008
Grade travel cost, B12-001 non-Tone constants and 203-nit White as B13.
The refitted EV ranges intersect the B13 box with the new physical limits.
The report records the actual starting offsets, paired holdout changes,
independent chart scores and brightness response overlap for each design.

With the same B12 training archive, photos and charts as B13, generate the
study and the interactive comparison from the repository root.

```bash
buck2 build --remote-only --show-output \
  '//libraries/perceptual-grade-lut-fit:b14-study[summary]' \
  '//libraries/perceptual-grade-lut-fit:b14-study[result]' \
  '//libraries/perceptual-grade-lut-fit:b14-view[html]'
```

### B14 short fit results

These are mean paired loss changes relative to B13-T12 with free Transition.
Positive values indicate a worse fit. All 18 pairs use the same starting
Midtones and Highlights offsets within 10⁻¹⁰ EV. Both placement runs
reached their iteration limits.

| Curve | Photo holdout | Uniform holdout | Combined holdout | Independent | Holdout wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| T14 at T12 destinations | +14.46% | −0.93% | +6.76% | +6.69% | 5/18 |
| T14 at 63.636 and 334.902 nits | +15.09% | −0.32% | +7.39% | +7.32% | 4/18 |

Keep T12 as the baseline. In the refitted T14 run all 18 pairs used
negative Toe Slope, with a median of −2.56 stops. Six were within 5%
of the lower bound, all on photo-weighted negative-plus-print looks.
The largest regression was +60.60% on the photo-weighted
`evm2-rgc-8547-evp2-rgc-2383fix` holdout and +54.42% on its independent
chart. Fixing Transition at 1 yielded a +15.86% holdout loss change
against T12 on the 14 matched ACES pairs.

On neutral ramps after Tone and Black Level, the mean absolute cosine
between the slope control and Black Level rose from 0.640 to 0.814.
No open Grade slider hit a non-default endpoint. Output still reached
limits, and all sampled open forward-then-inverse checks passed.

## B15 · Low Midtones and the location of Shadow Contrast

[B15](src/b15_model.py) replaces Input Shadows with Input Low Midtones.
Every candidate has five adjustable Tone controls and 60 open Grade
controls. The three movable inputs are Low Midtones, Midtones and
Highlights. Two contrast adjustments scale the tangent at the knot
listed below and at Midtones by `2^stops` over ±3 stops.

| Curve | Low contrast control | Extra constraint |
| --- | --- | --- |
| T15 | Toe Slope at Black | Automatic Low Midtones tangent |
| T16 | Shadow Contrast at Shadows | Shared Shadows input equals its destination in every fit |
| T17 | Contrast at Low Midtones | Same interpolant as T12 with a raised first destination |
| T17 matched | Contrast at Low Midtones | Inherits the three destinations fitted for T15 |

Each curve uses T12’s monotone rational quadratics and analytic inverse,
PCHIP interior tangents, geometric mean at White and a linear highlight
tail. Black starts with the first secant. T16 inserts a visible knot below
Low Midtones. Its first secant is always one. No model places a slope
adjustment between landmarks.

The [continuous placement](src/b15_place.py) starts at −4, −1.6 and +0.65
EV relative to 203-nit White. T16 starts its additional knot at −8 EV.
Low Midtones can move between 203/64 and 50 nits and T16’s fixed Shadows
between 0.01 and 203/128 nits. These search bounds keep the two roles
distinct. Inverting each archived B12-001 training curve at the new
destinations seeds the three inputs. Each family then fits the shared
destinations and individual Grade controls jointly for up to 40 steps.
Toning, Regional Saturation and the cone Capacity model stay as in B13.

The [per-grade fits](src/b15_fit.py) use two starts, a 60-iteration
limit and the same 0.008 travel penalty as B13. Directly transferring
the old Input Shadows offsets of +2.08 or +8.01 stops could force the
new first input through Midtones. For all curves including T12, both
starts use zero EV on the first input. The first start retains B13’s
initial Midtones and Highlights edits. The second sets all three
inputs to zero EV. The report checks for any starting offset mismatch
and also compares with the historical B13-T12 winners. All B15
variants use the physical input ranges of 0.00125–50, 0.1–202.4 and
203.6–10000 nits with at least 0.1 Jₐ between neighboring inputs.
T16 also requires this spacing above fixed Shadows. The T12 reference
retains the B13 common EV limits. The matched T15 and T17 comparison
holds both the positions and the input ranges constant. The Grade travel
cost operates on normalized controls, so a change in range can also
change the cost for a given physical edit.

The [report](src/b15_report.py) measures loss, independent travel,
open Grade round trips and sensitivity on a neutral ramp. It projects
the response to each low control onto the other low control, Midtone
Contrast, Input Midtones and Black Level. The remaining fraction of
squared response measures how much those four edits cannot reproduce
locally. Read it alongside RMS sensitivity. Even a distinct adjustment
can have a very small effect. The separate curvature diagnostic samples
Tone alone from Black to Midtones with both axes normalized to White.

Generate the study and [interactive curve comparison](src/b15_view.py)
from the same source data and B12 archive as B13.

```bash
buck2 build --remote-only --show-output \
  '//libraries/perceptual-grade-lut-fit:b15-study[summary]' \
  '//libraries/perceptual-grade-lut-fit:b15-study[result]' \
  '//libraries/perceptual-grade-lut-fit:b15-view[html]'
```

The optional target `//libraries/perceptual-grade-lut-fit:b15-preview[png]`
captures the interactive page in offline Chromium and exercises the 32
fitted examples.

### B15 short fit results

All 64 starts per design matched the refitted T12 input offsets to
10⁻¹⁰ EV. All three continuous placement runs stopped at 40 iterations
without reaching a placement bound. The table gives mean paired changes
in squared perceptual error with free Transition. Positive changes mean
higher error. Overlap measures the mean absolute cosine between the
two low controls after Tone and Black Level. Near counts settings of
those two controls within 5% of a limit across the 18 fits.

| Curve | Photo holdout | Uniform holdout | All holdout | Independent | Wins | Overlap | Near |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Refitted T12 | — | — | — | — | — | 0.980 | 1 |
| T15 | +30.28% | +1.44% | +15.86% | +17.73% | 2/18 | 0.340 | 9 |
| T16 | +34.14% | +1.51% | +17.82% | +18.88% | 3/18 | 0.282 | 2 |
| T17 | +25.85% | +0.67% | +13.26% | +15.55% | 4/18 | 0.433 | 0 |
| T17 at T15 landmarks | +23.27% | −0.49% | +11.39% | +13.18% | 4/18 | 0.349 | 2 |

Keep T12 for accuracy. Both T17 layouts lost all nine photo-weighted
holdouts. The largest regression for independently placed T17 was
+57.80% on `evm2-rgc-8547-evp2-rgc-2383fix`. The original B13-T12
winners also beat both T17 layouts on average. The matched-start T12
refit lowered holdout loss by 1.98% relative to those earlier winners.

T17 at T15 landmarks gave the best accuracy among the new layouts.
At identical 8.618, 27.869 and 291.184-nit destinations, moving the
slope control from Black to Low Midtones reduced mean paired holdout
loss by 2.25% and independent loss by 2.32%. T15's Toe Slope overlapped
strongly with Black Level (0.894). T16 placed its fixed Shadows knot at
0.02327 nits and produced a tight bend there. Its median sampled peak
curvature was 70.5, compared with 6.8 for T12.

Independently placed T17 (4.963, 57.280 and 292.012 nits) is the most
promising control layout. It retained 42.9% of the low tangent response
energy after accounting for neighboring edits, compared with 0.7% for T12.
Median sampled peak curvature was 4.2, and every Tone control stayed
outside the 5% zone with free Transition. Shadow Contrast entered that
zone once with Transition fixed. Its holdout gap changed from +13.26%
to +1.99% when using only the start with neutral inputs for both models,
so the short fits leave significant uncertainty. No active open Grade
control reached a non-default endpoint. Output controls still reached
limits. All sampled open Grade forward and inverse checks passed.

## B16 · T17 Density paths

The [B16 study](src/b16_fit.py) freezes the independently placed T17
landmarks, sets Limit and Transition to 1, and fits 60 Grade sliders plus
Strength, Knee and Density. All three experiments use the same compact
AP1 boundary, two matched starts, 25 iterations per start and a Grade
travel penalty of 0.008. Only the training chart selects winners.

### Gamut-relative compression

Let `B(h,j)` denote the available chroma at hue h and absolute lightness
`j = |J_A|`. Write `u = C/B(h,j)`. The half-power shoulder operates on u.
For a Knee of k, it leaves u unchanged up to k. Above k the full-strength
target is `k + (u-k)/(1+sqrt((u-k)/(1-k)))²`. Strength blends u toward
this target to give v. All paths preserve the sign of J_A. On the zero
plane the output retains a fraction `1 − Strength` of the input chroma.

The [three paths](src/b16_capacity.py) differ in how they apply Density D
and recover absolute chroma.

| Path | Lightness | Output chroma |
|---|---|---|
| Incoming capacity | T17 reciprocal shadow response | v × B(h,j) |
| Original Lightness | Same response as incoming capacity | v × B(h,j′) |
| Shared Path | log₂(j′/j) = 4D × (v/(1+v) − u/(1+u)) | v × B(h,j′) |

The reciprocal shadow response adds `0.9 D (v-u) B(h,j) / max(0.45,k)`
to F(j) before applying its inverse. Above the shadow join a, F(j) is j.
Below it, F(j) is `2a − a²/j`. Both corrected paths preserve the fraction
v of the gamut at the new lightness. This can increase absolute chroma
when negative Density brightens a pixel.

The [table generator](src/b16_cone.py) samples the open RGB cone with
offline bisection. Each of 33 rows per gamut stores three primary angles
and 32 inverse-radius samples per sector. The rows concentrate near the
opening of the cone response. Local inward corrections use the measured
overestimate in adjacent interpolation cells. Evaluation interpolates the
angles, then the inverse radii. It requires no root search, peak parameter
or Density dimension. All three gamuts together occupy 39,204 bytes.

| Gamut | Worst group P99 error | Maximum absolute relative error |
|---|---:|---:|
| ACEScg AP1 | 0.742% | 0.752% |
| Rec.2020 | 0.697% | 0.720% |
| Rec.709 | 0.830% | 1.262% |

No overestimation was observed across 745,152 calibration, grid, random
and primary samples. This is a sampled result. Clip Negative remains
available in Resolve for strict nonnegative RGB.

### Matched short fits

Mean paired changes in squared perceptual error use incoming capacity
as the baseline. Each arm covers seven ACES looks with photographic and
uniform weights. Negative changes indicate lower loss.

| Path | Photo holdout | Uniform holdout | Combined holdout | Independent chart |
|---|---:|---:|---:|---:|
| Original Lightness | +0.99% | −2.41% | −0.71% | −1.82% |
| Shared Path | +3.64% | +3.27% | +3.46% | +0.12% |

All 84 starts reached the iteration ceiling. Each corrected path put Knee
at an endpoint in seven of 14 fits. Original Lightness also put Density at
+1 twice. At full Strength, both corrected paths had zero negative AP1
pixels among the positive-lightness samples, including the additional
probe with Density forced to +1. Partial Strength still permits excursions.

With the same B12 training archive and charts as B15, run the following
from the repository root.

```sh
buck2 build --remote-only --show-output \
  '//libraries/perceptual-grade-lut-fit:b16-cone-table[accuracy]' \
  '//libraries/perceptual-grade-lut-fit:b16-study[summary]' \
  '//libraries/perceptual-grade-lut-fit:b16-study[result]' \
  '//libraries/perceptual-grade-lut-fit:b16-view[html]' \
  '//libraries/perceptual-grade-lut-fit:b16-preview[png]'
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:b16_capacity_tests
```

## B17 · Bounded T17 shoulders

The [B17 model](src/b17_model.py) keeps the T17 Grade and the two corrected
B16 Density paths. Its [compression curves](src/b17_capacity.py) use the
same gamut table. B16 mixed some of the input chroma back into the result
at partial Strength. That term grows without bound. B17 replaces the mix
with an enable checkbox and a shoulder that approaches the gamut boundary
at every enabled setting. Clip Negative remains independent.

Let `u = C / B(h, |J_A|)` be input chroma as a fraction of gamut capacity.
Leave `u ≤ k` unchanged. Above Knee `k`, write `x = (u − k)/(1 − k)` and
return `v = k + (1 − k) f(x)`. Apply Density using the movement from u to v,
then restore chroma using `v × B(h, |J_A′|)`. The limit applies to this
fraction at the **new** lightness. The absolute chroma can still change
with lightness. At zero lightness the enabled shoulder removes all chroma.

### Operating the four layouts

- **A · Knee + Softness.** Edge Retention r is the fraction of the span
  above the knee retained at 100% input. Set `p = −ln(2)/ln(r)`.
  The curve `f(x) = x/(1 + x^p)^(1/p)` has `f(1) = r`. At r = 0.25 this
  gives B16's full-strength shoulder, with p = 0.5.
- **B · Edge + Protection.** Set the output at 100% input first.
  Protection moves the knee while holding that output fixed. The same
  curves are reachable as in A. Each A fit also gives its B settings.
- **C · Knee + Edge + Shape.** With `q = 0.5 + 0.25 Shape`, use
  `f(x) = x/(1 + 2x^(2pq) + x^(2p))^(1/(2p))`. Increasing Shape keeps
  more chroma below 100% input and less above, with the edge point fixed.
- **D · Knee + Edge + Tail.** For x > 1 only, evaluate A at
  `h(x) = x + t(x − 1)³/x²` with `t = Tail × (0.75 − 0.15 Tail)`.
  Raising Tail retains more extreme chroma. The value and first two
  derivatives at 100% input stay fixed.

The DCTL shares sliders across layouts. Switching keeps raw slider values.
In B, the Edge Retention slider positions 0.125, 0.25 and 0.99 correspond
to output headroom H of 0.875, 0.2625 and 0.0000001, interpolating linearly
between them. For a given H the legal span `1 − k` runs from
`max(0.00001, H/0.875)` to `min(1, H/0.01)`. Protection positions 0, 0.65
and 0.99999 cover 0, 13/14 and 1 of the way from the largest span to the
smallest. Recover `r = 1 − H/(1 − k)`. This keeps the default curve the
same across layouts. The HTML explorer also converts A and B settings to
preserve the curve, subject to slider rounding.

### Shape guarantees

The normalized shoulders join the identity at the knee with slope 1 and
increase toward 1 without overshoot. For C, the log slope
`m = d ln f / d ln x` is one minus the mean of `(0, q, 1)` with weights
`(1, 2x^(2pq), x^(2p))`. Thus `0 < m < 1`, and its derivative with
respect to ln x is −2p times the weighted variance. It follows that
`f″ = f (m² − m + dm/d ln x) / x² < 0`. A and B are C at Shape zero.

For D, h′ stays positive since t ≥ −0.9. If t ≤ 0, h is concave.
For t > 0 and x ≥ 1, `h h″/(h′)² ≤ x h″ ≤ 8t/9 ≤ 8/15`. A's
`−h f″(h)/f′(h) = (1+p)h^p/(1+h^p) ≥ 2/3` since p ≥ 1/3. The
composition therefore stays concave throughout the available Tail range.
These properties describe relative chroma. The gamut table itself remains
a sampled approximation.

### Matched comparison

Run the [short fits](src/b17_fit.py) and [replay](src/b17_report.py)
using the same archive, charts and budget as B16. Each of six fits covers
seven ACES looks under photo and uniform weighting. Start each Grade at
the same edits as B16 with `r = 1 − 0.75 Strength`, matching its output
at 100% input. Compression is enabled throughout fitting. The two starts
have up to 25 iterations each. Only training loss and the 0.008 Grade
travel penalty select the winning settings.

These are mean paired changes in squared perceptual error against **B16
Original Lightness**. Positive values mean higher error. The interactive
report also compares each family with B16 and A/B on the same Density path.

| B17 layout | Density path | Holdout | Independent | Edge endpoint hits |
|---|---|---:|---:|---:|
| A/B | Original Lightness | +4.48% | +22.63% | 4/14 |
| A/B | Shared Path | +4.08% | +15.38% | 5/14 |
| C | Original Lightness | +7.86% | +25.78% | 5/14 |
| C | Shared Path | +4.66% | +15.40% | 7/14 |
| D | Original Lightness | +5.74% | +23.02% | 4/14 |
| D | Shared Path | +2.89% | +16.94% | 6/14 |

D with Shared Path leads on holdout. Against A/B with Shared Path, its
paired holdout error fell 1.66% while independent error rose 0.34%.
Across fitted edits, moving Tail by 0.10 gave a mean RMS change of
0.000067 compared with 0.158151 for the same move in Density. A/B with
Shared Path is the simpler starting point. The rankings are provisional
because all 168 B17 starts reached the iteration cap.

Every B17 configuration had zero negative AP1 samples for positive input
lightness at fitted Density and with Density forced to either endpoint.
Among all 910,212 retained pixels per configuration, 19 to 28 had a
negative channel. These occurred outside the positive-lightness domain.
The two earlier B16 fits left 60,414 and 66,299 pixels with a negative
channel at their fitted Strength. Forcing B16 to full Strength also gave
zero negatives on its positive-lightness probe.

```sh
buck2 build --remote-only --show-output \
  '//libraries/perceptual-grade-lut-fit:b17-study[summary]' \
  '//libraries/perceptual-grade-lut-fit:b17-study[result]' \
  '//libraries/perceptual-grade-lut-fit:b17-view[html]' \
  '//libraries/perceptual-grade-lut-fit:b17-preview[png]' \
  '//libraries/perceptual-grade-lut-fit/dctl:t17_dctl[en]' \
  '//libraries/perceptual-grade-lut-fit/dctl:t17_dctl[zh_HANS]'
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:b17_capacity_tests //libraries/perceptual-grade-lut-fit/dctl/tests:t17
```

## B18 · Shape with adjustable Strength

[B18](src/b18_model.py) restores B16 Original Lightness and its adjustable
Strength blend. For normalized input u above Knee k, evaluate the selected
shoulder at `x = (u − k)/(1 − k)`. With Strength s, the result is
`v = (1 − s) u + s (k + (1 − k) f(x))`. Density follows the chroma removed
by this blend. At s = 1 the output approaches the gamut boundary. At partial
Strength, v can exceed one. The [ACES 2.0 scoring path](src/aces.py) clamps
the individual AP1 channels before rendering the Rec.709 view. Its effect
can include a hue change. A negative AP1 input receives no separate penalty.

The [Academy reference](https://github.com/aces-aswf/aces-core/blob/main/lib/Lib.Academy.OutputTransform.ctl#L1674-L1683)
clamps in AP1 before conversion to JMh. In [OCIO 2.5](https://github.com/AcademySoftwareFoundation/OpenColorIO/blob/v2.5.0/src/OpenColorIO/transforms/builtins/ACES.cpp#L500-L530)
the surrounding output transform group supplies the range operation. The
SDR profile used here clips each channel to [0, 1024]. This upper bound is
specific to the view. The capacity model still uses an unbounded cone.
An open Grade or a processor invoking only the AP0 fixed function can pass
signed values through a different path.

Each candidate fits 60 open Grade and four Output controls. Shape z ranges
from −1 to +1. At zero all three recover B16 at every Strength.

| Shoulder | What Shape adjusts |
|---|---|
| Power | Use the A curve with `p = 0.5 × 2^(2z)`. Positive values keep more chroma throughout the shoulder. |
| Pivot | Use the C curve with r = 0.25 and Shape z. The 100% input point stays fixed. |
| Tail | Use the D curve with r = 0.25 and Tail z. Only inputs beyond 100% change. |

The [study](src/b18_report.py) compares the three refits against B16
Original Lightness on seven ACES looks under photo and uniform weighting.
Two further refits fix Strength at 1 or 0, disabling the remaining Output
sliders at zero. The starting Grades, two starts per pair, 25 iterations
per start and 0.008 Grade travel penalty match B16.

To distinguish the effect of Shape from the rest of the optimization,
the replay also freezes the B16 winners and selects Shape by training
loss on a nine-point grid. A second comparison resets only Shape on each
refitted edit. The report covers both tests on holdout and independent
pixels. The offline explorer shows how the input clamp changes the AP1
channels of a sampled color.

The original two starts set Strength to 0.55 and 0.25. A follow-up sets
both to zero, using the same initial Grade controls. It allows the fitter
to turn compression on. At zero Strength, Shape, Knee and Density initially
have zero effect. This tests how the short optimization depends on its
starting point. It does not estimate the best possible fit at convergence.

| Refitted variant | Holdout vs B16 | Independent vs B16 | Independent with only Shape tuned |
|---|---:|---:|---:|
| Power | +2.09% | +2.93% | −0.170% |
| Pivot | +0.23% | +1.39% | −0.020% |
| Tail | −0.65% | +0.02% | +0.005% |
| Strength fixed at 1 | +1.99% | +21.80% | — |
| Strength fixed at 0 | −4.15% | −6.91% | — |

These changes use the original starts where Strength is adjustable.
Lower is better. The final column freezes all B16 controls except the new
Shape control. The small effect of Tail is particularly clear when resetting
it on refitted edits. Enabling it changed independent loss by only −0.0018%
on average with the rest of those edits fixed. The larger differences
between full refits also reflect how the other controls moved.

With Strength fixed at zero throughout fitting, the simpler model won
9 of 14 holdout pairs and 12 of 14 independent pairs. Its independent
error fell 8.22% with photo weights and 5.59% with uniform weights.
The share of retained 256-chart pixels with at least one negative AP1
channel rose from 6.64% to 8.71%. Full Strength reduced this share to
zero on these fits. These counts cover only clipping at the lower bound.
They say little about the visibility of the change along a color ramp.

Switching off compression **after** fitting a B16 Grade gave a different
result. With all 60 Grade controls frozen, holdout error rose 2.95%, with
11 of 14 pairs getting worse. Independent error fell 2.36% on average
(+0.91% photo, −5.63% uniform). On the independent chart, pixels having
any negative channel at bypass contributed −2.80 percentage points to
that overall change. Other pixels contributed +0.44 points. The two
groups use the same normalization. This split locates the difference
without attributing it solely to clipping, since the shoulder also
changes lightness and positive channels.

Starting B16 at Strength zero still let the optimizer enable compression
in 10 of 14 pairs. Its mean paired errors were 5.39% higher on holdout
and 6.27% higher on the independent chart than with Strength locked off.
Spending twice the search budget to choose between standard B16 and
fixed-off fits by penalized training loss picked bypass 9 of 14 times.
This improved holdout error by 1.59% against fixed-off alone, while
independent error rose 0.76%.

All starts reached the iteration cap. Since B16 can reproduce the
fixed-off solution exactly, these findings describe the short search
and cannot establish an advantage at convergence.

```sh
buck2 build --remote-only --show-output \
  '//libraries/perceptual-grade-lut-fit:b18-study[summary]' \
  '//libraries/perceptual-grade-lut-fit:b18-study[result]' \
  '//libraries/perceptual-grade-lut-fit:b18-view[html]' \
  '//libraries/perceptual-grade-lut-fit:b18-preview[png]'
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:b18_capacity_tests
```

## B19 · Blind review of compression Shape

B19 asks whether you would use Shape in a creative grade. It uses visual
preferences only. Each pair changes the compression shoulder under a single
display transform. The same six scenes pass through all four transforms.
There are no target images, fitted looks or automated quality rankings.

### Rebuild and review

Use a Linux x86-64 remote worker and the original private scene-linear
Rec.2020 D65 EXRs in `photos/`. The optional `:b19-sources` target produces
a source contact sheet and SHA-256 catalog. The [frozen recipe](b19_study.bzl)
selects six of the original 26 photographs at native resolution. Only those
six files are required for the review. Rendering fails on a changed source
fingerprint. Keep the photographs and the resulting packet private.

```sh
buck2 build --remote-only --show-full-output //libraries/perceptual-grade-lut-fit:b19-review
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:b19-tests
```

The build prints a directory. Copy that directory into a **new** destination
outside the working copy and open `index.html` there. For a refresh, use a
fresh destination and keep earlier scores with their original packet.
Follow the [scoring instructions](src/b19_review/README.md). Back up your
progress with Export CSV. JSON exports include a study identifier that binds
the settings, A/B assignments and JPEG hashes. Leave the reveal folder
closed until all 48 choices are recorded.

### How the stimuli are made

The [renderer](src/b19_render.py) converts a 1152 × 768 crop to XYZ D65
with Y = 1 at 203 nits. The CPU host runs the generated T17 B18 DCTL with
Clip Negative and the tone overlay off. Saturation uses 0, +0.5, +1 or +1.5
stops. Each of Power, Pivot and Tail has one crop at Shape −0.75 and
one at +0.75. Strength is 0.72, Knee 0.55 and Density zero. Other Grade
controls stay at reset.

Each shaped image appears twice. One comparison uses B16 Original with
identical Strength and Knee. The other uses B16 with those two sliders
adjusted to give the same output chroma as the shaped shoulder at 100%
and 200% of input gamut capacity. The swatches alone determine these
settings. The [packager](src/b19_pack.py) shuffles scene order and side
independently and separates repeats by at least 19 positions.

| Forward boundary | Scene input to the view | Native SDR output |
| --- | --- | --- |
| Rec.709 | Linear Rec.709 | Blender 5.3.1 Khronos PBR Neutral, sRGB |
| Rec.709 | Linear Rec.709 | Blender 5.3.1 AgX, Rec.1886 |
| AP1 | Linear ACEScg | OCIO ACES 2.0, Rec.709 100 nits, Rec.1886 |
| AP1 | Linear ACEScg | OpenDRT v1.1.0 Standard, Rec.709 100 nits, Rec.1886 |

The DCTL emits XYZ D65 in all Forward modes. Convert it to the view's
scene input, including Bradford adaptation for ACEScg. Keep signed
floating-point values until the view applies its own handling of negatives.
All displays share the Rec.709 primaries and D65. Bound the displayed
signal to full-range SDR. Decode the three ideal-black Rec.1886 signals
with power 2.4 and apply the piecewise sRGB transfer. Khronos already
produces sRGB. Export once to quality-100 4:4:4 JPEG with Blender's
compact sRGB ICC profile. JPEG is lossy even at this setting.

The technical tests cover both CPU hosts, the two swatch constraints,
display conversion, frozen study fingerprint, all image files and the
offline scoring workflow. A new set of stimuli requires an intentional
update to the fingerprint and a fresh review.

## B20 · Full-frame blind review of compression Shape

B20 starts a separate visual review with eight photographs from the
[Scene-Referred Image Collection](https://github.com/gralk/images/tree/f5a685002f0cb4e6f287ef7d9b6b11613580f5e2).
The collection credits ARRI and the ACES Gamut Mapping working group for
these sets. Keep the review private. The collection has no blanket
redistribution license. Its scene-linear FilmLight E-Gamut EXRs are
2048 pixels wide and already use lossy DWAA 80 compression.

### Rebuild and review

The [Buck recipe](b20_study.bzl) pins the eight URLs and SHA-256 digests.
Buck downloads and verifies them before remote execution. The private
`photos/` directory and B19 scores are unnecessary. On Linux x86-64, use
a fresh destination outside the working copy.

```sh
buck2 test --remote-only //libraries/perceptual-grade-lut-fit:b20-tests
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:b20-review \
  --out "$HOME/perceptual-grade-b20"
```

For a single download, `:b20-archive` defaults to the smaller `.tar.zst`.
The `[tar-zst]` and `[zip]` subtargets build independently. Each action
extracts its archive and compares every file's SHA-256 digest with the
original site. Append `[checksum]` to either subtarget to get the archive's
SHA-256 file.

```sh
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:b20-archive[tar-zst]' \
  --out "$HOME/perceptual-grade-b20.tar.zst"
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:b20-archive[tar-zst][checksum]' \
  --out "$HOME/perceptual-grade-b20.tar.zst.sha256"
```

For the larger ZIP that opens directly in macOS Finder, use the other subtarget.

```sh
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:b20-archive[zip]' \
  --out "$HOME/perceptual-grade-b20.zip"
```

Open `index.html` in the output directory. Read the accompanying
`README.md` and leave `reveal/` closed until
all 384 choices are recorded. Each case opens on a randomly assigned side
at Fit. Use **1**, **2** or **3** for A, B or both. **A**, **B**, **S** and
**N** save a preference, Same or Neither and advance automatically.
**←** and **→** move without scoring. Export CSV before a break and JSON
when finished. The viewer uses a separate storage key for this study.

### Study design

The [input reader](src/b20_render.py) keeps every RGB sample in the supplied
frame. It masks invalid UTF-8 metadata only in memory, then applies the
collection's E-Gamut to XYZ D65 matrix. There is no crop, resampling,
exposure adjustment or saturation boost. The [shared renderer](src/review_render.py)
uses the four SDR paths and sRGB JPEG settings described in B19, including
Bradford adaptation for ACEScg. Clip Negative and the overlay stay off.

Every scene and view gets the same twelve comparisons. Power, Pivot and Tail
each run at Shape −0.75 and +0.75 with Strength 0.72, Knee 0.55, Density 0
and Saturation 0. Each competes against B16 Original twice, once with the
same sliders and once with Strength and Knee matched at 100% and 200% of
gamut capacity using only the two swatches. The 13 render settings per
scene and view produce 416 renditions, reused in 768 anonymous JPEG files.
Only viewer choices determine preference.

The [schedule](src/b20_pack.py) covers all 32 scene and view combinations
once per block, for 12 continuous blocks. Each block balances the two
references, the shaped side and the first side shown. A repeat of the
same shaped rendition is at least 185 positions away. The manifest records
the sources, settings, seeds, display transforms and JPEG digests. The
frozen study ID covers this manifest and the key, including starting views.
Remote checks cover input conversion, the two hosts, image integrity,
scheduling and the offline viewer in Chromium.

### B20-short · More visible differences

The [filter](src/b20_short.py) reads each pair of sRGB JPEGs without
using the model labels or reviewer choices. It averages each image in
4 × 4 blocks to reduce the influence of isolated JPEG noise, then converts
the averaged colors to OKLab. A pair qualifies when at least 0.5% of
blocks differ by a Euclidean distance of 0.025 or more. These values
are a practical screen for visible differences. A viewer may still
see no meaningful difference and choose Same.

This leaves 30 pairs across six scenes and all four views, all comparing
Power with B16. Twenty-two use fixed B16 settings and eight use matched
settings. The selection favors larger color changes. Interpret these
preferences only within the selected cases.

```sh
buck2 build --remote-only //libraries/perceptual-grade-lut-fit:b20-short-review \
  --out "$HOME/perceptual-grade-b20-short"
buck2 build --remote-only '//libraries/perceptual-grade-lut-fit:b20-short-archive[tar-zst]' \
  --out "$HOME/perceptual-grade-b20-short.tar.zst"
```

The short archive also supports `[zip]` and both nested `[checksum]` targets.
It contains the original full-resolution JPEGs for the selected pairs,
with their original numbers, order, A/B assignments and starting sides.
The short viewer has a separate study ID and saves progress independently.
To resume previous work, export CSV from the full review, then import it
into the short viewer. It retains only the selected choices and notes.
Export the final `B20-short-scores.json` for analysis.

## B21 · Blind comparison of compression designs

B21 compares seven shoulder families with three ways to handle Density.
The decision concerns the Output design across scenes and settings. Only
the reviewer's choices count toward preference. The numerical checks test
the renderer and screen for visible changes.

### Run a round

Use the same Buck isolation directory between builds to reuse the screen.
The first build processes 73,440 full-resolution JPEG renditions and
343,800 possible pairs. Subsequent rounds reuse the inventory and reproduce
only the images selected for delivery. Use fresh destinations outside the
checkout for each round.

```sh
buck2 --isolation-dir=b21 build --remote-only //libraries/perceptual-grade-lut-fit:b21-review \
  --out "$HOME/perceptual-grade-b21"
buck2 --isolation-dir=b21 build --remote-only '//libraries/perceptual-grade-lut-fit:b21-archive[tar-zst]' \
  --out "$HOME/perceptual-grade-b21.tar.zst"
buck2 --isolation-dir=b21 build --remote-only '//libraries/perceptual-grade-lut-fit:b21-archive[zip]' \
  --out "$HOME/perceptual-grade-b21.zip"
buck2 --isolation-dir=b21 test --remote-only //libraries/perceptual-grade-lut-fit:b21-tests
```

Each archive action extracts the site and verifies every file. Append
`[checksum]` to either archive subtarget for the archive SHA-256 file.
Keep the photographs and reviews private. Check the original providers'
terms and credits before sharing any images.

1. Extract one archive. Open `index.html` in a desktop browser on an SDR
   display. The first directory is `perceptual-grade-b21`. Follow-ups add
   a suffix such as `-round-002` to both the archive and directory names.
   Use that suffix on the output paths above to keep earlier rounds.
   No server or additional assets are needed.
   Leave `reveal/`, the source catalog and the study reports closed until
   the last round to stay blind.
2. Inspect each full frame. **1**, **2** and **3** show A, B and both.
   **F** fits the frame. **Z** shows one image pixel per display pixel.
   Zoom and pan together to check transitions and texture.
3. Press **A** or **B** for the version you would keep, **S** for no
   meaningful preference, or **N** if neither is acceptable. A score
   advances to the next case. **←** and **→** navigate without scoring.
4. Export CSV before breaks. Import that CSV in the same round to resume.
   Export the completed JSON, starting with `B21-round-001-scores.json`.

### Sources and rendering

The [source list](b21_frames.bzl) pins URLs and SHA-256 digests for 90
distinct EXR frames. Only the pins go into the repository. Buck downloads
and verifies the originals before remote execution. The study excludes
the B19 photographs and the eight B20 EXRs.

| Cohort | Frames | Supplied material |
| --- | ---: | --- |
| [SRIC](https://github.com/gralk/images/tree/f5a685002f0cb4e6f287ef7d9b6b11613580f5e2) | 60 | Scene-linear FilmLight E-Gamut, 2048 pixels wide, DWAA 80 |
| [Academy graded](https://github.com/ampas/ACES_ODT_SampleFrames/tree/816b6e4b93520a6cd5d0f6fe9d549440b4c0f0d3) | 28 | Linear ACES2065-1 from an already graded sequence |
| Academy other | 2 | Linear ACES2065-1. The upstream fireplace has +3 stops applied and the ARRI bar includes an overlay. |

The project adds no crop, exposure change or saturation boost. The
[renderer](src/b21_render.py) maps the complete frame to XYZ D65, with
Bradford adaptation from D60 for AP0. T17 runs at reset except for Output.
Clip Negative and the Tone overlay stay off. B21 uses B19's four SDR paths
and sRGB JPEG export. Rec.709 pairs use Khronos PBR Neutral or AgX. AP1
pairs use ACES 2.0 or OpenDRT v1.1.0. Both sides always use the same view.
A SHA-256 check ties every delivered JPEG to its screened bytes.

To inspect a source in Resolve, use its catalog number in
`:b21-frame-N-xyz[exr]`. For example, the fairground ride is frame 11.

```sh
buck2 --isolation-dir=b21 build --remote-only '//libraries/perceptual-grade-lut-fit:b21-frame-11-xyz[exr]' \
  --out "$HOME/SRIC_hdm-vmlab-hdr.01018-XYZ-D65.exr"
```

The full-resolution ZIP-compressed float32 EXR stores X, Y and Z in R, G
and B before any Grade or display transform. Use **CIE XYZ**, **Linear**
and D65 white. Keep signed values and avoid a second input conversion.

### What competes

The [matrix](src/b21_matrix.py) includes B16, B17 A, C and D, and B18
Power, Pivot and Tail. B17 B reparameterizes the same curves as A. The
[host tests](b19_grade/test_variants.py) check mapped controls for
equivalence. Bypass and Full Strength are control comparisons. The three
preset pairs of Strength and Knee are (0.45, 0.35), (0.72, 0.55) and
(0.90, 0.70). B17's corresponding Edge Retention is 1 − 0.75 × Strength.
Shape uses ±0.75. Additional comparisons vary B17 softness or match B16
at one and two times capacity. The inventory lists any infeasible matches.

All seven families have Original Lightness and Shared Path with the
ordinary chroma boundary, plus Shared Path with the experimental
density-ray boundary. The 21 designs have 210 possible head-to-head
matchups at common reference settings. B18 Shared Path and all ray cases
are experiments in the CPU review host. They do not add controls to the
Resolve or Blender products.

* The ordinary boundary is the capacity at input hue and lightness. Both
  original paths adjust lightness and rescale the resulting chroma for
  the moved lightness. The Density and path comparisons use ±0.65.
* For the [ray experiment](b19_grade/ray.h), write `P = C / (C + B(h,J))`,
  where `J` is absolute lightness and `B` is the DCTL's chroma capacity.
  The ray crosses the boundary at `Jb = J × 2^(4 D (0.5 − P))`. The knee
  and shoulder operate in absolute chroma relative to `B(h,Jb)`. A
  [precomputed table](b19_grade/geometry.cpp) maps compressed chroma
  back to a position on this ray. The pixel path needs no iterative solve.
* Geometry comparisons and direct matchups use Density ±0.35 on both
  sides. At −0.65, the diagnostic found folds on 40 of 16,640 AP1 rays
  and 10 of 16,640 Rec.709 rays. Those paths can give multiple answers.
  Both ±0.35 slices passed the sampled monotonicity, crossing and table
  checks. The [B18 audit](b19_grade/ray_audit.cpp) compares the final
  lightness against independent bisection for all three presets. Across
  23,396,352 probes the largest relative error was 0.659%, with no sign
  or direction errors. These are sampled checks for the selected
  densities. They give no guarantee over the entire slider range.

### Screening and later rounds

B21 averages each decoded JPEG in 4 × 4 pixel blocks. A changed block has
OKLab distance at least 0.025. A pair qualifies if at least 0.5% of the
frame changes or half the blocks in any 64 × 64 pixel window change.
This includes local differences. It favors visible changes and may
overrepresent difficult lighting. Same remains a valid judgment.

The [selector](src/b21_selection.py) reserves 18 photographs by cohort
and source gamut coverage before using any votes. Two portraits against
different screens share a subject and stay together in development.
The first round samples controlled questions across the other 72 frames,
up to 96 pairs with at most three appearances per frame. It prioritizes
scarce questions, geometry, Density and matched B16. It balances settings,
views, sides and starting images and spaces repeated frames apart.
An identical pair of JPEGs cannot recur, even with reversed sides.

Put each completed JSON in this library's `scores/` directory under its
original name. Rebuild `:b21-round` for analysis and the next selection,
then `:b21-review` or an archive. The [packager](src/b21_pack.py)
reconstructs every earlier key and rejects mismatched study IDs, gaps,
duplicates and incomplete scores. The next development round targets
24 direct comparisons of the two leaders and 48 against challengers,
with remaining slots for broad coverage. It draws from eligible unseen
pairs and can finish short when they run out.

Each frame contributes one net win, loss or tie per design. The development
ranking divides net scene wins by scene count plus four. Same-design and
bypass questions remain in the analysis and are excluded from this ranking.
The ranking guides subsequent sampling. Keep the cohort, view, setting
and leave-one-scene or leave-one-view summaries in mind before choosing
when to stop exploration.

To confirm the two leaders on the reserve, set
`-c lut_fit.b21_final_round=N` on each build and test from then on, where
`N` is the next round number. Keep that same number after scoring. Only
direct comparisons of those two designs on previously unseen photographs
can enter this round. A preference needs a strict majority of scenes,
survives removal of any one scene or view, and requires at least four
scenes and two views overall. Otherwise the result is a tie. After scoring
the final, build `:b21-round[analysis]` for the verdict.

| Buck target under `//libraries/perceptual-grade-lut-fit` | Private output |
| --- | --- |
| `:b21-sources` | Original EXRs, catalog, gamut coverage and numbered contact sheet |
| `:b21-inventory` | Frozen pool, hashes, qualifying evidence, reserve and infeasible matches |
| `:b21-round` | Summary, coverage by question, design and source, selection, judgments and analysis |
| `:b21-round[feedback]` | Comments and Neither decisions with the original A/B labels and settings |
| `:b21-pixels` | Crops and pixel traces for the annotated scenes, with current follow-ups under `reveal/` |
| `/b19_grade:geometry[report]` | Off-grid inverse errors and monotonicity checks |
| `/b19_grade:ray-audit[report]` | Density limit probes and B18 lightness errors |

### Round 1 coverage

The screen retained 83,187 cases, representing 82,599 distinct JPEG pairs
across 80 frames. All 210 design matchups have qualifying examples in the
whole pool. Of 18 reserved frames, 17 have at least one qualifying case.
Any particular finalist matchup may have fewer. Some questions are scarce
even during development. For example, only two development frames passed
the screen for Tail against fixed B16.

Round 1 contains 96 pairs from 55 frames, covers all 21 designs and
includes all 30 controlled questions. The 28 geometry pairs include two
at each Density sign per family. Another 21 pairs directly test Density
or the choice of path. The four views contribute 26 Khronos, 23 AgX,
25 ACES and 22 OpenDRT pairs. Seven cases qualified only on a local
change. The [packet test](tests/b21_packet_test.py) freezes the first
round's identifier and checks the feedback loop with temporary fixtures.

### Interpreting Round 1

The [completed review](scores/B21-round-001-scores.json) contains 60
preferences, 33 Same and 3 Neither. In the 28 comparisons isolating
capacity, the density ray received 13 preferences and chroma received 5.
Ten were Same. Counting each photograph once gives 9, 4 and 7 respectively.
At negative Density, 13 of 14 pairs used AP1. At positive Density, 10 of
14 used Rec.709. See `controlled.geometry.density_and_gamut` in
`analysis.json` before attributing the difference to either factor.

The first two exploratory leaders are B18 Pivot and Tail with Shared Path
and density-ray capacity. Each was judged against its own chroma version
on just four frames. Only two reserved photographs have qualifying direct
comparisons between these designs, below the four needed for confirmation.
Round 2 keeps the reserve closed and compares the two directly on 23 pairs
from nine development photographs.

The [pixel diagnostic](src/b21_pixels.py) reruns the same transforms before
JPEG encoding, with compression bypassed and with Density reset as controls.
In pairs 018 and 073, the blue lamps include signed inputs with negative
XYZ Y. At (674, 843), J_A is about −5.18. Bounded compression preserves
that sign and removes enough blue to render black even with zero Density.
In 066, the negative Shared Path Density amplifies yellow speckles on the
fruit. In 068, negative Original Lightness Density brightens the beam
and obscures detail where it crosses the structure. These defects remain
in the study for evaluation. The diagnostic uses top-left pixel coordinates
and keeps its crops separate from the full-frame blind review.

### Interpreting Round 2

The [second review](scores/B21-round-002-scores.json) covers 57 photographs
with 61 preferences, 35 Same and zero Neither. All 23 direct comparisons
of B18 Pivot and Tail with Shared Path and density-ray capacity were Same.
Those pairs came from nine photographs. The `by_round` section of
`analysis.json` reports this comparison separately from each design's
results against other opponents.

Across both rounds the 40 comparisons isolating capacity gave 20 votes to
the density ray, 7 to chroma and 13 Same. Counting each photograph once
gives 12 wins, 3 losses and 8 ties for the ray. AP1 accounts for 19 of 22
negative Density pairs, and Rec.709 for 13 of 18 positive ones. The
results leave the effects of gamut and Density direction difficult to
separate.

Power and Pivot with Shared Path and density-ray capacity lead after two
rounds. Power has faced other designs on only seven photographs, compared
with 31 for Pivot. Omitting every photograph with a comment or Neither
puts Pivot and Tail first again. This sensitivity check appears under
`leaders_without_feedback_scenes` and leaves all judgments in the ranking.
Round 3 keeps the 18 reserved photographs closed and includes 24 direct
Power versus Pivot pairs among 96 new comparisons.

All three comments favor B with reservations. In the same 160 × 100
ride crop, 025 A has 117 near-black dropouts and B has none. Yet 333
highlights in B still lose more than half their displayed luminance
relative to bypass. In 082 both versions darken the lamps even at zero
Density. At (679, 843) bypass gives sRGB (221, 221, 255), while A and B
give (0, 0, 214) and (0, 0, 215) before JPEG encoding. In 041 both versions
of the fronds raise mean OKLab lightness and lower mean chroma in the
sampled crop. The cause of the plastic appearance remains open.

### Interpreting Round 3

The [third review](scores/B21-round-003-scores.json) covers 59 photographs
with 73 preferences, 23 Same and zero Neither. The 24 direct comparisons
of B18 Pivot and Power with Shared Path and density-ray capacity each used
a different photograph. Pivot won 14, Power won 7 and 3 were Same.

| Shape | Pivot | Power | Same |
| --- | ---: | ---: | ---: |
| −0.75 | 9 | 2 | 1 |
| +0.75 | 5 | 5 | 2 |

The photographs differ between Shape settings, so this split suggests a
question for further comparison. Across all three rounds, Pivot leads
when any one view is omitted. Tail ranks second overall. All 25 direct
Pivot versus Tail comparisons on this path were Same, across nine
photographs. Only two reserved photographs qualify for this matchup.
Round 4 therefore keeps the reserve closed and tests 96 new pairs across
55 development photographs.

In the 11 comparisons isolating capacity this round, the density ray
received 3 preferences, chroma received 5 and 3 were Same. Across three
rounds the corresponding counts are 23, 12 and 16. AP1 with negative
Density accounts for 16, 4 and 6 of those judgments. The remaining
settings combined give 7, 8 and 10.

Both comments favor Pivot on the same fairground ride, in 027 under
Khronos and 086 under AgX. In the 160 × 100 crop, Pivot avoids near-black
dropouts but 447 and 333 bright pixels respectively lose over half their
displayed luminance relative to bypass. Resetting Density to zero leaves
391 and 230 such pixels. The issue persists before JPEG encoding.
