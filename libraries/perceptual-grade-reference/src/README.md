# Perceptual Grade reference package

The package `color_tools.perceptual_grade_reference` implements the latest
DCTL model with independent float64 forward and inverse evaluation. Public
settings, model, stack, Warp, inverse result, and bake interfaces are exported
from the package root.

```python
from color_tools.perceptual_grade_reference import (
    AppearanceSettings,
    BakeStack,
    DirectFocusOutputSettings,
    LinearSettings,
    Model,
    Settings,
    ToneStageSettings,
    Warp6Settings,
)

settings = Settings(
    linear=LinearSettings(exposure=0.5),
    warp=Warp6Settings(),
    tone=ToneStageSettings(peak_nits=2000),
    appearance=AppearanceSettings(saturation_contrast=1.2),
    output_direct_focus=DirectFocusOutputSettings(amount=0.8),
)
model = Model(settings)
rgb = model.forward([[0.18, 0.18, 0.18]])
stack_result = BakeStack([settings]).bake_native([[0.18, 0.18, 0.18]])
```

Run the JSON CLI through Buck2 with remote execution:

```sh
buck2 run --remote-only //libraries/perceptual-grade-reference:evaluate
```

## Processing model

The complete order is Linear → Warp → Tone → Adaptance → Appearance → Export
→ optional Direct Focus output.
Linear maps the input into the grading white. The six-anchor cone Warp changes
opponent hue, perpendicular and radial scale, and exposure by hue. Tone maps
lightness and applies black compression. Adaptance applies the four neutral
opponent targets. Appearance applies Saturation Contrast and tonal
chroma controls. Export performs H-K repair, subtractive density, and optional
saturation compression. Direct Focus, when configured, applies Resolve's
Chroma Rational output curve and converts to XYZ before the RGB adapter.
Direct Focus Density uses the same path with a knee-safe density setting and
fixed axis easing.

The model accepts finite signed RGB or XYZ values and keeps HDR values in the
opened grading chart until physical Export. It uses D65 and a 203-nit viewing
reference. RGB adapters are Linear Rec.709, Linear Rec.2020, and ACEScg.
Both Direct Focus variants can limit to the selected output RGB cube.

Inverse evaluation first applies the configured Direct Focus analytic inverse,
then undoes Export and the other stages. It reports a
normalized forward residual and a
`root`, `approximate`, or `invalid` status for each input. The deterministic
search profile does not prove global reachability or enumerate every root.

## Settings contract

| Stage | Settings fields | Defaults and ranges |
| --- | --- | --- |
| Linear | `exposure`, `source_xy`, `balance`, `spread`, `heading`, optional `matrix` | Source-white transform, directional balance, spread, and heading precede cone encoding. |
| Warp | Six-element `exposure_stops`, `radial_spread`, `radial_hue_offset`, `perpendicular_spread`, `perpendicular_hue_offset`, and a shared `half_influence_saturation` | Stops `[-0.5, 0.5]`, radial spread `[-100%, 150%]`, radial hue `[-180°, 180°]`, perpendicular spread `[-95%, 150%]`, and perpendicular hue `[-90°, 90°]`. The half-influence saturation defaults to 0.25 in `[0.05, 1]`. |
| Tone | `input_nits`, `fit`, `reference_nits`, `peak_nits`, `black_compression_nits` | Shadows, Midtones, and Highlights increase strictly within `[0.01, 50]`, `[0.1, 202.4]`, and `[203.6, 10000]` nits. White is fixed at 203 nits. Defaults are `(3.148082606120999, 36.54, 1000)`, fit `[-2, 2]`, reference 203 nits, peak 500/1000/2000/4000 nits, black compression `[0, 10]` nits. |
| Adaptance | Four `targets` a/b pairs and `half_influence_saturation` | Targets default to zero in `[-100, 100]`. Half-Influence Saturation defaults to 0.25 in `[0.05, 1]`. Adaptance shares Tone's selected peak. |
| Appearance | `saturation_contrast`, `saturation_pivot`, `shadow_chroma`, `highlight_chroma`, `tone_crossover`, `tone_crossover_width` | Contrast defaults to 1 in `[0.1, 4]`. Pivot defaults to 0.5 in `[0.01, 0.99]`, tonal chroma to zero in `[-4, 4]`, crossover to 0.45 in `[0.1, 1.4]`, and width to 1 in `[0.25, 2]`. |
| Export | `output_density`, `output_compression` | Density amount defaults to 0.05 in `[0, 1]`, with pivot 0.7 in `[0.05, 2]`. Saturation compression is disabled by default with knee 0.7 and ceiling 0.9. When enabled, `0 ≤ knee < ceiling ≤ 2`. |
| Direct Focus Output | optional `output_direct_focus` with `amount`, `knee`, `shadow`, `highlight`, `maximum_slope`, `distance`, six `handles`, `limit_to_gamut`, and `gamut` | Omit to preserve Export behavior. An empty object selects the Resolve defaults and field ranges listed below. |
| Direct Focus Density Output | optional `output_direct_focus_density` with `amount`, `knee`, `focus_density`, six `handles`, `limit_to_gamut`, and `gamut` | Mutually exclusive with `output_direct_focus`. Density defaults to 0.4 in [0, 1]. Axis transitions are fixed at 10 and 985 and focus distance is fixed at 1. |

Dictionary values are accepted for the nested Warp, Tone, Adaptance,
Appearance, Export, and both Direct Focus settings. Their field names are the same as the Python
dataclasses and JSON CLI.

Warp weights its hue-interpolated exposure in stops by
`C² / (C² + (h · |J_A|)²)`, where `C` is incoming chroma and `h` is Warp's
`half_influence_saturation`. Half the selected stops apply at `C = h · |J_A|`
for nonzero lightness. Exact neutrals, including black, receive zero stops.
Chromatic inputs at zero lightness receive full exposure. The common gain
`2^(selected_stops · weight)` lies between `2^(-0.5)` and `2^0.5`. The
inverse first undoes the hue and spread transform to recover the incoming
saturation, then reverses the weighted exposure.

Adaptance places each tone-interpolated target `T` with a direct rational step.
For source opponent coordinates `p`, reach `R = h · |J_A|` using Adaptance's
own Half-Influence Saturation setting, and
`w = (R² + 1.25|T|²) / (R² + |T|² + |p + T/2|²)`, the output is `p + wT`.
This maps neutral to the target and the opposite target to neutral. For an
infinitesimal tint the weight tends to `R²/(C² + R²)`, complementary to Warp
exposure. Finite tints broaden the response around `−T/2`. The directional
derivative along the tint is bounded below by `1 − 15√3/32 > 0`. The inverse
recovers its unique source multiplier on `[0, 1.25]` by scalar bisection.

Appearance's shadow and highlight controls are measured in stops. Each control
uses a smooth Tone Crossover weight and a saturation fade `C/(C + K)`, where
`K = (35/(75·9)) · |J_A|`. Its applied gain is
`2^(selected_stops · crossover_weight · C/(C + K))`. Saturation Contrast applies before these tonal gains. The inverse recovers
the source radius for the saturation-dependent tonal gain, then reverses
Saturation Contrast. At the strongest reduction of four
stops, the radial derivative divided by the applied gain is at least
`1 − ln(2) > 0`.

## Direct Focus Output

For Resolve parity, disable the reference H-K guard and subtractive density and leave
the separate Export saturation compression off. Use one peak setting across
Tone and Adaptance. Selecting different Peak Nits on Resolve's separate Tone
and Adaptation nodes gives undefined DCTL behavior. The reference model uses
Tone's peak for Adaptance. The following Python
and CLI examples use the default Linear Rec.709 RGB adapter.

```python
grade = Model(Settings(output_density={"amount": 0.},
                       output_direct_focus={"amount": 1.2}), hk_guard=False)
rgb = grade.forward([0.28, 0.22, 0.17])
restored = grade.inverse(rgb)
```

```json
{"operation":"forward","values":[0.28,0.22,0.17],"hk_guard":false,
 "output_density":{"amount":0},"output_direct_focus":{"amount":1.2}}
```

| Control | Default | Allowed values |
| --- | --- | --- |
| `amount`, `knee` | 0, 0.4 | [0, 4] and [0, 2] |
| `shadow`, `highlight` | 10, 985 | [1, 1093] and [2, 1094], strictly increasing |
| `maximum_slope`, `distance` | 0.4, 1 | [0, 1] and [0.25, 4]. Keep slope times knee at or below 0.9. |
| `handles` | six 50s | Absolute focus lightnesses in [0, 100] at 30°, 90°, 150°, 210°, 270° and 330° |
| `limit_to_gamut`, `gamut` | true, 0 | Boolean and integer selector for ACEScg (0), Rec.2020 (1) or Rec.709 (2) |

To select Direct Focus Density, use `output_direct_focus_density` in place
of `output_direct_focus`. Replace `shadow`, `highlight`, `maximum_slope`
and `distance` with `focus_density` in [0, 1]. The default 0.4 matches
Direct Focus at its default knee. The slope bound is
`focus_density · 0.9 / max(knee, 0.9)`. A zero setting keeps lightness
fixed and leaves the chroma shoulder active when `amount` is positive.

`direct_focus_output(wire, settings)` accepts either `DirectFocusOutputSettings`
or `DirectFocusDensityOutputSettings` and maps physical cone responses to D65
XYZ. Use `inverse=True` to recover the wire from XYZ. Both accept arrays
of shape `(..., 3)`. The model's `forward_native(export=False)` bypasses
both Export and Direct Focus.

Periodic smoothstep interpolation selects the focus for each hue.
The path preserves hue, the sign of lightness, and the neutral intercept
`I = Y(|J_A|) − m C` on the reciprocal lightness axis. Recomputing that
intercept from the target recovers the slope and knee intersection. For
excess chroma `e` above that intersection the shoulder gives
`e′ = e / (1 + amount · e / 100)`. Its inverse is
`e = e′ / (1 − amount · e′ / 100)` for `amount · e′ < 100`.
At zero and at or above cube white in magnitude the path is horizontal.

The limiter runs last, even at zero strength. It samples the DCTL's uint16
capacity atlas and applies one RGB face correction. The inverse requires
the unchanged interior of this operation. Signed lightness must lie strictly
between black and cube white, all selected RGB channels must lie in
`(0, 1024)`, and nonzero chroma must be strictly below the repaired
capacity for that lightness and hue. The reference allows for conversion
roundoff when rejecting the clipped white and chroma boundary. With the
limiter off, the selected gamut has no effect. Both directions require
physical response magnitudes below 400.

An inadmissible target raises `DirectFocusDomainError` in the stage API.
The model marks that row `invalid` without searching for a preimage of
a clipped color. The CLI encodes its three channels and residual as JSON
`null`. The analytic output inverse and the full grade's numerical
residual check have separate scopes.

## Warp invertibility

Every `Warp6Settings` is checked before evaluation. The runtime certificate
checks the radial-anchor winding and bounds determinant and angular derivative
in each interpolated sector. Settings that fail this check raise a `ValueError`
when constructing `Warp6` or `Model`.

The DCTL control domain is broader than the analytically proven box. The
conservative box permits all six exposure stops to use their full `[-0.5, 0.5]`
range, with each radial and perpendicular spread within `[-10, 10]` percent and
each hue offset within `[-12°, 12°]`. Within this box, anchor matrices differ
from identity by at most `171/500` in operator norm. Interpolation preserves
that bound. The determinant is at least `108241/250000`, the angular Jacobian
numerator is at least `116137/39250000`, and adjacent radial-anchor gaps are at
least 36 degrees. The resulting hue map has degree one and positive radial
scale, which proves a unique inverse ray and positive scale recovery.

`Warp6Settings.conservative_invertibility_witness` returns a
`Warp6InvertibilityWitness` when the settings lie in this box and returns
`None` otherwise. `warp6_certificate(settings)` reports the six radial gaps
when the runtime certificate succeeds. The
[Lean proof](../../../products/perceptual-grade-next-blender/proofs/PerceptualGrade/Warp6.lean)
checks the rational arithmetic margins. The full matrix argument is in
[`warp6.py`](warp6.py). Settings outside the conservative box can still be
accepted by the numerical sector certificate, but are not covered by this
analytic argument.

## Stack and baking

`Stack(settings, directions=None)` composes forward and inverse entries in
working RGB. `apply_native` composes the same entries in native AP1. Inverse
entries must produce roots with verified full-forward residuals; otherwise the
stack raises `ValueError`.

`BakeStack` evaluates the same current CPU `Stack` equations over arrays with
shape `(..., 3)`. `bake_native(values, backend="CPU", checkpoint=None)` returns
an array with the input shape and dtype float64. It processes rows in chunks of
4096, calls `checkpoint` before each chunk and once after the final chunk, and
checks the result of every inverse entry. Empty arrays keep their input batch
shape and still receive the final checkpoint. Invalid shapes, nonfinite
inputs, or failed inverse roots raise an exception. GPU backends and GPU
programs are unsupported and raise `NotImplementedError` or `ValueError`.

## Module map

| Module | Public role |
| --- | --- |
| `model` | `Settings`, `LinearSettings`, `Model`, and complete RGB/XYZ transforms. |
| `warp6` | Six-anchor Warp settings, runtime certificate, analytic witness, forward and inverse maps. |
| `dctl_stages` | Current Tone, Adaptance, and Appearance settings and equations. |
| `export` | Output density, saturation compression, H-K repair, and physical export. |
| `output_direct` | Direct Focus controls, physical response to XYZ transform, limiter and analytic inverse. |
| `inverse` | Complete-forward inverse result and deterministic search. |
| `stack` | Forward and inverse composition. |
| `stack_bake` | Chunked CPU evaluation of native AP1 Stack inputs. |
| `cli` | JSON forward and inverse command-line interface. |

The package retains earlier mathematical experiments in separately named
modules and proof files. They are not part of the current settings schema or
processing path.

## Machine-checked theorem correspondence

The signed appearance conversion uses the coordinate identities
`signed_hk_unique` and `hk_coordinate_inverse`. The current Warp box uses
`warp6_conservative_matrix_error_bound`,
`warp6_conservative_angular_numerator`, and `warp6_conservative_anchor_gap`.
Direct Focus's periodic handle blend and bounded steering are covered by
`direct_focus_smoothstep_bounds`, `direct_focus_blend_bounds`,
`direct_focus_slope_bounded`, and `direct_focus_steering_bounded`. The neutral
intercept and axis intersection each have existence and uniqueness proofs in
`direct_focus_intercept_exists_unique`, `direct_focus_intercept_unique`,
`direct_focus_axis_intersection_exists_unique`, and
`direct_focus_axis_intersection_left`. The rational chroma shoulder is inverted
in both directions by `direct_focus_shoulder_inverse` and
`direct_focus_shoulder_inverse_right`. In the open interval between black
and cube white, `direct_focus_path_preserves_active` proves that points above
the knee stay above it. The inverse therefore takes the same branch.
`direct_focus_path_roundtrip` proves that the inverse recovers lightness
magnitude and chroma from the mapped point by recomputing the intercept and
knee. `direct_focus_output_core_roundtrip` covers both unchanged dispatch
branches and the active shoulder. `direct_focus_signed_output_left_inverse`
also covers negative, zero, and over-white lightness when limiting is disabled.
`direct_focus_horizontal_roundtrip` proves the shoulder inverse on the
horizontal path. With limiting enabled, `direct_focus_output_left_inverse`
composes the path with an atlas lookup and clipped face correction. Recovery
requires a strict RGB interior point and chroma below the repaired cutoff.
`direct_focus_capacity_rejects_clipped` proves that a radius at or above the
atlas lookup maps to its repaired cutoff and rejects that boundary when the
cutoff is positive. The proof treats the fitted atlas as an input. It does not
prove that runtime atlas samples conservatively bound the selected RGB cube.

`direct_focus_density_bounds` proves the derived maximum slope is in [0, 1]
and its product with the knee is at most 0.9. The two specializations
`direct_focus_density_signed_output_left_inverse` and
`direct_focus_density_output_left_inverse` establish the corresponding
round trips with the fixed distance and transitions.
