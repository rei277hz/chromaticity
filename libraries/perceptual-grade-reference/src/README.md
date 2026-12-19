# Perceptual Grade reference package

The package `color_tools.perceptual_grade_reference` implements the reference
float64 model, including forward and inverse RGB/XYZ evaluation. Public
settings, model, stack, Warp, inverse result, and bake interfaces are exported
from the package root.

```python
from color_tools.perceptual_grade_reference import (
    LinearSettings, Model, OutputSettings, Settings, Warp6Settings, output_rgb,
)

settings = Settings(
    linear=LinearSettings(exposure=0.5),
    warp=Warp6Settings(
        exposure_stops=(0.25, 0., 0., 0., 0., -0.25),
    ),
)
model = Model(settings, space="ACEScg")
rgb = model.forward([[0.18, 0.18, 0.18]])
restored = model.inverse(rgb)
finished = output_rgb(rgb, OutputSettings(cyan_limit=1.2, magenta_limit=1.3))
```

Run the JSON CLI through Buck2 with remote execution.

```sh
buck2 run --remote-only //libraries/perceptual-grade-reference:evaluate
```

## Processing model

An open Grade runs Linear → Warp → Tone → Adaptance → Appearance. It decodes
the physical cone responses to signed XYZ D65 at a 203-nit viewing reference.
RGB adapters support Linear Rec.709, Linear Rec.2020 and ACEScg.

The CLI returns this open result by default. On forward requests an explicit
`output` object applies Output once. An empty object selects reset AP1.
Inverse requests always solve for the open Grade and ignore Output settings.
Clipped or compressed colors cannot in general be recovered.

Inverse evaluation reports a normalized forward residual and a `root`,
`approximate`, or `invalid` status for each input. The deterministic search
does not prove global reachability or enumerate every root.

## Settings contract

| Stage | Settings | Defaults and ranges |
| --- | --- | --- |
| Linear | `exposure`, `source_xy`, `balance`, `spread`, `heading`, optional `matrix` | Source-white transform and directional controls precede cone encoding. |
| Warp | Six-element `exposure_stops`, `radial_spread`, `radial_hue_offset`, `perpendicular_spread`, `perpendicular_hue_offset`, and shared `neutral_protection` | Stops range from −0.5 to 0.5. Neutral Protection defaults to 0.25 in [0.05, 1]. |
| Tone | `input_nits`, `fit`, `reference_nits`, `peak_nits`, `black_compression_nits` | The three adjustable tone landmarks are strictly increasing. White remains fixed at 203 nits. |
| Adaptance | Four `targets` a/b pairs | Targets default to zero and range from −100 to 100 per coordinate. |
| Appearance | `saturation_contrast`, `saturation_pivot`, `shadow_chroma`, `highlight_chroma`, `tone_crossover`, `tone_crossover_width` | Contrast defaults to 1. Other defaults and ranges follow the corresponding dataclass fields. |
| Appearance, final shoulder | `chroma_compression_strength`, `saturation_knee`, `compression_slope` | Defaults are 0, 0.65 and 0. Ranges are [0, 4], [0, 0.95] and [−1, 1]. |
| Output | `limit_to_gamut`, `gamut`, `cyan_threshold`, `magenta_threshold`, `yellow_threshold`, `cyan_limit`, `magenta_limit`, `yellow_limit`, `roll_off` | Limiting defaults to true. Gamut defaults to `ap1` and accepts `rec2020` or `rec709`. Thresholds default to 0.8 in [0, 1], limits to 1 in [1, 2], and Roll-off to 1.2 in [0.5, 4]. |

Each Grade stage accepts a nested dictionary with the same names as its Python
dataclass fields. In a CLI request, place all Output fields under `output`.

## Warp Exposure

Warp linearly interpolates Exposure stops across its six hue anchors,
including the 330° to 30° seam. For incoming raw modCAM16
saturation `S = C / |J_A|`, shared Neutral Protection value `h`, and interpolated
exposure stops `e`, the weight and gain are

```text
w    = S² / (S² + h²)
gain = 2^(e · w)
```

Exposure scales `J_A` and both opponent coordinates together. Neutral inputs,
including black, receive no exposure. Chromatic inputs at `J_A = 0` receive
the full interpolated stops. The inverse first undoes the hue and spread
transform, then uses the recovered incoming saturation to reverse exposure.

## Adaptance

The four a/b pairs are offsets for Shadows, Midtones, White and Highlights.
At each absolute post-Tone lightness, linearly interpolate between the Tone
output anchors, starting at zero at black and holding the last target above
Highlights. Add that offset at every saturation, preserving signed achromatic
lightness. Inverse evaluation subtracts the same offset.

## Appearance shoulder

The last Appearance operation preserves hue and the sign of `J_A`. A strength
of zero bypasses it. Saturation Knee uses the same compressed coordinate as
Saturation Pivot. Decode it with `k = (34.09902169100728 / 75) u / sqrt(1 − u²)`.
The product of `k` and the absolute slope must be at most 0.90.
For positive `j = |J_A|`, the path preserves `F(j) − slope × C`, with
`F(j) = 120 − 3600/j` below 60 and `F(j) = j` from 60 upward. The slope
eases to zero at black and stays constant through highlights. At zero
lightness, the shoulder changes chroma only.

The forward path compresses the chroma excess `e` beyond its intersection
with `C = k |J_A|` to `e / (1 + strength × e / 100)`. Inverse Appearance
expands this excess before reversing tonal chroma and saturation contrast.
The stage raises `ValueError` when the inverse denominator is nonpositive.
This holds for both array and extended-range scalar evaluation.

## Output limiter

`output_rgb(rgb, settings)` operates directly on selected-gamut linear RGB.
`output_xyz(xyz, settings)` takes XYZ D65, maps through the selected gamut,
and returns XYZ D65. The ACEScg transform uses Bradford adaptation. Both
functions accept an `OutputSettings` instance. Bypass preserves signed input.

For peak A ≤ 0 the result is black. Otherwise Cyan, Magenta and Yellow act
independently on red, green and blue deficits d = 1 − channel/A. For d ≤ T
the channel stays unchanged. For d ≥ L it becomes zero. T = 1 or L = 1
clips negative values to zero. Between the endpoints the result is

    w = 1 − T
    k = 1 − (w / (L − T))^p
    channel = A (w − (d − T) / (1 + k ((d − T) / w)^p)^(1/p))

The positive peak is preserved without an upper bound. Hue and lightness may change.

## Stack and baking

`Stack(settings, directions=None)` composes forward and inverse entries in
working RGB. `apply_native` composes them in native AP1. Inverse entries must
produce roots with verified full-forward residuals.

`BakeStack` evaluates the current CPU Stack equations over arrays shaped
`(..., 3)`. GPU backends and GPU programs are unsupported.

## Module map

| Module | Public role |
| --- | --- |
| `model` | Settings, Model, and complete RGB/XYZ transforms. |
| `warp6` | Six-anchor Warp settings, runtime certificate, forward and inverse maps. |
| `dctl_stages` | Tone, Adaptance, and Appearance settings and equations. |
| `output` | Forward RGB compression and XYZ adapter. |
| `export` | Native AP1 input projection. |
| `inverse` | Complete-forward inverse result and deterministic search. |
| `stack` | Forward and inverse composition. |
| `stack_bake` | Chunked CPU evaluation of native AP1 Stack inputs. |
| `cli` | JSON forward and inverse command-line interface. |

## Machine-checked theorem correspondence

The Warp conservative arithmetic bounds are recorded by
`warp6_conservative_matrix_error_bound`,
`warp6_conservative_angular_numerator`, and
`warp6_conservative_anchor_gap`. The forward Output proofs cover
`output_reset`, `output_black`, `output_peak`, `output_bounds`, and
`output_unbounded` in real arithmetic.
