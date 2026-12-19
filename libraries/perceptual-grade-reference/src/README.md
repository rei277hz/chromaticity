# Perceptual Grade reference package

The package `color_tools.perceptual_grade_reference` implements the reference
float64 model, including forward and inverse RGB/XYZ evaluation. Public
settings, model, stack, Warp, inverse result, and bake interfaces are exported
from the package root.

```python
from color_tools.perceptual_grade_reference import (
    LinearSettings, Model, OutputSettings, Settings, Warp6Settings,
)

settings = Settings(
    linear=LinearSettings(exposure=0.5),
    warp=Warp6Settings(
        exposure_stops=(0.25, 0., 0., 0., 0., -0.25),
    ),
    output=OutputSettings(gamut="ap1", cyan_limit=1.2, magenta_limit=1.3),
)
model = Model(settings)
rgb = model.forward([[0.18, 0.18, 0.18]])
restored = model.inverse(rgb)
```

Run the JSON CLI through Buck2 with remote execution.

```sh
buck2 run --remote-only //libraries/perceptual-grade-reference:evaluate
```

## Processing model

The stages run Linear → Warp → Tone → Adaptance → Appearance → Output.
Output converts physical cone responses to XYZ and optionally limits them to
the selected RGB cube. The RGB adapter can be Linear Rec.709, Linear Rec.2020,
or ACEScg. The limiter gamut is selected independently of that adapter.

The model uses D65 and a 203-nit viewing reference. It accepts finite signed
RGB and XYZ inputs and keeps HDR values in the opened grading chart until
Output. The limiter is enabled by default for AP1. It maps chroma against
the local J–C boundary while preserving lightness and hue.
The clipped black and shared cube-white endpoints have no unique inverse.
Limited inverse evaluation also requires a strict RGB interior point and
chroma below the repaired capacity.

Inverse evaluation reports a normalized forward residual and a `root`,
`approximate`, or `invalid` status for each input. The deterministic search
does not prove global reachability or enumerate every root.

## Settings contract

| Stage | Settings | Defaults and ranges |
| --- | --- | --- |
| Linear | `exposure`, `source_xy`, `balance`, `spread`, `heading`, optional `matrix` | Source-white transform and directional controls precede cone encoding. |
| Warp | Six-element `exposure_stops`, `radial_spread`, `radial_hue_offset`, `perpendicular_spread`, `perpendicular_hue_offset`, and shared `half_influence_saturation` | Stops range from −0.5 to 0.5. Half-influence saturation defaults to 0.25 in [0.05, 1]. |
| Tone | `input_nits`, `fit`, `reference_nits`, `peak_nits`, `black_compression_nits` | The three adjustable tone landmarks are strictly increasing. White remains fixed at 203 nits. |
| Adaptance | Four `targets` a/b pairs and `half_influence_saturation` | Targets default to zero in [−100, 100]. Half-influence saturation defaults to 0.25 in [0.05, 1]. |
| Appearance | `saturation_contrast`, `saturation_pivot`, `shadow_chroma`, `highlight_chroma`, `tone_crossover`, `tone_crossover_width` | Contrast defaults to 1. Other defaults and ranges follow the corresponding dataclass fields. |
| Output | `limit_to_gamut`, `gamut`, `cyan_threshold`, `magenta_threshold`, `yellow_threshold`, `cyan_limit`, `magenta_limit`, `yellow_limit`, `roll_off` | Limiting defaults to true. Gamut defaults to `ap1` and accepts `rec2020` or `rec709`. Thresholds default to 0.8 in [0, 1], limits to 1 in [1, 2], and Roll-off to 1.2 in [0.5, 4]. |

Each stage accepts a nested dictionary with the same names as its Python
dataclass fields. In a CLI request, place all Output fields under `output`.

## Warp Exposure

Warp linearly interpolates Exposure stops across its six hue anchors,
including the 330° to 30° seam. For incoming raw modCAM16
saturation `S = C / |J_A|`, shared half-influence value `h`, and interpolated
exposure stops `e`, the weight and gain are

```text
w    = S² / (S² + h²)
gain = 2^(e · w)
```

Exposure scales `J_A` and both opponent coordinates together. Neutral inputs,
including black, receive no exposure. Chromatic inputs at `J_A = 0` receive
the full interpolated stops. The inverse first undoes the hue and spread
transform, then uses the recovered incoming saturation to reverse exposure.

## Output limiter

`output_xyz(responses, settings)` converts physical response triples to XYZ.
It accepts an `OutputSettings` object or dictionary.
Passing `inverse=True` converts XYZ back to response triples
when they lie in the strict inverse domain. `OutputDomainError` signals an
inadmissible target. The model marks such inverse rows invalid, and the CLI
encodes their value and residual as JSON `null`.

At each lightness and hue, Output looks up the boundary chroma and decodes
that point to the selected gamut's RGB. Each channel's deficit from the
largest channel, raised to the fourth power and normalized across channels,
gives the weight for cyan, magenta, or yellow respectively. These weights
blend both Threshold and Limit. The ACES 1.3 shoulder acts on chroma divided
by the boundary chroma. For input ratio `x`, blended Threshold `t`, blended
Limit `l`, and Roll-off `p`, it evaluates

```text
w = 1 − t
k = 1 − (w / (l − t))^p
f(x) = t + (x − t) / (1 + k ((x − t) / w)^p)^(1/p)
```

The shoulder starts at Threshold and maps Limit exactly to the boundary.
Higher inputs clip there. Limit 1 or Threshold 1 gives ordinary hard clipping.

Output applies one RGB face repair to the mapped chroma.
It maps nonpositive lightness to black and
lightness at or above cube white to the shared cube-white endpoint. The
inverse rejects those clipped endpoints, RGB cube boundaries, and chroma at
or above repaired capacity. Inside the boundary it analytically inverts
the shoulder using the same local weights. Disabling limiting bypasses
compression and clipping while preserving the signed physical conversion.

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
| `output` | J–C gamut compression and limiting, physical conversion, and inverse domain. |
| `export` | Native AP1 input projection. |
| `inverse` | Complete-forward inverse result and deterministic search. |
| `stack` | Forward and inverse composition. |
| `stack_bake` | Chunked CPU evaluation of native AP1 Stack inputs. |
| `cli` | JSON forward and inverse command-line interface. |

## Machine-checked theorem correspondence

The Warp conservative arithmetic bounds are recorded by
`warp6_conservative_matrix_error_bound`,
`warp6_conservative_angular_numerator`, and
`warp6_conservative_anchor_gap`. For hard clipping, the horizontal limiter
capacity model proves
`output_cutoff_le_atlas`, `output_capacity_identity`,
`output_limiter_capacity_left_inverse`, and
`output_capacity_rejects_clipped`. These theorems treat the fitted capacity
atlas as input and do not prove that runtime interpolation conservatively
bounds the selected RGB cube.
