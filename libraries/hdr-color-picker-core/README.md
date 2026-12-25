# HDR picker numerical core

`color_tools.hdr_color_picker_core` decodes the web picker's modCAM16-HK
coordinates into XYZ-D65. It checks the selected linear RGB cube and maps
valid picks to scene-linear ACEScg with Bradford adaptation. The five modes
share the same coordinate system. Each mode specifies an RGB basis and channel
limit for cube membership. The Blender adapter handles display transforms and
brush assignment.

`//libraries/hdr-color-picker-core/tests:math` checks coordinate parity with
the independent web reference, round trips, and all five gamut boundaries.
The fixtures in `tests/fixtures/legacy_rust.json` archive the earlier
finite log-radius mapping.

## Coordinates

Lightness is absolute `J_HK`, with the 203-nit reference white at 100. The
disk uses centered Cartesian coordinates `(-r sin(h), r cos(h))`, where
`r = s / hypot(k, s)`, raw saturation `s = C / |J_A|`, and
`k = 34.09902169100728 / 75`. The D65 neutral lies at the center. Hue and raw
saturation are independent of lightness. The decoder rejects the unit-circle
rim, which represents infinite saturation.

## Radius fit provenance

The original fit expressed saturation in units of `75 * s` and chose
`K = 34.09902169100728` with no cubic term. The deployed scale `k` expresses
the same curve in raw saturation units. `tools/fit_radius.py` reproduces the
original fit using deterministic RGB endpoint pairs with 70% Rec.709 SDR,
20% P3 HDR, and 10% Rec.2020 HDR weights. The report records the workload,
optimizer settings, and held-out CAM16-UCS interpolation scores.

```sh
buck2 build --remote-only //libraries/hdr-color-picker-core:radius_fit
```

`//libraries/hdr-color-picker-core/tests:radius_fit` checks the generated
report and the rescaled runtime constant.

See [GOAL.md](GOAL.md) and [CHECKLIST.md](CHECKLIST.md) for the original fit's
scope and acceptance criteria.
