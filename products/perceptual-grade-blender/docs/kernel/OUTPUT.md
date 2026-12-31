# PG 0.1.3 Output

Output is a forward-only operation on scene RGB. A Grade node runs it once
after the open Grade. A Stack node runs it once after the composed LUT,
including an empty Stack. A disconnected Grade datablock leaves Output
available. Strength defaults to zero and Clip Negative defaults to off.

## Relative Chroma

A native Grade reuses the signed JMh values after Warp Exposure.
A Stack starts with interpolated scene RGB and encodes it into JMh.
For colorfulness `c = M`,
hue `h` and absolute lightness `j = |J|`, look up capacity `b = B(h,j)` in
the scene gamut. The table describes a nonnegative RGB cone with no peak.
Its rows follow the three primary hue ridges as lightness varies.
For neutral response magnitude `r = white_response × (j/100)^(1/gamma)`,
index rows by `r/(r+0.5)`. Interpolate the reciprocal ratios `r/M_limit`
over the neighboring hue and response samples, then divide r by that
result. The 33 rows each have three primary angles and 96 ratios.

The shoulder starts at `s = Knee × b`. Neutrals and colors at or below
`s` pass through untouched, regardless of Density. Above the knee, write
`e = c−s` and `w = b−s`. Evaluate the shoulder at the input lightness.

    retained = min(e,w) / (1 + sqrt(min(e,w) / max(e,w)))²
    u = (1−Strength) × c + Strength × min(b, s + retained)

At full Strength, `u` approaches capacity asymptotically. The ratio `u/b`
sets the output chroma as a fraction of the capacity at the new lightness.
For example, with input chroma at the boundary, Knee 0.5 and full Strength,
the output uses 62.5% of the available capacity at every Density setting.
For an AP1 boundary color at J = 75 and hue 32°, input M is 119.38.
Lowering Density from 0 to −0.6 raises output M from 74.61 to 88.27.
The brighter color has more available capacity and still uses 62.5% of it.

Density ranges from −0.6 to +1. At fixed Density, increasing Strength
cannot increase absolute chroma in the three calibrated tables. Density
scales signed lightness according to the
change in compact chroma `u/(u+b) − c/(c+b)`. Evaluate the difference as a
product to avoid cancellation, then look up capacity at the new lightness.

    delta = ((u−c)/(c+b)) × (b/(u+b))
    J′ = J × 2^(4 × Density × delta)
    gain = (u/c) × (B(h, |J′|)/b)

Multiply both opponent axes by `gain`, preserving hue. Positive Density
reduces the magnitude of lightness. Negative Density increases it. Zero
Density keeps the input lightness and uses `u/c` directly. When capacity
is zero, keep signed lightness and scale chroma by `1−Strength`. The two
capacity evaluations use direct table indexing and interpolation. There is
no search along a path. Moving Density itself toward negative values can
increase absolute chroma as the color brightens.

After decoding, **Clip Negative** independently clamps negative channels.
Partial strength, signed lightness and approximate table interpolation can
leave negative RGB values. Clipping loses information. Neither operation
participates in Grade inversion. Alpha passes through unchanged.

## Binding and inspection

The [CPU implementation](../../src/kernel/output.py) and [native graphs](../../tools/template_build/output_graph.py)
consume the same Buck-generated `:pg012_capacity[table]` coefficients
as the standard DCTL. Calibration runs offline in LUT-fit. The
immutable 103 × 33 scene image packs primary angles, the four corners of
each inverse-radius cell and six matrix vectors. The runtime verifies
bindings and pixels against the canonical scene data before publication.
The four node properties feed private sockets, so changing Output leaves
both Grade banks and the Stack LUT untouched. Bake receipts include them.

**Affected Only** displays mapped pixels whose RGB actually changed.
Unaffected RGB becomes black and alpha is preserved. Inspection ends
before a bake, save or render. See the [Gizmo design](../GIZMO_DESIGN.md)
and the [Output tests](../../tests/numerical/test_output.py).
