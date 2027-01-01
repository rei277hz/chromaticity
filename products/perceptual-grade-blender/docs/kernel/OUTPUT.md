# PG 0.1.4 Output

Output is a forward-only operation on scene RGB. A Grade node runs it once
after the open Grade. A Stack node runs it once after the composed LUT,
including an empty Stack. A disconnected Grade datablock leaves Output
available. **Gamut Compression** defaults to on and **Clip Negative** defaults
to off. Disabling compression preserves its three slider values and bypasses the shoulder.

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

The table's precision measurements cover positive J through 10,000 nits
of neutral equivalent lightness. Higher values have no precision guarantee.
Negative J uses the same radius at its magnitude and retains its sign.

The CPU evaluator skips the hue lookup for points certainly below
Protection. Let `U` be the largest of the table's positive ratios, increased
by a relative `1e-12` margin for rounding. Both interpolation weights lie
in [0, 1], so the interpolated ratio is at most `U`. The capacity is at
least `r/U`. Only points with `c > k × r/U` need the full lookup. This
preserves the zero-capacity case, where any nonzero chroma goes through
the shoulder.

## Gamut compression

Let `k` be Protection (default 0.85), `s` be Compression Reach (default 1)
and `p = 1.2`. Disabling compression sets the effective travel to zero.
Compute the coefficient once when binding the node's private inputs.

    z = (1−k) × (1−s)
    a = 1 − (z / (z + 0.2 × s))^p

Bypass when `a = 0` or `c ≤ k × b`. Otherwise the shoulder starts at
`k × b`. Evaluate the smaller of the excess and width divided by the
larger so that the fractional power's input stays between zero and one.

    e = c − k × b
    w = (1−k) × b
    t = (min(e,w) / max(e,w))^p
    d = 1 + a × t   if e ≤ w, otherwise t + a
    u = k × b + min(e,w) / d^(1/p)

At partial travel the input ratio `c/b = 1 + 0.2 × s/(1−s)` maps to the
boundary. For example, 0.5 maps 120% to 100%. Larger inputs can still
exceed capacity. At full travel, the shoulder approaches capacity
asymptotically. At the default Protection it maps 100% to about 93.42%.
Only full compression limits `u` to `b` to guard against rounding. Positive
travel maps zero capacity (J = 0) to black.

For positive capacity, the ratio `u/b` sets the output chroma as a
fraction of the capacity at the new lightness. Compression Density ranges
from −0.6 to +1. It scales signed lightness according to the change in
compact chroma `u/(u+b) − c/(c+b)`. Evaluate the difference as a product
to avoid cancellation, then look up capacity at the new lightness.

    delta = ((u−c)/(c+b)) × (b/(u+b))
    J′ = J × 2^(4 × Density × delta)
    gain = (u/c) × (B(h, |J′|)/b)

Multiply both opponent axes by `gain`, preserving hue. Positive Density
reduces the magnitude of lightness. Negative Density increases it. Zero
Density keeps the input lightness and uses `u/c` directly. The two
capacity evaluations use direct table indexing and interpolation. There is
no search along a path. Moving Density itself toward negative values can
increase absolute chroma as the color brightens.

After decoding, **Clip Negative** independently clamps negative channels.
Partial compression, signed lightness and approximate table interpolation can
leave negative RGB values. Clipping loses information. Neither operation
participates in Grade inversion. Alpha passes through unchanged.

## Binding and inspection

The [CPU implementation](../../src/kernel/output.py) and [native graphs](../../tools/template_build/output_graph.py)
consume the same Buck-generated `:pg012_capacity[table]` coefficients
as the standard DCTL. Calibration runs offline in LUT-fit. The
immutable 103 × 33 scene image packs primary angles, the four corners of
each inverse-radius cell and six matrix vectors. The runtime verifies
bindings and pixels against the canonical scene data before publication.
Five authored properties feed four private sockets for Protection, the
derived coefficient, Compression Density and Clip Negative. Changing Output
leaves both Grade banks and the Stack LUT untouched. Bake receipts include
the switch and physical settings. The coefficient is always derived.

**Affected Only** displays mapped pixels whose RGB actually changed.
Unaffected RGB becomes black and alpha is preserved. Inspection ends
before a bake, save or render. See the [Gizmo design](../GIZMO_DESIGN.md)
and the [Output tests](../../tests/numerical/test_output.py).

The [Lean proofs](../../../../libraries/perceptual-grade-lut-fit/proofs/PerceptualGrade/Compression.lean)
show that increasing Compression Reach cannot increase relative chroma at
fixed Protection. Full compression stays within the sampled capacity at the
new lightness. These are real-arithmetic properties before clipping.
They do not guarantee nonnegative decoded RGB or bound the absolute M
change when Density moves.
