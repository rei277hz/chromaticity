# PG 0.1 Output

Output is a forward-only operation on scene RGB. A Grade node runs it once
after the open Grade. A Stack node runs it once after the composed LUT,
including an empty Stack. A disconnected Grade datablock leaves Output
available. Strength defaults to zero and Clip Negative defaults to off.

## Chroma compression

Encode signed scene RGB in the open appearance chart. For chroma `c`, hue
`h` and absolute lightness `j = |J_A|`, look up capacity `b = B(h,j)` in
the scene gamut. The table describes a nonnegative RGB cone with no peak.
Its rows follow the three primary hue ridges as lightness varies.

Let `p = c/(c+b)` and `d = 4 × Density`. The shared path crosses the gamut
boundary at lightness `jb = j × 2^(d × (0.5−p))`, with chroma `cb = B(h,jb)`.
The knee starts at `s = Knee × cb`. Neutrals and colors at or below `s`
pass through untouched. Above the knee, write `e = c−s` and `w = cb−s`.

    retained = min(e,w) / (1 + sqrt(min(e,w) / max(e,w)))²
    out = (1−Strength) × c + Strength × min(cb, s + retained)

The full-strength curve approaches capacity asymptotically. For nonzero
Density, interpolate the position of `out/(out+cb)` in the 64 cells on
the occupied half of the ray. The endpoints are exact. Each interior
sample at `t` uses `a = t × B(h, jb × 2^(d × (t−0.5)))` and returns
`a/(a+(1−t)×cb)`. Scale signed lightness by `2^(d × (t−p))` and both
opponent axes by `out/c`. At zero capacity scale chroma by `1−Strength`.
This table interpolation is exclusive to forward Output.

After decoding, **Clip Negative** independently clamps negative channels.
Partial strength, signed lightness and approximate table interpolation can
leave negative RGB values. Clipping loses information. Neither operation
participates in Grade inversion. Alpha passes through unchanged.

## Binding and inspection

The [CPU implementation](../../src/kernel/output.py) and [native graphs](../../tools/template_build/output_graph.py)
consume the same Buck-generated coefficients as the standard DCTL. The
immutable 103 × 33 scene image packs primary angles, the four corners of
each inverse-radius cell and six matrix vectors. The runtime verifies
bindings and pixels against the canonical scene data before publication.
The four node properties feed private sockets, so changing Output leaves
both Grade banks and the Stack LUT untouched. Bake receipts include them.

**Affected Only** displays mapped pixels whose RGB actually changed.
Unaffected RGB becomes black and alpha is preserved. Inspection ends
before a bake, save or render. See the [Gizmo design](../GIZMO_DESIGN.md)
and the [Output tests](../../tests/numerical/test_output.py).
