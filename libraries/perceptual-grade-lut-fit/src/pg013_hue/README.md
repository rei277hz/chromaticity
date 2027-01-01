# PG-Hue-001 · Gradient review

This study asks where a smooth input hue ramp develops sharp changes and
whether the viewer prefers the smoother result. It uses only LUT-fit’s
[PG 0.1.3 model](../pg013_model.py). It bypasses open Grade edits and sends
points directly to Relative Chroma Output, with negative clipping disabled.
The experiment requires neither training charts nor photographs.

## Review

Use a color-managed browser. Open **Guide** for the controls. Review
three blocks of 12 SDR pairs, followed by one block of 12 HDR pairs. For
the last block enable HDR and use a display and browser that support
1,000-nit Rec.2100-PQ PNGs. The browser's dynamic range query is advisory.
Use the CSV export to move between devices if needed.

1. Toggle A, B and Both with **1**, **2** and **3**. Inspect at native
   resolution with **Z**, drag to pan both views, and use **F** to fit.
2. Trace each gradient horizontally. Judge smoothness first, then pick
   the rendition you would use. Watch for edges, abrupt changes in rate,
   reversals, and detail disappearing into a patch of flat color. Ignore
   the intentional dividers.
3. Press **A** or **B** for a winner, **S** for indistinguishable,
   **T** for visibly different but tied, or **N** for neither acceptable.
   Enter notes before the second vote, which advances the review. Arrow
   keys change pairs. Undo revisits the previous vote.
4. Back up with CSV. The browser keeps scores locally. Export
   `PG-Hue-001-scores.json` after all 96 answers.

## Reproduce the packet

Run from the repository root. The Buck targets use the pinned OCIO
configuration, OpenDRT host, browser and model tables. The browser checks
run offline on remote workers.

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1.3
buck2 test --remote-only "$fit:pg013-hue-tests"
buck2 build --remote-only "$fit:pg013-hue-site" --out "$dest/hue-review-001"
buck2 build --remote-only "$fit:pg013-hue-packet[key]" --out "$dest/hue-key-001.json"
buck2 build --remote-only "$fit:pg013-hue-audit" --out "$dest/hue-audit-001"
```

Mount **only the site**. Keep the key and audit private until voting is
complete. Plain HTTP is intended for a trusted network. The following
example assumes a free port 30080 and the workspace image already present.

```sh
image=$(docker inspect --format '{{.Image}}' rei-workspace)
docker run --detach --name perceptual-grade-hue-review-001 --pull=never \
  --restart unless-stopped --read-only --cap-drop=ALL --security-opt=no-new-privileges \
  --user 65534:65534 --workdir /site --publish 0.0.0.0:30080:8080 \
  --mount "type=bind,src=$PWD/$dest/hue-review-001,dst=/site,readonly" \
  --health-cmd 'curl --fail --silent --show-error --head http://127.0.0.1:8080/index.html' \
  --health-interval 1m --health-start-period 12s --health-start-interval 3s --health-timeout 4s \
  --entrypoint /usr/bin/python3 "$image" -I -B -u -m http.server 8080 --bind 0.0.0.0 --directory /site
```

Keep one complete export under `libraries/perceptual-grade-lut-fit/scores/`
as `PG-Hue-001-scores.csv` or `PG-Hue-001-scores.json`. The results target
requires both answers for every pair in order and the study ID of the
matching key. The CSV carries that ID on every row. The ID covers the chart
specification, calibration, assignments, scene signal hashes and PNGs.

```sh
buck2 build --remote-only "$fit:pg013-hue-results" --out "$dest/hue-results-001"
```

## Experiment design

Each row of a [chart](charts.py) fixes J and M while hue advances uniformly.
E(J) is the neutral cone response times a single upper bound on M per
response across all three shipping tables, including the interpolation
row above 10,000 nits. It is independent of hue. Scaling each column by
its own gamut boundary would put the bends under investigation into
the input. J is given in neutral-equivalent scene nits, with J = 100 at
203 nits. Saturation at fixed positive J is proportional to M.

| 1,920 × 1,080 chart | Input J in equivalent nits | M | Hue |
|---|---:|---|---|
| Top | 36.54 | Neutral to 32 E(J), exponential ramp | 0–360° |
| Middle | 0.1 to 1,000, logarithmic | 32 E(J) | 0–360° |
| Bottom | 3.65 | Same ramp as top | −10–70°, 90–170°, 175–295° |

The ramps rise upwards. Angular intervals exclude the right endpoint.
These synthetic extremes can exceed photographic scene values by orders
of magnitude. Use them to locate potential failures. Their frequency in
this packet says little about how often they occur on photographs.

There are 28 single-control comparisons. Each of seven views compares
Strength 0 and 1, Density −0.6 and 0, Density +1 and 0, and Knee 0 and
0.99999. Other settings stay at Strength 1, Knee 0.65 and Density 0.
Direct sRGB, AgX and Khronos PBR Neutral receive linear Rec.709. ACES 2.0
and OpenDRT v1.1.0 receive AP1 for both SDR and HDR. Direct sRGB clips to
the display interval with no rendering transform.

A further 14 pairs hold PG Output in AP1 fixed, once off and once at
full Strength. Each pair of the four SDR rendering transforms competes
at each setting, as do the two HDR transforms. AgX and Khronos receive
the same AP1 signal converted to Rec.709 through adapted XYZ, keeping
negative channels. SDR PNGs are RGB16 sRGB with ICC. HDR PNGs are RGB16
full-range Rec.2100 PQ with cICP (9, 16, 0, 1) and absolute 1,000-nit
ceiling. Neither branch uses a canvas for display.

The [schedule](review.py) includes three identical checks and three
reversed repeats. A and B each appear first six times per block. The
[analysis](votes.py) keeps checks separate, decodes agreement by
rendition, and reports smoothness and preference independently. The
results describe a single observer.

## Private audit

- `report.md` and 11 linked SVGs compare the boundary, scene response,
  display steps and paired changes. The JSON stores the corresponding
  peak locations, input coordinates, local slopes, pixel codes and
  comparisons. The `pg013-hue-measurements` target provides the underlying
  per-ring JSON and plot traces.
- [Geometry](geometry.py) checks AP1, Rec.2020 and Rec.709, with 76
  settings, eight lightness levels from 0.01 to 10,000 nits, seven M
  levels and 7,200 hue samples per ring. Both capacity lookups must stay
  in the practical lightness range. The independent signed RGB first-exit
  calculation also probes both sides of each of the 96 moving hue knots.
- Density zero keeps J fixed. At nonzero Density, Output shifts J according
  to the change in compact relative chroma and looks up capacity again.
  At full Strength as M tends to infinity, the compact value changes
  from 1 to ½. Thus J′ = J × 2^(−2D) and M′ tends to B(J′,h). The finite
  32× chart is measured separately. The 50 M term belongs to Warp alone.
- [Display measurements](display_audit.py) use 100 × Euclidean Oklab
  for SDR and ΔEITP for HDR. Compare values within a single range.
  Cyclic vector differences include the 360° seam. Identical steps,
  clipped channels and total color travel help identify apparent
  smoothness caused by lost contrast.
- The [raster audit](pixels.py) reads every rendered RGB16 file and
  measures all adjacent horizontal pixels within each panel. Local
  refinement separates suspected value jumps from slope changes. For
  persistent candidates it compares the same shrinking interval through
  PG, scene RGB and available peer transforms. Numerical refinement cannot
  prove continuity, and the encoded pixels cannot establish actual panel
  luminance or the viewer’s preference.

## Review findings

The [observer's export](../../scores/PG-Hue-001-scores.csv) contains 48
complete pairs. The observer found both sides objectionable even on
trials with a winner. Interpret the choices as relative rankings only.
Of 42 primary pairs, 24 had a preferred side, 17 drew Neither and one
was tied. Smoothness had 27 side choices, 14 rejections and one tie.
There were no opposite side choices across the two questions. Two of
three reversed repeats matched on both questions. The other changed
from Neither to Density 0. The identical pairs drew two Same and one Tie.

| Comparison across seven views | Preferred | Smoother |
|---|---|---|
| Knee 0 vs 0.99999 | 7 vs 0 | 7 vs 0 |
| Strength 1 vs 0 at Knee 0.65 | 6 vs 0 | 6 vs 0 |
| Density 0 vs −0.6 | 2 vs 0 | 5 vs 0 |
| Density 0 vs +1 | 4 vs 0 | 3 vs 0 |

The remaining votes were Neither or Tie. All seven comparisons between
display transforms with PG compression disabled drew Neither. At full
Strength the preferences split between AgX (2), ACES (2), OpenDRT (1)
and Neither (2). Each comparison uses the same synthetic stimulus.
There was no direct comparison of Knee 0 and 0.65.

At source, 80.97% of nonblack samples fall outside AP1 and 76.21%
have a negative D65 XYZ component. The median M is 18.9 times the
local AP1 capacity. The middle strip reaches a median of 60.6 times
capacity, with a negative XYZ component in every sample. The 32×
scale in the chart generator refers to an upper bound across gamuts
and hues. These ramps emphasize the far end of the compression curve.

At full Strength and Density 0, [the shoulder](../b22_capacity.py)
maps a color on the boundary to a fraction K + (1 − K)/4 of its M.
That gives 25% at Knee 0 and 73.75% at 0.65. Loss of colorfulness can
hide a rough gradient. Avoid choosing a default knee from this result.

### Reproduce the follow-up

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1.3
buck2 build --remote-only "$fit:pg013-hue-inputs" --out "$dest/hue-inputs-001"
buck2 build --remote-only "$fit:pg013-hue-aces-trace" --out "$dest/hue-aces-001"
buck2 test --remote-only "$fit:pg013-hue-diagnostic-tests"
```

[Coverage](coverage.py) reads five unmodified EXRs through
[pinned Buck downloads](../../pg013_hue.bzl). The output includes a
contact sheet, 20 full-size 16-bit sRGB PNGs, source metadata and
[third-party notices](NOTICES.txt). Each column uses the ACES 2.0
100-nit Rec.709 view. The four scene treatments are bypass, ACES 1.3
Reference Gamut Compression (RGC), and PG at Knee 0.65 and 0. The
measurements precede the view. Fractions omit black and use a relative
negative-channel tolerance of 0.0001. M measurements require positive J
up to the neutral equivalent of 10,000 nits.

| Public input | Outside AP1 | What to inspect |
|---|---:|---|
| [OpenEXR WideColorGamut](https://github.com/AcademySoftwareFoundation/openexr-images/tree/e38ffb0790f62f05a6f083a6fa4cac150b3b7452/TestImages) | 5.63% | Smooth gradients up to 1.24 times local AP1 capacity |
| [ACES sample 0070](https://github.com/ampas/ACES_ODT_SampleFrames/tree/816b6e4b93520a6cd5d0f6fe9d549440b4c0f0d3/ACES_OT_VWG_SampleFrames) | 4.74% | Spectral emitters, with 99% of measured pixels at or below 1.23 times capacity |
| ACES sample 0062 | 0% | Rec.2020 spheres already inside AP1 |
| ACES sample 0063 | 0.02% | Lights near the AP1 primaries |
| [ACES gamut working group xy wheel](https://github.com/ampas/aces-vwg-gamut-mapping-2020/tree/960b8d85d643e323c2ac83e354a41faba357324b/model/docs/images/cie_1931_xy_chromaticity_diagram_plots) | 86.43% | Stress testing only, with 69.88% negative XYZ |

On 0062 the median M′/M for already in-gamut chromatic samples is
91.5% under RGC, 75.9% at Knee 0.65 and 25.4% at Knee 0. On the
OpenEXR gradient all three methods brought all 36,019 outlying pixels
inside the stated tolerance. On 0070 the two PG settings brought all
53,073 measured outliers inside and RGC left 7,326 outside. RGC
intentionally allows residual negatives beyond its finite design range.

### Two different ACES operations

- [ACES 1.3 RGC](https://docs.acescentral.com/rgc/specification/) is the
  closer scene comparison. It measures per-channel distance from the
  maximum AP1 channel, relative to its magnitude. It protects an interior
  region calibrated from ColorChecker samples and compresses camera
  gamut limits toward the AP1 boundary. The diagnostic runs OCIO's AP1
  fixed function without clipping residual negatives.
- [ACES 2.0 display gamut compression](https://docs.acescentral.com/system-components/output-transforms/technical-details/gamut-compression/)
  accounts for the display peak and primaries. Its
  [pipeline](https://github.com/aces-aswf/aces-core/blob/069b0bc3e1f6c62820f19fdae2fecec3f4fc0f80/lib/Lib.Academy.OutputTransform.ctl#L1674-L1687)
  clamps to AP1 before JMh conversion and applies tone and chroma shaping.
  The [gamut step](https://github.com/aces-aswf/aces-core/blob/069b0bc3e1f6c62820f19fdae2fecec3f4fc0f80/lib/Lib.Academy.OutputTransform.ctl#L704-L774)
  holds hue fixed and moves both J and M along lines whose slope depends
  on a focus lightness and the gamut cusp. It smoothly joins upper and
  lower hull estimates and maps a finite AP1 reach R to the display
  boundary G. Its threshold is G × max(0.75, G/R).

[The replay](aces.py) separates the actual OCIO 2.5.0 HDR view into fixed
functions. At 270.458° on the full-strength lightness strip the measured
scene RGB relative step is 5.57 × 10⁻⁷. The two colors differ by 0.000061
in M after tone and chroma, then 5.39 after gamut compression. Both PQ
endpoints match the original view. The green channel falls from about
302 to zero on a 10-bit scale. The trace for the late-knee lightness pair
fails to reproduce one endpoint after splitting, so leave that case
unattributed.

The independent control extends the full-strength pair into a linear
1,024-sample AP1 ramp. Its RGB channels are positive throughout. Feeding
it directly to the 1,000-nit views gives peak adjacent steps of 13.84
ΔEITP for ACES and 0.0055 for OpenDRT. See `blue.png` for the traces and
`blue-hdr.png` for the PQ strips. This isolates one display operation.
It does not establish the origin of every rejected image.

[ACES issue 169](https://github.com/aces-aswf/aces-core/issues/169)
reports a possible mechanism also present in the
[OCIO source](https://github.com/AcademySoftwareFoundation/OpenColorIO/blob/v2.5.0/src/OpenColorIO/ops/fixedfunction/ACES2/Transform.cpp#L1012-L1057).
For M > G, as G/R approaches 1 from below the compressed M approaches
G. At G/R ≥ 1 the function returns M unchanged. The issue's example
uses 4,000 nits. The 1,000-nit replay cannot observe the internal ratio,
so the exact branch remains unconfirmed.

For a follow-up review, separate in-gamut preservation from gamut compression,
hold the display transform fixed within each pair, and record whether
each side is usable separately from the relative preference. Keep
extreme signed charts and the linear blue ramp as diagnostic controls.

## Adjustable scene gamut compression proposal

[The design study](repair.py) applies the protected region and finite
reach of ACES 1.3 RGC to one JMh radius. It leaves the PG model and
the blind packet unchanged. Start with **Protection 80%** and **Compression Reach Full** in the standalone explorer.

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1.3
buck2 build --remote-only "$fit:pg013-hue-repair-design" --out "$dest/repair-design"
buck2 build --remote-only "$fit:pg013-hue-repair-preview" --out "$dest/repair-preview"
buck2 test --remote-only "$fit:pg013-hue-diagnostic-tests"
```

Open `repair-design/index.html` locally. It includes capacity samples
from the shipping JMh tables at each selectable nits value and hue.
The same color is evaluated against Rec.709, Rec.2020 and AP1. The
curves and `repair.md` compare scene values before display rendering.

For positive J, B is the first RGB channel-zero crossing from neutral
at fixed J and h. The cone imposes no channel peak. The study measures
up to 10,000 neutral-equivalent nits, excludes black and fixes Density
at zero. Negative J needs separate treatment because reducing M alone
cannot bring it inside the positive RGB cone.

Write r = M/B. Protection k is the last unchanged fraction. Compression Reach L is the input fraction that lands on the edge. For r ≤ k,
f(r) = r. Above k, use

```
a = 1 − ((1 − k)/(L − k))²
x = (r − k)/(1 − k)
f(r) = k + (r − k)/sqrt(1 + a x²)
M′ = B f(r)
```

Here 0 ≤ k < 1 and L ≥ 1. Off gives L = 1 and a = 0. Full gives
L = ∞ and a = 1. The example slider maps travel s to L = 1 + 0.2 s/(1 − s),
so halfway means 120% even when Protection changes. Finite L allows
residual negative channels beyond L. Full approaches the boundary from
inside. The radial derivative (1 + a x²)^(−3/2) is positive and matches
the identity with zero curvature at the join. Cone corners can still
affect hue gradients.

On the four public EXRs, full compression had zero remaining or newly outside
samples using the report's RGB tolerance in each space. On 0062 in AP1,
median in-gamut chromatic M retention was 96.05% versus 75.90% at the
usual PG Knee and 96.94% with a matched PG Knee of 0.921895. The proposed
curve has more radial separation at 125% than matched PG and less far
out. The p = 1.2 comparison keeps more separation at 125% than either.
These measurements establish tradeoffs. A visual preference remains open.
