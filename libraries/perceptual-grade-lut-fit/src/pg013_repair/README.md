# PG-Repair-001 · Scene RGB compression

The three [LUT-fit evaluators](model.py) share the open PG 0.1.3 Grade,
landmarks, signed JMh conversion, Stack order and Density path. The
experiment varies only the forward Output after the last open Grade.
The study retains its original settings for replay. LUT-fit and the DCTL
subsequently adopted Compression 1.2 with 85% Protection as
[PG 0.1.4](../../README.md#pg-014-scene-gamut-compression).

## Blind review

Use a color-managed browser. For the PQ section, enable HDR on a display
and browser that can reproduce 1,000-nit Rec.2100-PQ PNGs. The viewer
warns when the browser reports no HDR support. The warning alone cannot
tell whether the display is rendering PQ correctly.

1. Switch between **A**, **B** and **Both** with **1**, **2**, **3**.
   Look at the whole image and inspect strong colors, edges and highlights.
   Press **Z** for native size, drag to pan both views, and **F** to fit.
2. Choose which images you could use. **A** or **B** means only that
   image, **Y** accepts both, **N** rejects both.
3. Choose the image you prefer, even if both are unusable. **A** or
   **B** picks a side. **S** means indistinguishable, **T** means they
   differ but you have no preference. Add notes before the second vote,
   which advances the review. Arrow keys navigate. Undo revisits a vote.
4. The browser autosaves locally. Export CSV to resume on another device.
   Export `PG-Repair-001-scores.json` when both votes are complete for
   every pair. Both file formats can be imported with the same study ID.

## Evaluator

| Codename | Output controls and defaults |
|---|---|
| PG 0.1.3 High Knee | PG Strength 1, Knee ≈ 0.921895, Density 0 |
| PG 0.1.3 Compression 1.2 | Protection 0.8, Compression Reach 1, Density 0, exponent 1.2 |
| PG 0.1.3 Compression 2 | Protection 0.8, Compression Reach 1, Density 0, exponent 2 |

Use `pg013_repair.model.evaluator(name)` with JAX float64. It exposes
the [reference evaluator](../jmh_reference.py) methods, including
`evaluate_stage`, `evaluate_ap1`, `evaluate_xyz`, `evaluate_rgb`,
`evaluate_stack` and `request`. Omit gamut for an open Grade. Stack
Output runs once, requires a selected gamut and has no inverse. The
`:pg013-repair-evaluate` executable accepts a single JSON request
including the model name. An example Output-only request follows.

```json
{
  "model": "PG 0.1.3 Compression 2",
  "space": "ACEScg",
  "values": [[1, -0.05, 0.1], [0.18, 0.18, 0.18]],
  "grades": [],
  "gamut": "rec709",
  "output": {"protection": 0.8, "compression_reach": 1, "compression_density": 0}
}
```

At fixed J and hue use PG’s own destination RGB cone capacity B(J,h)
with no channel peak. For r = M/B, Protection k in [0, 0.99] leaves
r ≤ k untouched. For r > k, apply the following radial extension of the
protected shoulder in [ACES RGC](https://docs.acescentral.com/rgc/).
ACES 1.3 itself applies channel-wise distances in AP1.

```
L = 1 + 0.2 s/(1 − s)
a = 1 − ((1 − k)/(L − k))^p
f(r) = k + (r − k) / (1 + a ((r − k)/(1 − k))^p)^(1/p)
```

Compression Reach s = 0 is exact bypass. Half travel targets 120% and
Full (s = 1) sets a = 1. Finite L sends r = L to the boundary and can
leave negative channels beyond that. At Full the asymptote is 1.
Set u = B f(r), then use the standard Relative Chroma motion

```
J′ = J × 2^(4 Density × (u − M) B / ((M + B) (u + B)))
M′ = f(r) B(J′,h)
```

The input hue is held fixed. Density retains PG’s [−0.6, 1] interval.
Capacity uses |J| for signed inputs and positive travel maps the
zero-capacity J = 0 ray to black. Negative J remains negative and stays
outside the positive RGB cone during radial compression. The
private reports separate negative J, zero J and inputs above the neutral
equivalent of 10,000 nits. The tables are approximations. Their practical
precision range applies only to positive J up to that limit.

## Selection and measurements

The [Buck pipeline](../../pg013_repair.bzl) uses the 100 pinned B22
photographs and four public EXRs from the [gradient study](../pg013_hue/README.md)
(0062, 0063, 0070 and WideColorGamut). Buck verifies the pinned downloads.
There are no original 26-image assets, synthetic stress ramps, crops,
exposure edits, extra saturation or pre-display RGB clipping. Each native
EXR data window is read in its specified linear space and converted to
ACEScg. Rec.709, Rec.2020 and AP1 select the cone used by PG. Both
display transforms receive signed AP1 on each side.

The [screen](frames.py) checks five distinct comparisons at equal
Density −0.4, 0 or +0.4. Both arms use Full. The preset arm compares
all three defaults. The second arm adjusts Protection for Compression 1.2
to match f(1) of the other two. At Full the loss at r = 1 is
(1 − k)(1 − 2^(−1/p)). High Knee uses PG’s p = 0.5 shoulder, retuned
to the loss of Compression 2. High Knee versus Compression 2 therefore appears
once in the shared group.

Each pair uses one display transform and range throughout. ACES 2.0 and
OpenDRT v1.1.0 each render SDR and 1,000-nit HDR. SDR uses RGB16 with an
sRGB ICC profile. HDR uses RGB16 Rec.2100-PQ with cICP (9, 16, 0, 1).
Only complete 4 × 4 sampling neighborhoods containing a potentially
changed pixel need evaluation. Truncated edge blocks count only valid
pixels. Unchanged blocks still count in the denominator. Average the
quantized SDR codes before Oklab conversion, or average decoded PQ nits
before ICtCp conversion. Count a changed block at distance ≥ 0.025 in
Oklab or ≥ 5 ΔEITP. Require ≥ 0.5% of the frame or ≥ 50% of a sliding
16 × 16 block window. [Replay](replay.py) renders all native pixels
and checks the measurements again after decoding the exact PNG bytes.

Per display range, [selection](select.py) allows up to 15 photographic
comparisons and five charts at Density 0. It first pairs the two arms on
identical scene, gamut, view and Density where both qualify. It then
balances scene use, gamut and view as availability permits. Missing slots
stay empty. The [packet](review.py) adds up to two reversed repeats and
two identical controls per range after their primary comparisons. It separates reused images and balances
presentation sides. Controls contribute only to reliability checks.

The private key includes a display sensitivity diagnostic. For the 64
most different blocks, interpolate between the two scene outputs in AP1
using 64 equal steps per pixel. Pass the exact same points through the
peer renderer in the same range. Flag a probe if a step clears the
visibility distance and exceeds both eight times the median step on that
ramp and eight times the peer step. This is evidence of local display
sensitivity. It does not identify an internal branch or prove a discontinuity.
The [analysis](votes.py) reports these flags separately. Preference and
usability are descriptive for one observer and a visibility-selected sample.

## Remote build and private deployment

Run from the repository root. Keep the key, coverage, previews, analysis
and source EXRs outside the mounted website. The Scene-Referred Image
Collection has no blanket redistribution license. Use a trusted network
and keep the rendered study private.

```sh
fit=//libraries/perceptual-grade-lut-fit
dest=buck-out/pg-0.1.3
buck2 test --remote-only "$fit:pg013-repair-model-tests" "$fit:pg013-repair-tests"
buck2 build --remote-only "$fit:pg013-repair-selection" --out "$dest/repair-selection"
buck2 build --remote-only "$fit:pg013-repair-packet[key]" --out "$dest/repair-key-001.json"
buck2 build --remote-only "$fit:pg013-repair-preview" --out "$dest/repair-review-preview"
buck2 build --remote-only "$fit:pg013-repair-site" --out "$dest/repair-review-001"
```

With a free host port 30080 and the existing workspace Docker image,
serve only the anonymous directory.

```sh
image=$(docker inspect --format '{{.Image}}' rei-workspace)
docker run --detach --name perceptual-grade-repair-review-001 --pull=never \
  --restart unless-stopped --read-only --cap-drop=ALL --security-opt=no-new-privileges \
  --user 65534:65534 --workdir /site --publish 0.0.0.0:30080:8080 \
  --mount "type=bind,src=$PWD/$dest/repair-review-001,dst=/site,readonly" \
  --health-cmd 'curl --fail --silent --show-error --head http://127.0.0.1:8080/index.html' \
  --health-interval 1m --health-start-period 12s --health-start-interval 3s --health-timeout 4s \
  --entrypoint /usr/bin/python3 "$image" -I -B -u -m http.server 8080 --bind 0.0.0.0 --directory /site
```

For analysis, keep one complete export under
`libraries/perceptual-grade-lut-fit/scores/` as `PG-Repair-001-scores.json`
or `PG-Repair-001-scores.csv`. The study ID covers the assignments,
codebook, atlas and exact scene and image hashes.

```sh
buck2 build --remote-only "$fit:pg013-repair-results" --out "$dest/repair-results-001"
```

## Review findings

The [completed export](../../scores/PG-Repair-001-scores.json) contains
16 primary judgments on six photographs and three charts, plus four
checks. All qualifying pairs were HDR. Both reversed repeats agreed on
both questions, and both identical checks drew Both and Same. The observer
accepted both images in 15 primary pairs and one image in the remaining
pair. Five pairs looked the same. Of 11 side choices, eight favored B
and eight favored the first image shown. The small sample leaves room for
order effects.

| Left setting | Right setting | Left preferred | Right preferred | Same |
|---|---|---:|---:|---:|
| Compression 1.2 at matched Protection | High Knee | 3 | 0 | 1 |
| Compression 1.2 at 80% | High Knee | 1 | 1 | 2 |
| Compression 1.2 at 80% | Compression 2 | 2 | 1 | 1 |
| High Knee | Compression 2 | 2 | 1 | 1 |

**Compression 1.2 with Protection ≈ 86.65%** is the leading candidate for
further comparison. It maps the boundary to 94.14% of capacity, matching
High Knee and Compression 2. In four comparisons with High Knee, increasing
Protection from 80% to this setting shifted two Same votes to Compression 1.2
and one High Knee vote to Same. The spectral chart remained a Compression 1.2
win. The observer described a smoother transition on both presentations
of that chart (005 and 015). Both settings faced High Knee separately.
The review did not directly compare the two Protection values.

All four matched comparisons used ACES HDR with Rec.709 or Rec.2020,
and two used the same neon street. No matched Compression 1.2 versus Compression 2
pair cleared the screen. Both Compression 2 wins came from the fireplace.
These results leave the ranking open for other scenes, AP1 and OpenDRT.
The display probes raised no flags in the selected comparisons.

The only rejected image was Compression 2 in the laser festival photograph
(008, repeated as 018), using Rec.709, ACES HDR and Density −0.4. The
observer described the saturated colors as too dim. In the 3,802 blocks
with ΔEITP ≥ 5, median decoded block luminance was 73.51 nits for Compression 2
and 77.50 nits for High Knee. On the shop photograph (007) the observer
preferred the softer red of Compression 1.2. Its median chroma in the changed
blocks was 154.11 versus 159.37 for Compression 2 in the chromatic plane of
ΔEITP. The results target measures these regions from the delivered PNGs.
These values describe the encoded display signal, independent of the
viewer's hardware.
