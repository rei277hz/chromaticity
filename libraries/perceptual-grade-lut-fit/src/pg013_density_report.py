"""Report Warp coefficient sensitivity without choosing a model on the evaluation samples."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from . import b22_weights


CHARTS = ("256-0", "256-1", "512-0", "512-1")
STRATA = ("nonnegative_ap1", "signed_ap1", "below_2_percent", "2_to_100_percent", "above_white")
FIELDS = ("edits", "distance", "strata", "coverage", "energy", "hk", "hk_strata")


def average(entries, weights=None):
    return {key: np.average([entry[key] for entry in entries], axis=0, weights=weights) for key in FIELDS}


def combine(paths, reserve):
    grouped = defaultdict(list)
    grid = None
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if grid is None:
                grid = data["values"]
            if not np.array_equal(grid, data["values"]):
                raise ValueError("Different coefficient grids")
            grouped[str(data["source"])].append(dict(data))
    if grouped.keys() != set(CHARTS) | reserve or len(reserve) != 18:
        raise ValueError("Expected both halves of both charts and the full 18-frame reserve")
    rows, counts = {}, {}
    for name, parts in sorted(grouped.items()):
        if (sorted(int(p["part"]) for p in parts) != list(range(len(parts)))
                or any(p["parts"] != len(parts) for p in parts)):
            raise ValueError("Incomplete or repeated shard")
        masses = np.asarray([p["mass"] for p in parts])
        if not np.isclose(masses.sum(), 1., rtol=1.e-7) or not (masses > 0).all():
            raise ValueError("Expected unit mass per chart half or photograph")
        row = average(parts, masses)
        if name in reserve:
            if len(parts) != 1:
                raise ValueError("Expected one native sample per reserve photograph")
            for field in ("display_grid", "views", "display_errors", "changes",
                          "extra_edits", "extra_hk", "extra_display_errors", "extra_changes", "extra_probes"):
                row[field] = parts[0][field]
        for split in (slice(2), slice(2, 5)):
            np.testing.assert_allclose(row["coverage"][split].sum(), 1., atol=1.e-8)
            np.testing.assert_allclose(row["strata"][:, split].sum(1), row["edits"].mean((1, 2)), rtol=1.e-9)
            np.testing.assert_allclose(row["hk_strata"][:, split].sum(1), row["hk"].mean(1), rtol=1.e-9)
        rows[name] = row
        counts[name] = sum(int(p["count"]) for p in parts)
    return grid, rows, counts


def edit_masks(probes):
    keys, amounts = zip(*probes, strict=True)
    radial = np.array(["_radial_" in key for key in keys])
    increase = np.array(amounts) > 0.
    small = np.abs(amounts) <= np.where(radial, 25., .25)
    masks = dict(radial=radial, midpoint=~radial, increase=increase, decrease=~increase,
                 small=small, large=~small, red_increase=(np.array(keys) == "warp_radial_density_red") & increase)
    masks.update({key: np.array(keys) == key for key in sorted(set(keys))})
    return masks


def curves(row, probes):
    edits = row["edits"]
    results = dict(mix=edits.mean((1, 2)), mean_distance=row["distance"])
    results.update({key: edits[:, mask].mean((1, 2)) for key, mask in edit_masks(probes).items()})
    for i, metric in enumerate(("cam", "oklch", "oklch-plus")):
        results[metric] = edits[:, :, i].mean(1)
    for i, name in enumerate(STRATA):
        if row["coverage"][i] > 0.:
            results[name] = row["strata"][:, i] / row["coverage"][i]
    return results


def drift(grid, row, probes, a):
    """Mean squared change in the original PG 0.1 H–K magnitude for Density edits alone."""
    hk = row["hk"]
    values = dict(mix=hk.mean(1))
    values.update({key: hk[:, mask].mean(1) for key, mask in edit_masks(probes).items()})
    for i, name in enumerate(STRATA):
        if "hk_strata" in row and row["coverage"][i] > 0.:
            values[name] = row["hk_strata"][:, i] / row["coverage"][i]
    return {name: describe(grid, v, a) for name, v in values.items()}


def describe(grid, values, fitted):
    def at(coefficient):
        index, = np.flatnonzero(grid == coefficient)
        return float(values[index])

    def change(reference):
        return 100. * (at(55.) / reference - 1.) if reference > 0. else None

    score = float(values.min())
    vs55 = {str(a): 100. * (at(a) / at(55.) - 1.) for a in (45, 50)} if at(55.) else {}
    return dict(best=float(grid[values.argmin()]), minimum=score,
                near=grid[values <= 1.01 * score].tolist(), at55=at(55.), at_fit=at(fitted),
                rounding_percent=change(at(fitted)), over_best_percent=change(score),
                vs_zero_percent=change(at(0.)), alternatives_vs55_percent=vs55, curve=values.tolist())


def paired(grid, table):
    """Resample complete photographs with all edits and methods kept together."""
    at = int(np.flatnonzero(grid == 55.)[0])
    rng = np.random.default_rng(55013)
    weights = rng.multinomial(len(table), np.full(len(table), 1. / len(table)), size=10000)
    samples = weights @ table
    comparisons = {}
    for a in (0, 42, 45, 50, 54, 56, 60, 66, 105):
        other = int(np.flatnonzero(grid == a)[0])
        changes = 100. * (samples[:, at] / samples[:, other] - 1.)
        comparisons[str(a)] = dict(
            win55=int(np.sum(table[:, at] < table[:, other])),
            percent=100. * float(table[:, at].sum() / table[:, other].sum() - 1.),
            ci95=np.percentile(changes, [2.5, 97.5]).tolist())
    loo = grid[(table.sum(0) - table).argmin(1)]
    return dict(comparisons=comparisons, leave_one_out=loo.tolist(),
                bootstrap_best_ci95=np.percentile(grid[samples.argmin(1)], [2.5, 97.5]).tolist(),
                per_scene_best=grid[table.argmin(1)].tolist())


def display(frames, probes, a, prefix=""):
    grid, views = (frames[0][k] for k in ("display_grid", "views"))
    if any(not np.array_equal(grid, r["display_grid"]) or not np.array_equal(views, r["views"]) for r in frames):
        raise ValueError("Mismatched display measurements")
    errors = np.stack([f[prefix + "display_errors"] for f in frames])
    changes = np.stack([f[prefix + "changes"] for f in frames])
    result = dict(grid=grid.tolist())
    for i, view in enumerate(views):
        table = errors[:, :, i].mean(-1)
        delta = changes[:, :, i]
        metrics = {name: describe(grid, errors[:, :, i, :][:, :, mask].mean((0, 2)), a)
                   for name, mask in edit_masks(probes).items()}
        result[str(view)] = dict(mix=describe(grid, table.mean(0), a), paired=paired(grid, table),
                                 rms_vs55=np.sqrt(delta[:, :, 0].mean(0)).tolist(),
                                 maximum_vs55=delta[:, :, 1].max(0).tolist(),
                                 fraction_above_025=delta[:, :, 2].mean(0).tolist(), **metrics)
    return result


def additional_edits(grid, frames, probes, a):
    extra = json.loads(str(frames[0]["extra_probes"]))
    if (any(f["extra_probes"] != frames[0]["extra_probes"] for f in frames)
            or len(extra) != len(probes) or len(set(map(tuple, probes + extra))) != 2 * len(probes)
            or sorted(k for k, _ in probes) != sorted(k for k, _ in extra)):
        raise ValueError("Expected independent slider amounts on the same controls in all frames")
    edits = np.stack([f["extra_edits"] for f in frames])
    masks = edit_masks(extra)
    scores = {k: describe(grid, edits[:, :, mask].mean((0, 2, 3)), a) for k, mask in masks.items()}
    table = edits.mean((2, 3))
    hk = np.stack([f["extra_hk"] for f in frames])
    return dict(probes=extra, display=display(frames, extra, a, "extra_"), paired=paired(grid, table),
                reserve=dict(mix=describe(grid, table.mean(0), a), **scores),
                hk=drift(grid, {"hk": hk.mean(0)}, extra, a), hk_paired=paired(grid, hk.mean(2)))


def analyze(grid, rows, counts, calibration):
    a = calibration["coefficients"]["linear"][0]
    probes = calibration["probes"]
    if len(set(map(tuple, probes))) != 48 or round(a) != 55:
        raise ValueError("Unexpected Warp calibration")
    for name, split in zip(CHARTS[:2], ("train", "holdout"), strict=True):
        for coefficient, variant in ((a, "linear"), (0., "current")):
            i, = np.flatnonzero(grid == coefficient)
            np.testing.assert_allclose(rows[name]["edits"][i].mean(1), calibration[split][variant]["edits"],
                                       rtol=1.e-8, atol=1.e-11)
    photos = sorted(rows.keys() - set(CHARTS))
    frames = [rows[p] for p in photos]
    groups = dict(train=rows["256-0"], holdout=rows["256-1"],
                  validation=average([rows["512-0"], rows["512-1"]]), reserve=average(frames))
    results = {}
    for name, group in groups.items():
        results[name] = {k: describe(grid, v, a) for k, v in curves(group, probes).items()}
    table = np.stack([frame["edits"].mean((1, 2)) for frame in frames])
    # Give each metric its own reference response energy per photograph.
    # The primary audit retains the original calibration units.
    relative = np.stack([(row["edits"] / row["energy"]).mean((1, 2)) for row in frames])
    i, = np.flatnonzero(grid == 55.)
    influence = {}
    for name, f, scores in zip(photos, frames, table, strict=True):
        mask = f["coverage"]
        influence[name] = dict(
            mass=dict(zip(STRATA, mask.tolist(), strict=True)),
            error_share=dict(zip(STRATA, (f["strata"][i] / scores[i]).tolist(), strict=True)),
            share_of_total=float(scores[i] / table[:, i].sum()))
    return dict(grid=grid.tolist(), fitted=a, profile=calibration["profile"], probes=probes,
                counts=counts, datasets=results, photos=photos, photo_scores=table.tolist(),
                hk={k: drift(grid, group, probes, a) for k, group in groups.items()},
                hk_paired=paired(grid, np.stack([r["hk"].mean(1) for r in frames])),
                paired=paired(grid, table), relative=describe(grid, relative.mean(0), a),
                relative_paired=paired(grid, relative), influence=influence, display=display(frames, probes, a),
                extra=additional_edits(grid, frames, probes, a))


def markdown(data):
    lines = ["# PG 0.1.3 Warp Density coefficient audit", "",
             f"The PG 0.1 response fit gave {data['fitted']:.9f}. The original rounded comparison uses 55.",
             "PG 0.1.3 adopts 50 after the brightness and SDR comparisons.",
             "The first table replays the original 48 edits in open AP1. Lower error means closer to PG 0.1.",
             "The secondary photo score normalizes by each frame's response energy in each metric.",
             "Grid minima describe sensitivity. Only the 256 training half calibrated the coefficient.",
             "", "| Sample | Best tested | 55 vs best | 55 vs fitted | 55 vs zero |",
             "|---|---:|---:|---:|---:|"]
    groups = {name: group["mix"] for name, group in data["datasets"].items()}
    groups["relative per photo"] = data["relative"]
    for name, row in groups.items():
        lines.append(f"| {name} | {row['best']:.5g} | {row['over_best_percent']:+.4f}% | "
                     f"{row['rounding_percent']:+.4f}% | {row['vs_zero_percent']:+.2f}% |")
    lines += ["", "## Original H–K brightness", "",
              "Re-encode the edited and reset AP1 values in PG 0.1. Measure the RMS change in",
              "√(J_A² + 66 C), irrespective of how closely the edit matches the PG 0.1 colors.",
              "A smaller change means better preservation. White has a magnitude of 100.",
              "", "| Sample | Best tested | Minimum RMS | RMS at 0 | RMS at 45 | RMS at 50 | RMS at 55 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for label, rows in (data["hk"] | {"reserve extra": data["extra"]["hk"]}).items():
        for key in ("mix", "nonnegative_ap1", "red_increase"):
            if key in rows:
                row = rows[key]
                cells = " | ".join(f"{np.sqrt(row['curve'][data['grid'].index(a)]):.5f}" for a in (0, 45, 50, 55))
                lines.append(f"| {label} {key} | {row['best']:.5g} | {np.sqrt(row['minimum']):.5f} | {cells} |")
    lines += ["", "## Alternative coefficients", "",
              "Percent changes in squared error relative to 55. Negative changes favor the alternative.",
              "Open AP1 uses the original three metrics. The SDR rows use Oklab after ACES 2.0 or OpenDRT",
              "v1.1.0 at 100 nits, before file quantization. PG Output is off throughout.",
              "The 18 reserve frames use 128 × 128 samples each. Each set of edits covers all 12 controls.",
              "The extra set uses radial ±10%, −90%, +125% and midpoint ±0.1, ±1 stops.",
              "", "| Sample | Edits | Best tested | 45 vs 55 | 50 vs 55 | 55 vs zero |",
              "|---|---|---:|---:|---:|---:|"]
    for name, row in groups.items():
        alt = row["alternatives_vs55_percent"]
        lines.append(f"| {name} | Original | {row['best']:.5g} | {alt['45']:+.3f}% | "
                     f"{alt['50']:+.3f}% | {row['vs_zero_percent']:+.2f}% |")
    pairs, fidelity = [], []
    for label, replay, reserve in (("Original", data, data["datasets"]["reserve"]),
                                   ("Extra", data["extra"], data["extra"]["reserve"])):
        views = replay["display"]
        for name, rows in (("Reserve", reserve), ("ACES", views["ACES"]), ("OpenDRT", views["OpenDRT"])):
            for field in ("mix", "small", "large", "red_increase"):
                if name == "Reserve" and label == "Original" and field == "mix":
                    continue
                row = rows[field]
                alt = row["alternatives_vs55_percent"]
                lines.append(f"| {name} | {label} {field} | {row['best']:.5g} | {alt['45']:+.3f}% | "
                             f"{alt['50']:+.3f}% | {row['vs_zero_percent']:+.2f}% |")
            if name == "Reserve":
                continue
            ci = rows["paired"]["bootstrap_best_ci95"]
            rms = [np.sqrt(rows["mix"]["curve"][views["grid"].index(c)]) for c in (45., 50., 55.)]
            wins = rows["paired"]["comparisons"]["45"]["win55"]
            fidelity.append(f"| {name} | {label} | {rms[0]:.6f} | {rms[1]:.6f} | {rms[2]:.6f} | "
                            f"{wins}/18 | {ci[0]:.5g}–{ci[1]:.5g} |")
            for coeff in (45., 50., data["fitted"]):
                i = views["grid"].index(coeff)
                pairs.append(f"| {name} | {label} | {coeff:.6g} | {rows['rms_vs55'][i]:.6f} | "
                             f"{rows['maximum_vs55'][i]:.6f} | {rows['fraction_above_025'][i]:.6%} |")
    lines += ["", "## SDR response error relative to PG 0.1", "",
              "RMS Oklab error of the change. Each of 10,000 bootstrap draws resamples 18 whole photos.",
              "The last column gives the central 95% of the best tested coefficients in these draws.",
              "", "| Display | Edits | RMS at 45 | RMS at 50 | RMS at 55 | Photos closer at 55 than 45 | Best range |",
              "|---|---|---:|---:|---:|---:|---:|", *fidelity, "", "## Direct SDR differences from 55", "",
              "Oklab distances between edited pixels, independent of the PG 0.1 reference.",
              "The fraction above 0.025 counts individual samples and does not measure observer preference.",
              "", "| Display | Edits | Coefficient | RMS | Maximum | Fraction ≥ 0.025 |",
              "|---|---|---:|---:|---:|---:|", *pairs, "", "## Open AP1 response errors", ""]
    lines += ["", "| Coefficient | 256 train | 256 holdout | 512 validation | Reserve | Relative per photo |",
              "|---:|---:|---:|---:|---:|---:|"]
    for i, a in enumerate(data["grid"]):
        cells = " | ".join(f"{row['curve'][i]:.6f}" for row in groups.values())
        lines.append(f"| {a:.7g} | {cells} |")
    lines += ["", "## Paired open AP1 reserve comparisons with the original edits", "",
              "Each bootstrap draw resamples 18 whole photographs. Negative changes favor 55.",
              "", "| Alternative | Frames favoring 55 | Change | 95% interval |", "|---:|---:|---:|---:|"]
    for a, row in data["paired"]["comparisons"].items():
        lo, hi = row["ci95"]
        lines.append(f"| {a} | {row['win55']}/18 | {row['percent']:+.3f}% | [{lo:+.3f}%, {hi:+.3f}%] |")
    lines += ["", "| Photograph | Share of squared error at 55 | Best tested | Best without this photo |",
              "|---|---:|---:|---:|"]
    for name, best, loo in zip(data["photos"], data["paired"]["per_scene_best"],
                               data["paired"]["leave_one_out"], strict=True):
        share = data["influence"][name]["share_of_total"]
        lines.append(f"| {name} | {share:.2%} | {best:.6g} | {loo:.6g} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--shard", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reserve = {k for k, reason in b22_weights.corpus()["excluded"].items() if reason == "B21 confirmation reserve"}
    data = analyze(*combine(args.shard, reserve), json.loads(args.calibration.read_text()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    (args.output_dir / "summary.md").write_text(markdown(data))
