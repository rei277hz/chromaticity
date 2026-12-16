"""Plot per-control saturation and lightness curves for baseline hue sectors."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize


SATURATION_FIGURE = "saturation-response-curves.png"
LIGHTNESS_FIGURE = "lightness-response-curves.png"
HUE_SHIFT_FIGURE = "hue-shift-response-curves.png"
SATURATION_CSV = "saturation-response-curves.csv"
LIGHTNESS_CSV = "lightness-response-curves.csv"
HUE_SHIFT_CSV = "hue-shift-by-lightness.csv"
PLOT_QUANTILE = 0.995


def _axis_limit(values, quantile=PLOT_QUANTILE):
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 1.0
    return max(float(np.quantile(finite, quantile)), np.finfo(np.float64).eps)


def _rows_by_key(rows, key):
    grouped = {}
    for row in rows:
        value = row[key]
        grouped.setdefault(value, []).append(row)
    return grouped


def _draw_curves(path, analysis, rows, *, response, ylabel, title,
                 symmetric=False, identity=False):
    controls = analysis["control_values"]
    grouped = _rows_by_key(rows, "control_value")
    hue_norm = Normalize(0.0, 360.0)
    hue_cmap = plt.get_cmap("hsv")
    source_limit = _axis_limit([row["source_saturation_median"] for row in rows])
    values = [row[response] for row in rows if row[response] is not None]
    response_limit = _axis_limit(
        [abs(value) for value in values] if symmetric else values
    )
    if identity:
        source_limit = response_limit = max(source_limit, response_limit)
    figure, panels = plt.subplots(
        3, 3, figsize=(16, 12), sharex=True, sharey=True, squeeze=False,
        constrained_layout=True,
    )
    for panel, control in zip(panels.flat, controls):
        control_rows = grouped.get(control, ())
        for hue_rows in _rows_by_key(control_rows, "hue_bin").values():
            hue_rows.sort(key=lambda row: row["saturation_bin"])
            first_row = hue_rows[0]
            panel.plot(
                [row["source_saturation_median"] for row in hue_rows],
                [np.nan if row[response] is None else row[response]
                 for row in hue_rows],
                marker=".", markersize=2.5, linewidth=0.9,
                color=hue_cmap(hue_norm(first_row["hue_center_degrees"])),
            )
        panel.set_title(f"{analysis['control_name']} {control:+g}")
        panel.grid(color="#d9d9d9", linewidth=0.45)
        panel.tick_params(labelsize=8)
        if identity:
            panel.plot([0.0, source_limit], [0.0, source_limit], color="#333333",
                       linestyle="--", linewidth=0.8, zorder=0)
            panel.set_aspect("equal", adjustable="box")
        if symmetric:
            panel.set_ylim(-response_limit, response_limit)
        else:
            panel.set_ylim(0.0, response_limit)
    for panel in panels[-1, :]:
        panel.set_xlim(0.0, source_limit)
    figure.supxlabel("Baseline modCAM16 saturation C/|J_A|")
    figure.supylabel(ylabel)
    figure.suptitle(title, fontsize=15)
    colorbar = figure.colorbar(
        plt.cm.ScalarMappable(norm=hue_norm, cmap=hue_cmap),
        ax=list(panels.flat), shrink=0.85, ticks=np.arange(0, 361, 60),
    )
    colorbar.set_label("Baseline hue direction (degrees)")
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)
    return source_limit, response_limit


def _draw_hue_shift(path, analysis, rows):
    controls = analysis["control_values"]
    slices = analysis["hue_shift"]["ja_bins"]
    shift_limits = [
        abs(row[field])
        for row in rows
        for field in ("delta_hue_p10", "delta_hue_p90")
        if row[field] is not None
    ]
    shift_limit = min(
        180.0,
        max(1.0, float(np.quantile(shift_limits, PLOT_QUANTILE)))
        if shift_limits else 1.0,
    )
    control_minimum = min(controls)
    control_maximum = max(controls)
    control_norm = Normalize(control_minimum, control_maximum)
    control_cmap = plt.get_cmap("viridis")
    by_slice = _rows_by_key(rows, "ja_bin")
    figure, panels = plt.subplots(
        3, 3, figsize=(16, 12), sharex=True, sharey=True, squeeze=False,
        constrained_layout=True,
    )
    for panel, ja_slice in zip(panels.flat, slices):
        slice_rows = by_slice.get(ja_slice["bin"], ())
        by_control = _rows_by_key(slice_rows, "control_value")
        for control in controls:
            curve_rows = sorted(by_control.get(control, ()), key=lambda row: row["hue_bin"])
            if not curve_rows:
                continue
            shifts = [row["delta_hue_median"] for row in curve_rows]
            circular_rows = [
                (0.0, shifts[-1]),
                *[(row["hue_center_degrees"], shift)
                  for row, shift in zip(curve_rows, shifts)],
                (360.0, shifts[0]),
            ]
            plot_hue = []
            plot_shift = []
            previous_shift = None
            for hue, shift in circular_rows:
                if shift is None:
                    plot_hue.append(hue)
                    plot_shift.append(np.nan)
                    previous_shift = None
                    continue
                if previous_shift is not None and abs(shift - previous_shift) > 180.0:
                    plot_hue.append(np.nan)
                    plot_shift.append(np.nan)
                plot_hue.append(hue)
                plot_shift.append(shift)
                previous_shift = shift
            panel.plot(
                plot_hue,
                plot_shift,
                color=control_cmap(control_norm(control)),
                linewidth=1.1,
            )
        if ja_slice["count"]:
            panel.set_title(
                f"Baseline J_A {ja_slice['minimum']:.4g}–{ja_slice['maximum']:.4g}"
                f" (median {ja_slice['median']:.4g})"
            )
        else:
            panel.set_title(f"Baseline J_A band {ja_slice['bin'] + 1}: no samples")
        panel.set_xlim(0.0, 360.0)
        panel.set_ylim(-shift_limit, shift_limit)
        panel.set_xticks(np.arange(0.0, 361.0, 60.0))
        panel.set_yticks(np.linspace(-shift_limit, shift_limit, 5))
        panel.axhline(0.0, color="#555555", linewidth=0.7, linestyle="--")
        panel.grid(color="#d9d9d9", linewidth=0.45)
        panel.tick_params(labelsize=8)
    figure.supxlabel("Baseline modCAM16 hue direction (degrees)")
    figure.supylabel("Shortest signed hue shift (degrees)")
    figure.suptitle("Hue shift by baseline lightness", fontsize=15)
    colorbar = figure.colorbar(
        plt.cm.ScalarMappable(norm=control_norm, cmap=control_cmap),
        ax=list(panels.flat), shrink=0.85,
        ticks=controls,
    )
    colorbar.set_label(analysis["control_name"])
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)
    return shift_limit


def write_report(output_dir, analysis, saturation_rows, lightness_rows, hue_shift_rows):
    """Write the nine-panel curve plots and their interpretation notes."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _saturation_source_limit, saturation_limit = _draw_curves(
        output_dir / SATURATION_FIGURE, analysis, saturation_rows,
        response="destination_saturation_median",
        ylabel="Destination modCAM16 saturation C/|J_A|",
        title="Saturation response by baseline hue direction",
        identity=True,
    )
    _lightness_source_limit, lightness_limit = _draw_curves(
        output_dir / LIGHTNESS_FIGURE, analysis, lightness_rows,
        response="delta_ja_median",
        ylabel="Destination − baseline modCAM16 J_A",
        title="Lightness change by baseline hue direction",
        symmetric=True,
    )
    hue_shift_limit = _draw_hue_shift(
        output_dir / HUE_SHIFT_FIGURE, analysis, hue_shift_rows
    )
    body = f"""# {analysis['dataset_name']} saturation response

The nine images are paired by pixel position. The control-0 image defines each source pixel's modCAM16 hue direction and saturation. modCAM16 coordinates use a {analysis['viewing_reference_nits']:g}-nit reference. Each hue curve pools all valid baseline lightnesses in its 15° hue sector. Within each sector, baseline saturation is divided into up to {analysis['curve_bin_count_requested']} equal-population bins, keeping identical values together. Plotted points show the bin median. CSV files retain p10–p90 ranges and support counts.

## Destination saturation

![Destination saturation by source saturation]({SATURATION_FIGURE})

The horizontal axis is baseline modCAM16 saturation and the vertical axis is the destination saturation. The dashed diagonal marks an unchanged saturation response. Both axes share the larger of the source and destination median 99.5th-percentile limits ({saturation_limit:.5g}); full statistics remain in [{SATURATION_CSV}]({SATURATION_CSV}).

## Lightness change

![Change in J_A by source saturation]({LIGHTNESS_FIGURE})

The horizontal axis is baseline modCAM16 saturation and the vertical axis is destination minus baseline J_A. Curves pool source lightness, so the spread within each bin is reported in [{LIGHTNESS_CSV}]({LIGHTNESS_CSV}). The symmetric vertical display limit is the 99.5th percentile of the absolute finite median changes ({lightness_limit:.5g}).

Hue colors encode baseline hue direction on a cyclic 0°–360° scale. The control-0 panel is the identity/zero-change check. Neutrals have undefined hue and do not enter hue-direction curves. Chromatic pixels with near-zero baseline J_A have undefined saturation and are excluded from the source-saturation bins.

## Hue shift by baseline lightness

![Hue shift by baseline lightness]({HUE_SHIFT_FIGURE})

Each panel shows one tie-preserving equal-population baseline J_A band within 0–200. The x-axis uses 24 fixed 15° baseline hue sectors, and each curve represents one slider setting. Samples must have baseline chroma C ≥ {analysis['hue_shift']['baseline_minimum_chroma']:g} and defined hue in both images. Curves show the wrap-aware median of the shortest signed hue shift in [−180°, 180°). The vertical plot range is ±{hue_shift_limit:.5g} degrees, set from the 99.5th percentile of the absolute p10 and p90 values and capped at 180°. The CSV records p10–p90 intervals and valid-pair counts for each setting, J_A band, and hue sector. Hue shifts for control 0 provide the zero-change check.
"""
    (output_dir / "study.md").write_text(body, encoding="utf-8")
    return hue_shift_limit
