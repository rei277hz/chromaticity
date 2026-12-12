"""Write a hue-by-lightness saturation-change figure and study report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors


FIGURE_NAME = "saturation-by-hue-lightness.png"
CSV_NAME = "saturation-change-by-hue-lightness.csv"
SATURATION_FIGURE_NAME = "saturation-change-by-saturation-lightness.png"
SATURATION_CSV_NAME = "saturation-change-by-saturation-lightness.csv"
LIGHTNESS_TICKS = 8


def _number(value, digits=4):
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}g}"


def _signed(value, digits=4):
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:+.{digits}g}"


def _color_limit(rows):
    values = [
        abs(row["delta_saturation_median"])
        for row in rows
        if row["delta_saturation_median"] is not None
        and np.isfinite(row["delta_saturation_median"])
    ]
    if not values:
        return 1.0
    limit = float(np.quantile(values, 0.98))
    if limit == 0.0:
        limit = max(values)
    return limit or 1.0


def _lightness_edges(lightness_bins):
    first = lightness_bins[0]["minimum"]
    last = lightness_bins[-1]["maximum"]
    if first == last:
        padding = max(abs(first) * 0.01, 1e-6)
        return [first - padding, last + padding]
    interior = [
        left["maximum"] / 2.0 + right["minimum"] / 2.0
        for left, right in zip(lightness_bins[:-1], lightness_bins[1:])
    ]
    return [first, *interior, last]


def _plot_lightness_edges(lightness_bins):
    if len(lightness_bins) == 1:
        return [0.0, 200.0]
    interior = [
        left["maximum"] / 2.0 + right["minimum"] / 2.0
        for left, right in zip(lightness_bins[:-1], lightness_bins[1:])
    ]
    return [0.0, *interior, 200.0]


def _draw_saturation_figure(path, analysis, rows):
    axes = analysis["saturation_axes"]
    saturation_bins = axes["saturation"]["bins"]
    lightness_bins = axes["lightness"]["bins"]
    saturation_count = len(saturation_bins)
    lightness_count = len(lightness_bins)
    if not saturation_count or not lightness_count:
        raise ValueError("No baseline saturation/lightness bins to plot")
    saturation_edges = _lightness_edges(saturation_bins)
    lightness_edges = np.asarray(_plot_lightness_edges(lightness_bins)) / 100.0
    limit = _color_limit(rows)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#a6a6a6")
    mapping = colors.Normalize(vmin=-limit, vmax=limit)
    figure, panels = plt.subplots(
        3, 3, figsize=(15.5, 11.5), sharex=True, sharey=True,
        squeeze=False, constrained_layout=True,
    )
    by_control = {control: [] for control in analysis["control_values"]}
    for row in rows:
        by_control[row["control_value"]].append(row)
    for panel, control in zip(panels.flat, analysis["control_values"]):
        field = np.full((lightness_count, saturation_count), np.nan)
        for row in by_control[control]:
            value = row["delta_saturation_median"]
            if value is not None and np.isfinite(value):
                field[int(row["lightness_bin"]), int(row["saturation_bin"])] = value
        panel.set_facecolor("#d8d8d8")
        panel.pcolormesh(
            saturation_edges, lightness_edges, field,
            cmap=cmap, norm=mapping, shading="flat",
        )
        panel.set_title(f"{analysis['control_name']} {_signed(control, 3)}")
        panel.tick_params(labelsize=8)
    figure.supxlabel("Control=0 modCAM16 saturation C/|J_A|")
    figure.supylabel("Control=0 J_A / 100")
    figure.suptitle("Paired saturation change by baseline saturation and lightness", fontsize=15)
    colorbar = figure.colorbar(
        plt.cm.ScalarMappable(norm=mapping, cmap=cmap),
        ax=list(panels.flat), shrink=0.86,
    )
    colorbar.set_label("Median paired Δsaturation")
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)
    return limit


def _draw_figure(path, analysis, rows):
    controls = analysis["control_values"]
    lightness_bins = analysis["lightness_bins"]
    lightness_count = len(lightness_bins)
    hue_count = 24
    if lightness_count == 0:
        raise ValueError("No eligible baseline lightness values to plot")
    lightness_edges = np.asarray(_plot_lightness_edges(lightness_bins)) / 100.0
    limit = _color_limit(rows)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#a6a6a6")
    mapping = colors.Normalize(vmin=-limit, vmax=limit)

    figure, axes = plt.subplots(
        3,
        3,
        figsize=(15.5, 11.5),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    by_control = {control: [] for control in controls}
    for row in rows:
        by_control[row["control_value"]].append(row)

    y_ticks = np.linspace(0.0, 2.0, LIGHTNESS_TICKS)
    y_labels = [f"{value:g}" for value in y_ticks]
    for panel, control in zip(axes.flat, controls):
        field = np.full((lightness_count, hue_count), np.nan, dtype=np.float64)
        for row in by_control[control]:
            hue_bin = int(row["hue_bin"])
            lightness_bin = int(row["lightness_bin"])
            value = row["delta_saturation_median"]
            if value is not None and np.isfinite(value):
                field[lightness_bin, hue_bin] = value

        panel.set_facecolor("#d8d8d8")
        panel.pcolormesh(
            np.linspace(0.0, 360.0, hue_count + 1),
            lightness_edges,
            field,
            cmap=cmap,
            norm=mapping,
            shading="flat",
        )
        panel.set_title(f"{analysis['control_name']} {_signed(control, 3)}")
        panel.set_xticks([0, 90, 180, 270, 360])
        panel.set_yticks(y_ticks, y_labels)
        panel.grid(axis="x", color="white", linewidth=0.45, alpha=0.55)
        panel.tick_params(labelsize=8)

    figure.supxlabel("Control=0 modCAM16 hue (degrees)")
    figure.supylabel("Control=0 J_A / 100")
    figure.suptitle(
        "Paired saturation change by baseline hue and lightness",
        fontsize=15,
    )
    colorbar = figure.colorbar(
        plt.cm.ScalarMappable(norm=mapping, cmap=cmap),
        ax=list(axes.flat),
        shrink=0.86,
        extend="both" if any(
            abs(row["delta_saturation_median"]) > limit
            for row in rows
            if row["delta_saturation_median"] is not None
            and np.isfinite(row["delta_saturation_median"])
        ) else "neither",
    )
    colorbar.set_label("Median paired Δsaturation")
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)
    return limit


def _overall_rows(summary):
    lines = []
    for row in summary:
        lines.append(
            "| {control} | {median} | {low} to {high} | {count:,} |".format(
                control=_signed(row["control_value"], 3),
                median=_signed(row["delta_saturation_median"]),
                low=_signed(row["delta_saturation_p10"]),
                high=_signed(row["delta_saturation_p90"]),
                count=row["valid_pair_count"],
            )
        )
    return "\n".join(lines)


def _strongest_cell_rows(analysis, rows):
    by_control = {control: [] for control in analysis["control_values"]}
    for row in rows:
        value = row["delta_saturation_median"]
        if value is not None and np.isfinite(value):
            by_control[row["control_value"]].append(row)

    lines = []
    for control in analysis["control_values"]:
        populated = by_control[control]
        if not populated:
            continue
        row = max(
            populated,
            key=lambda item: abs(item["delta_saturation_median"]),
        )
        lines.append(
            "| {control} | {hue_low:g}–{hue_high:g}° | {ja_low} to {ja_high} | "
            "{delta} | {count:,} |".format(
                control=_signed(control, 3),
                hue_low=row["hue_lower_degrees"],
                hue_high=row["hue_upper_degrees"],
                ja_low=_signed(row["lightness_min"] / 100.0),
                ja_high=_signed(row["lightness_max"] / 100.0),
                delta=_signed(row["delta_saturation_median"]),
                count=row["valid_pair_count"],
            )
        )
    return "\n".join(lines)


def _bin_rows(lightness_bins):
    return "\n".join(
        "| {index} | {low} to {high} | {median} | {count:,} |".format(
            index=entry["bin"] + 1,
            low=_signed(entry["minimum"] / 100.0),
            high=_signed(entry["maximum"] / 100.0),
            median=_signed(entry["median"] / 100.0),
            count=entry["count"],
        )
        for entry in lightness_bins
    )


def write_report(output_dir, analysis, rows, saturation_rows):
    """Create the hue/lightness heatmap and a report from paired results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    limit = _draw_figure(output_dir / FIGURE_NAME, analysis, rows)
    saturation_limit = _draw_saturation_figure(
        output_dir / SATURATION_FIGURE_NAME, analysis, saturation_rows
    )
    values = [
        abs(row["delta_saturation_median"])
        for row in rows
        if row["delta_saturation_median"] is not None
        and np.isfinite(row["delta_saturation_median"])
    ]
    clipped_cells = sum(value > limit for value in values)
    scale_note = (
        f"The shared color scale uses ±{limit:.5g}; {clipped_cells:,} cell medians "
        "outside this range are clipped at the colorbar endpoints."
        if clipped_cells
        else f"The shared color scale uses ±{limit:.5g}; no cell medians are clipped."
    )
    lightness_bins = analysis["lightness_bins"]
    body = f"""# {analysis['dataset_name']}

Each image is compared pixel by pixel with the control=0 image at the same position. modCAM16 coordinates use a {analysis['viewing_reference_nits']:g}-nit reference. Saturation is raw chroma divided by absolute J_A. Both plots include only baseline samples with `0 ≤ J_A ≤ 200`, displayed as `0 ≤ J_A / 100 ≤ 2`. Color shows the median signed saturation change within each cell.

The hue/lightness plot includes {analysis['eligible_count']:,} control=0 pixels with defined hue and saturation in the selected lightness range. The saturation/lightness plot includes {analysis['saturation_eligible_count']:,} pixels with defined baseline saturation in that range. Baseline neutrals are excluded from hue bins and included in saturation bins with saturation zero. Each eligible pixel retains its baseline bins for every control. A sample that becomes neutral at another control contributes zero saturation.

## Paired change

Values below summarize every valid paired pixel, including samples outside the plotted J_A range. The zero control provides the zero-change check.

| Control | Median Δsaturation | 10th to 90th percentile | Valid pairs |
| ---: | ---: | ---: | ---: |
{_overall_rows(analysis['summary'])}

## Largest-magnitude hue/lightness cells

For each control, this lists the populated cell with the largest absolute median change. These cells can have different support sizes.

| Control | Baseline hue sector | Baseline J_A / 100 range | Median Δsaturation | Valid pairs |
| ---: | ---: | ---: | ---: | ---: |
{_strongest_cell_rows(analysis, rows)}

## Baseline lightness bins

Signed J_A / 100 bins target equal populations within the selected 0 to 2 range and keep identical values together, so ties can reduce the actual bin count. The plots use J_A / 100 for vertical spacing and span 0 to 2. Interior cell edges fall halfway between adjacent bins' observed bounds. The table gives observed bounds and pixel count.

| Bin | J_A / 100 bounds | Median J_A / 100 | Baseline pixels |
| ---: | ---: | ---: | ---: |
{_bin_rows(lightness_bins)}

## Hue/lightness response

![Saturation change by baseline hue and lightness]({FIGURE_NAME})

The horizontal axis uses 24 fixed 15° hue sectors over [0°, 360°). Gray cells have no valid paired samples. {scale_note} Per-cell counts and the 10th, 50th and 90th percentile changes are in [saturation-change-by-hue-lightness.csv]({CSV_NAME}).

## Saturation/lightness response

![Saturation change by baseline saturation and lightness]({SATURATION_FIGURE_NAME})

This second figure uses up to 16 equal-population bins on control=0 saturation and `J_A / 100` over 0 to 2. The color shows median paired Δsaturation. Its shared color scale uses ±{saturation_limit:.5g}. Per-cell counts and percentile changes are in [saturation-change-by-saturation-lightness.csv]({SATURATION_CSV_NAME}). The overall control summaries above still cover every valid paired pixel, irrespective of this plot range.
"""
    (output_dir / "study.md").write_text(body, encoding="utf-8")
