"""Plot paired changes in a graded chart series."""

from collections import defaultdict

import numpy as np
from matplotlib import cm, colors
from matplotlib.path import Path as MarkerPath

from study import (APPEARANCE_PEAK_NITS, _appearance_lightness_position,
                   _appearance_peak_j, _appearance_saturation_position, plt)


# Output, title, baseline coordinate, measured change, appearance-coordinate layout.
FIGURES = (
    ("lightness-change-heatmaps.png", "Lightness change by baseline saturation", "saturation", "lightness", False),
    ("saturation-change-heatmaps.png", "Saturation change by baseline saturation", "saturation", "saturation", False),
    ("saturation-lightness-binned.png", "Lightness change by compressed saturation", "saturation", "lightness", True),
    ("chroma-lightness-binned.png", "Lightness change by raw chroma", "chroma", "lightness", True),
    ("hue-lightness-change.png", "Lightness change by baseline hue", "hue", "lightness", False),
    ("hue-rotation.png", "Signed hue rotation by baseline hue", "hue", "hue", False),
)
COLOR_LABELS = {"lightness": "Median ΔJ_A", "saturation": "Median Δsaturation", "hue": "Median hue shift (°)"}


def _color_mapping(trends, metric, coordinates):
    # A bin counts once even when two plots use the same trend rows.
    field = f"delta_{metric}_median"
    values = [
        abs(row[field])
        for name in coordinates
        for row in trends[name]
        if row[field] is not None
    ]
    limit = np.quantile(values, .98) if values else 0
    if limit == 0:
        limit = max(values, default=0) or 1
    return cm.ScalarMappable(norm=colors.Normalize(-limit, limit), cmap="coolwarm")


def _rank_ticks(set_ticks, bins):
    indices = np.linspace(0, len(bins) - 1, num=min(5, len(bins)), dtype=int)
    set_ticks(indices, [f"{bins[i]['median']:.3g}" for i in indices])


def _heatmap(axis, rows, axes, coordinate, metric, mapping):
    x_bins, y_bins = axes[coordinate]["bins"], axes["lightness"]["bins"]
    field = np.full((max(1, len(y_bins)), max(1, len(x_bins))), np.nan)
    for row in rows:
        field[row["lightness_bin"], row[f"{coordinate}_bin"]] = row[f"delta_{metric}_median"]
    axis.imshow(field, origin="lower", interpolation="nearest", aspect="auto",
                norm=mapping.norm, cmap=mapping.cmap)
    _rank_ticks(axis.set_yticks, y_bins)
    if coordinate == "hue":
        axis.set_xticks([-.5, 2.5, 5.5, 8.5, 11.5], ["0", "90", "180", "270", "360"])
    else:
        _rank_ticks(axis.set_xticks, x_bins)
    return np.isfinite(field).any()


def _marker_strip(index, count):
    """Divide a square evenly among bins with coincident display coordinates."""
    left = index / count - .5
    right = (index + 1) / count - .5
    return MarkerPath([(left, -.5), (right, -.5), (right, .5), (left, .5), (left, -.5)], closed=True)


def _appearance_points(axis, rows, coordinate, mapping, peak_j, maximum):
    positions = defaultdict(list)
    for row in rows:
        x = row[f"baseline_{coordinate}_median"]
        if coordinate == "saturation":
            x = float(_appearance_saturation_position(x))
        y = float(np.clip(_appearance_lightness_position(row["baseline_hk_median"], peak_j), 0, 1))
        positions[x, y].append(row["delta_lightness_median"])

    # A missing result leaves its strip blank so neighbors stay fixed between panels.
    points = defaultdict(list)
    for (x, y), changes in positions.items():
        for index, value in enumerate(changes):
            if value is not None:
                points[index, len(changes)].append((x, y, value))
    for (index, count), samples in points.items():
        x, y, changes = np.asarray(samples).T
        axis.scatter(x, y, c=changes, cmap=mapping.cmap, norm=mapping.norm,
                     marker=_marker_strip(index, count), s=54, linewidths=.2, edgecolors="white")
    axis.set_xlim(-.025 * maximum, 1.025 * maximum)
    axis.set_ylim(-.025, 1.025)
    ticks = np.array((0.0, 1.0, peak_j))
    axis.set_yticks(_appearance_lightness_position(100 * ticks, peak_j), [f"{v:.3g}" for v in ticks])
    return bool(points)


def _draw_figure(path, analysis, rows, title, coordinate, metric, appearance,
                 mapping):
    controls = analysis["control_values"]
    by_control = defaultdict(list)
    for row in rows:
        by_control[row["control_value"]].append(row)
    columns = min(4, len(controls))
    height = (len(controls) + columns - 1) // columns
    figure, panels = plt.subplots(height, columns, figsize=(3.9 * columns, 3.4 * height),
                                  squeeze=False, constrained_layout=True)
    if appearance:
        peak_j = _appearance_peak_j(analysis["viewing_reference_nits"])
        if coordinate == "saturation":
            maximum, xlabel = 1, "Compressed control=0 saturation"
        else:
            maximum = max((r["baseline_chroma_median"] for r in rows), default=0) or 1
            xlabel = "Control=0 raw chroma C"
        ylabel = "Control=0 J_HK / 100 (nonlinear scale)"
    else:
        xlabel = "Control=0 hue sector (°)" if coordinate == "hue" else "Control=0 saturation (median per bin)"
        ylabel = "Control=0 J_A (median per bin)"
    for axis, control in zip(panels.flat, controls):
        axis.set_facecolor("#eaeaea")
        axis.set_title(f"{analysis['control_name']} {control:g}")
        if appearance:
            valid = _appearance_points(axis, by_control[control], coordinate, mapping, peak_j, maximum)
        else:
            valid = _heatmap(axis, by_control[control], analysis["axes"], coordinate, metric, mapping)
        if not valid:
            axis.text(.5, .5, "No defined changes", transform=axis.transAxes,
                      ha="center", va="center", color="#555555")
    for axis in panels.flat[len(controls):]:
        axis.set_visible(False)
    figure.suptitle(title)
    figure.supxlabel(xlabel)
    figure.supylabel(ylabel)
    figure.colorbar(mapping, ax=list(panels.flat[:len(controls)]), label=COLOR_LABELS[metric], shrink=.86)
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def _stat(value):
    return "—" if value is None else f"{value:.5g}"


def _summary_rows(summary):
    lines = []
    for row in summary:
        cells = [f"{row['control_value']:g}"]
        for metric in ("lightness", "chroma", "saturation", "hue"):
            low, median, high = [_stat(row[f"delta_{metric}_{p}"]) for p in ("p10", "median", "p90")]
            count = row[f"{metric}_valid_count"]
            cells.append(f"{median} ({low} to {high}, n={count:,})")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _bin_rows(axes):
    lines = []
    for metric in ("lightness", "chroma", "saturation", "hue"):
        counts = [entry["count"] for entry in axes[metric]["bins"]]
        occupied = sum(count > 0 for count in counts)
        span = f"{min(counts):,} to {max(counts):,}" if counts else "—"
        lines.append(f"| {metric.capitalize()} | {occupied} | {sum(counts):,} | {span} |")
    return "\n".join(lines)


def _file_rows(files, control_name):
    lines = [
        f"| {control_name} | File | Size | Channels | Types | Compression | Metadata |",
        "| ---: | --- | ---: | --- | --- | --- | --- |",
    ]
    for record in files:
        types = ", ".join(
            f"{name}={value}" for name, value in sorted(record["channel_types"].items())
        )
        metadata = ", ".join(
            f"{name}={value}" for name, value in sorted(record["metadata"].items())
        ) or "untagged"
        channels = ", ".join(record["channels"])
        lines.append(
            f"| {record['control_value']:g} | `{record['name']}` | "
            f"{record['width']:,} × {record['height']:,} | {channels} | "
            f"{types} | {record['compression']} | {metadata} |"
        )
    return "\n".join(lines)


def write_report(output_dir, analysis, trends):
    """Write control=0-relative figures and the accompanying Markdown report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Accept the analyzer's former reference mapping during the call-site update.
    if "control_zero" in trends:
        trends = trends["control_zero"]
    mappings = {
        "lightness": _color_mapping(trends, "lightness", ("saturation", "chroma", "hue")),
        "saturation": _color_mapping(trends, "saturation", ("saturation",)),
        "hue": _color_mapping(trends, "hue", ("hue",)),
    }
    figures = []
    for filename, title, coordinate, metric, appearance in FIGURES:
        _draw_figure(
            output_dir / filename,
            analysis,
            trends[coordinate],
            title,
            coordinate,
            metric,
            appearance,
            mappings[metric],
        )
        figures.append(f"![{title}]({filename})")
    gallery = "\n\n".join(figures)
    width, height = analysis["width"], analysis["height"]
    body = f"""# {analysis['dataset_name']}

## Control response

Each of the {len(analysis['control_values'])} graded images contains {width:,} × {height:,} pixels. The analysis compares each pixel with the same position in the control=0 image. Positions that share a clipped control=0 color stay in the same bin and each contributes its own response.

Each table cell gives the median paired change, the 10th to 90th percentile interval, and the number of valid pairs. The control=0 row provides a zero check in the control=0 comparison.

### Relative to control=0

| {analysis['control_name']} | ΔJ_A | ΔC | Δsaturation | Signed hue shift (°) |
| ---: | --- | --- | --- | --- |
{_summary_rows(analysis['summary'])}

## Input images

The eight graded images are listed below.

{_file_rows(analysis['files'], analysis['control_name'])}

All image channels carry D65 linear CIE X, Y and Z. modCAM16 uses a {analysis['viewing_reference_nits']:g}-nit reference. Saturation is raw chroma divided by absolute J_A. Each delta is the current value minus the corresponding reference at the same pixel position. A metric needs valid values at both settings. Neutrals have zero saturation and undefined hue. Chromatic samples near zero J_A have undefined saturation.

Signed hue shift takes the shortest rotation in [−180°, 180°). A shift from 359° to 1° is +2°. Hue percentiles unwrap around the circular mean and wrap back into that range. An interval can cross ±180°. A dash denotes an undefined result, including hue distributions with no stable circular mean.

## Baseline bins

The baseline defines up to 16 bins per lightness, chroma and saturation axis. The cuts target equal populations and keep identical values together. Hue uses twelve 30° sectors. A position retains its baseline bins at every setting.

| Axis | Occupied bins | Positions | Smallest to largest bin |
| --- | ---: | ---: | ---: |
{_bin_rows(analysis['axes'])}

## Figures

Color represents the median paired change in an occupied bin. Gray marks unavailable values. Panels measuring the same quantity share a symmetric color scale based on the 98th percentile of absolute bin medians. Values beyond its endpoints use the end colors.

The two square-marker figures place each bin at its median control=0 x coordinate and median J_HK. The saturation figure compresses its x coordinate for display. The chroma figure uses raw C. The nonlinear lightness scale uses a {APPEARANCE_PEAK_NITS:g}-nit peak. Markers beyond its display range appear at the endpoints. Coincident markers divide into stripes, one per bin.

{gallery}

## Data and reproduction

[Summary](summary.csv) · [Saturation bins](saturation-coordinate-trends.csv) · [Chroma bins](chroma-coordinate-trends.csv) · [Hue sectors](hue-coordinate-trends.csv) · [File and bin metadata](analysis.json)

From the repository root run the following command.

    buck2 build --remote-only --config grading-image-study.chart_size=1024 //libraries/grading-image-study:chart_analysis --out libraries/grading-image-study/results/high-chroma-color-lightness-lift
"""
    (output_dir / "study.md").write_text(body, encoding="utf-8")
