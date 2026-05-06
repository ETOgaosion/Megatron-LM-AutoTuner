#!/usr/bin/env python3
"""Draw schedule timing comparison from local data.json."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError as exc:
    raise SystemExit(
        "matplotlib is required to draw figures. Install it with: pip install matplotlib"
    ) from exc

REPO_ROOT = next(
    parent for parent in Path(__file__).resolve().parents if (parent / "AGENTS.md").exists()
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plot_style import add_article_figure_args, build_article_figure_spec, setup_matplotlib


SYSTEM_ORDER = ("baseline", "our")
SYSTEM_LABELS = {"baseline": "Baseline", "our": "Ours"}
SYSTEM_COLORS = {"baseline": "#9AA6B2", "our": "#2A9D8F"}
SYSTEM_HATCH = {"baseline": "//", "our": None}
SYSTEM_ALPHA = {"baseline": 0.9, "our": 0.96}
SLICE_START = 4
SLICE_STOP = 12
FIGURE_ASPECT_RATIO = 11.2 / 6.2


def _add_break_marks(ax_top: plt.Axes, ax_bottom: plt.Axes) -> None:
    marker = [(-1, -1), (1, 1)]
    common = dict(
        marker=marker,
        markersize=9,
        linestyle="none",
        color="#334155",
        markeredgewidth=1.4,
        clip_on=False,
    )
    ax_top.plot([0, 1], [0, 0], transform=ax_top.transAxes, **common)
    ax_bottom.plot([0, 1], [1, 1], transform=ax_bottom.transAxes, **common)


def default_output_path() -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return (
        Path("outputs")
        / "drawing"
        / "schedule_timing"
        / timestamp
        / "schedule_timing.png"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot schedule timing comparison for the selected 8-point window plus avg."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).with_name("data.json"),
        help="Input JSON path. Default: drawing/schedule_timing/data.json",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_output_path(),
        help="Output image path. Default: outputs/drawing/schedule_timing/<timestamp>/schedule_timing.png",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Schedule Timing Comparison",
        help="Figure title.",
    )
    add_article_figure_args(parser, default_width_ratio=1.0)
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    return parser.parse_args()


def load_data(path: Path) -> tuple[list[str], dict[str, list[float]]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    labels = [f"MB{i - SLICE_START + 1}" for i in range(SLICE_START, SLICE_STOP)] + ["Avg"]
    series: dict[str, list[float]] = {}

    for system in SYSTEM_ORDER:
        values = payload.get(system)
        if not isinstance(values, dict):
            raise ValueError(f"Missing '{system}' record in: {path}")

        units = values.get("units")
        avg = values.get("avg")
        if not isinstance(units, list) or len(units) < SLICE_STOP:
            raise ValueError(
                f"'{system}.units' must contain at least {SLICE_STOP} numeric entries"
            )
        if not isinstance(avg, (int, float)):
            raise ValueError(f"'{system}.avg' must be numeric")

        window = units[SLICE_START:SLICE_STOP]
        if not all(isinstance(value, (int, float)) for value in window):
            raise ValueError(f"'{system}.units[{SLICE_START}:{SLICE_STOP}]' must be numeric")

        series[system] = [float(value) for value in window] + [float(avg)]

    return labels, series


def plot(
    labels: list[str],
    series: dict[str, list[float]],
    output_path: Path,
    title: str,
    font_size: float,
    textwidth_ratio: float,
    latex_textwidth_in: float,
    dpi: int,
) -> None:
    spec = build_article_figure_spec(
        width_ratio=textwidth_ratio,
        aspect_ratio=FIGURE_ASPECT_RATIO,
        font_size=font_size,
        textwidth_in=latex_textwidth_in,
    )
    setup_matplotlib(plt, spec.font_size)

    x = list(range(len(labels)))
    width = 0.34
    offsets = {"baseline": -width / 2, "our": width / 2}

    all_values = [value for values in series.values() for value in values]
    max_value = max(all_values)
    max_index = max(
        range(len(labels)),
        key=lambda idx: max(series[system][idx] for system in SYSTEM_ORDER),
    )
    non_outlier_values = [
        value
        for idx in range(len(labels))
        if idx != max_index
        for system in SYSTEM_ORDER
        for value in (series[system][idx],)
    ]
    bottom_upper = max(non_outlier_values) * 1.65
    top_lower = min(series[system][max_index] for system in SYSTEM_ORDER) * 0.82
    top_upper = max_value * 1.12

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=spec.figsize,
        gridspec_kw={"height_ratios": (1.0, 3.0), "hspace": 0.05},
    )
    ax_top.set_ylim(top_lower, top_upper)
    ax_bottom.set_ylim(0.0, bottom_upper)

    for system in SYSTEM_ORDER:
        positions = [idx + offsets[system] for idx in x]
        bars_top = ax_top.bar(
            positions,
            series[system],
            width=width,
            color=SYSTEM_COLORS[system],
            alpha=SYSTEM_ALPHA[system],
            label=SYSTEM_LABELS[system],
            hatch=SYSTEM_HATCH[system],
            edgecolor="#4A4A4A" if system == "baseline" else "none",
            linewidth=0.7 if system == "baseline" else 0.0,
            zorder=2,
        )
        ax_bottom.bar(
            positions,
            series[system],
            width=width,
            color=SYSTEM_COLORS[system],
            alpha=SYSTEM_ALPHA[system],
            hatch=SYSTEM_HATCH[system],
            edgecolor="#4A4A4A" if system == "baseline" else "none",
            linewidth=0.7 if system == "baseline" else 0.0,
            zorder=2,
        )

    for idx in x:
        baseline_value = series["baseline"][idx]
        our_value = series["our"][idx]
        reduction = (baseline_value - our_value) / baseline_value * 100 if baseline_value else 0.0
        top_value = max(baseline_value, our_value)
        target_ax = ax_top if top_value >= top_lower else ax_bottom
        axis_min, axis_max = target_ax.get_ylim()
        axis_span = axis_max - axis_min
        extra_offset = 0.08 if idx % 2 == 0 else 0.13
        if idx == len(x) - 1:
            extra_offset = 0.14
        label_y = top_value + axis_span * extra_offset
        if target_ax is ax_top:
            label_y = min(label_y, axis_max - axis_span * 0.10)
        target_ax.text(
            idx,
            label_y,
            f"-{reduction:.1f}%",
            ha="center",
            va="bottom",
            fontsize=spec.smaller(2.0, 7.0),
            fontweight="bold",
            color="#264653",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
        )

    for ax in (ax_top, ax_bottom):
        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.45)
        ax.set_axisbelow(True)
        ax.spines["right"].set_visible(True)

    ax_top.spines["bottom"].set_visible(False)
    ax_bottom.spines["top"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_top.tick_params(axis="y", labelsize=spec.tick_size)
    ax_bottom.tick_params(axis="y", labelsize=spec.tick_size)
    ax_bottom.set_xticks(x)
    ax_bottom.set_xticklabels(labels, fontsize=spec.tick_size)
    ax_bottom.set_ylabel("Time", fontsize=spec.label_size)
    ax_bottom.axvline(len(labels) - 1.5, color="#D0D7DE", linewidth=1.0, linestyle=":")

    _add_break_marks(ax_top, ax_bottom)

    handles, legend_labels = ax_top.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        fontsize=spec.legend_size,
        frameon=False,
    )
    fig.suptitle(title, fontsize=spec.title_size, y=0.98)

    fig.subplots_adjust(left=0.12, right=0.98, top=0.82, bottom=0.13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    labels, series = load_data(args.input)
    plot(
        labels=labels,
        series=series,
        output_path=args.output,
        title=args.title,
        font_size=args.font_size,
        textwidth_ratio=args.textwidth_ratio,
        latex_textwidth_in=args.latex_textwidth_in,
        dpi=args.dpi,
    )
    print(f"Saved figure to: {args.output}")


if __name__ == "__main__":
    main()
