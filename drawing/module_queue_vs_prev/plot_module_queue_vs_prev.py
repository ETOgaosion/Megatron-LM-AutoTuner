#!/usr/bin/env python3
"""Draw the ModuleQueue-vs-previous operator timing figure from local JSON data."""

from __future__ import annotations

import argparse
import json
import sys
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

FIGURE_ASPECT_RATIO = 14.433 / 9.7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot tail-stage ModuleQueue timing against the original operator."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).with_name("data.json"),
        help="Input JSON path. Default: drawing/module_queue_vs_prev/data.json",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).with_name("module_queue_vs_prev.png"),
        help="Output image path. Default: drawing/module_queue_vs_prev/module_queue_vs_prev.png",
    )
    add_article_figure_args(parser, default_width_ratio=0.8)
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    return parser.parse_args()


def load_data(
    path: Path,
) -> tuple[str, str, str, list[str], list[float], list[dict[str, object]]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    title = payload.get("title")
    xlabel = payload.get("xlabel")
    ylabel = payload.get("ylabel")
    categories = payload.get("categories")
    y_ticks = payload.get("y_ticks")
    series = payload.get("series")

    if not isinstance(title, str) or not title:
        raise ValueError(f"Invalid or missing title in: {path}")
    if not isinstance(xlabel, str) or not isinstance(ylabel, str):
        raise ValueError(f"Invalid xlabel/ylabel in: {path}")
    if not isinstance(categories, list) or not categories or not all(
        isinstance(category, str) and category for category in categories
    ):
        raise ValueError(f"Invalid categories in: {path}")
    if not isinstance(y_ticks, list) or not y_ticks or not all(
        isinstance(tick, (int, float)) for tick in y_ticks
    ):
        raise ValueError(f"Invalid y_ticks in: {path}")
    if not isinstance(series, list) or len(series) < 1:
        raise ValueError(f"Invalid or missing series in: {path}")

    parsed_series: list[dict[str, object]] = []
    for item in series:
        if not isinstance(item, dict):
            raise ValueError(f"Each series entry must be an object in: {path}")

        label = item.get("label")
        color = item.get("color")
        values = item.get("values")

        if not isinstance(label, str) or not label:
            raise ValueError(f"Each series entry needs a non-empty label: {item!r}")
        if not isinstance(color, str) or not color:
            raise ValueError(f"Series {label!r} requires a color string.")
        if not isinstance(values, list) or len(values) != len(categories) or not all(
            isinstance(value, (int, float)) for value in values
        ):
            raise ValueError(
                f"Series {label!r} must provide {len(categories)} numeric values."
            )

        parsed_series.append(
            {
                "label": label,
                "color": color,
                "values": [float(value) for value in values],
            }
        )

    return title, xlabel, ylabel, categories, [float(tick) for tick in y_ticks], parsed_series


def plot(
    title: str,
    xlabel: str,
    ylabel: str,
    categories: list[str],
    y_ticks: list[float],
    series: list[dict[str, object]],
    output_path: Path,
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

    x = list(range(len(categories)))
    bar_width = 0.22
    offsets = [
        (index - (len(series) - 1) / 2.0) * (bar_width + 0.06)
        for index in range(len(series))
    ]

    fig, ax = plt.subplots(figsize=spec.figsize)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for offset, item in zip(offsets, series):
        ax.bar(
            [index + offset for index in x],
            item["values"],
            width=bar_width,
            color=str(item["color"]),
            label=str(item["label"]),
            zorder=3,
        )

    ax.set_xlim(-0.5, len(categories) - 0.5)
    ax.set_ylim(0.0, max(y_ticks) + 10.0)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=spec.tick_size)
    ax.set_yticks(y_ticks)
    ax.tick_params(axis="x", length=0, pad=8.0)
    ax.tick_params(axis="y", length=0, labelsize=spec.tick_size, pad=8.0)

    ax.set_xlabel(xlabel, fontsize=spec.label_size, labelpad=10.0)
    ax.set_ylabel(ylabel, fontsize=spec.label_size, labelpad=6.0)

    ax.grid(axis="y", color="#D9D9D9", linewidth=1.1, zorder=0)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#D9D9D9")
    ax.spines["bottom"].set_linewidth(1.0)

    fig.legend(
        handles=ax.get_legend_handles_labels()[0],
        labels=ax.get_legend_handles_labels()[1],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=len(series),
        frameon=False,
        fontsize=spec.legend_size,
        handlelength=0.45,
        handletextpad=0.28,
        columnspacing=1.5,
    )
    fig.suptitle(title, fontsize=spec.title_size, y=0.98)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.82, bottom=0.22)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    title, xlabel, ylabel, categories, y_ticks, series = load_data(args.input)
    plot(
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        categories=categories,
        y_ticks=y_ticks,
        series=series,
        output_path=args.output,
        font_size=args.font_size,
        textwidth_ratio=args.textwidth_ratio,
        latex_textwidth_in=args.latex_textwidth_in,
        dpi=args.dpi,
    )
    print(f"Saved figure to: {args.output}")


if __name__ == "__main__":
    main()
