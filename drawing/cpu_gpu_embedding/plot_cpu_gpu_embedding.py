#!/usr/bin/env python3
"""Redraw the CPU/GPU embedding comparison figure from local JSON data."""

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

FIGURE_ASPECT_RATIO = 24.1 / 14.16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot GPU and CPU embedding runtime comparison."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).with_name("data.json"),
        help="Input JSON path. Default: drawing/cpu_gpu_embedding/data.json",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).with_name("cpu_gpu_embedding.png"),
        help="Output image path. Default: drawing/cpu_gpu_embedding/cpu_gpu_embedding.png",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    add_article_figure_args(parser, default_width_ratio=0.8)
    parser.add_argument(
        "--y-max",
        type=float,
        default=12.5,
        help="Upper bound of y-axis.",
    )
    return parser.parse_args()


def load_data(path: Path) -> tuple[str, str, list[str], list[dict[str, object]]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    title = payload.get("title")
    ylabel = payload.get("ylabel")
    categories = payload.get("categories")
    series = payload.get("series")

    if not isinstance(title, str) or not title:
        raise ValueError(f"Expected non-empty string title in: {path}")
    if not isinstance(ylabel, str):
        raise ValueError(f"Expected string ylabel in: {path}")
    if not isinstance(categories, list) or not categories or not all(
        isinstance(category, str) and category for category in categories
    ):
        raise ValueError(f"Expected non-empty string categories list in: {path}")
    if not isinstance(series, list) or len(series) < 1:
        raise ValueError(f"Expected a non-empty series list in: {path}")

    category_count = len(categories)
    normalized_series: list[dict[str, object]] = []
    for item in series:
        if not isinstance(item, dict):
            raise ValueError(f"Each series item must be an object: {item!r}")

        label = item.get("label")
        values = item.get("values")
        color = item.get("color")

        if not isinstance(label, str) or not label:
            raise ValueError(f"Each series item needs a non-empty label: {item!r}")
        if not isinstance(color, str) or not color:
            raise ValueError(f"Each series item needs a non-empty color: {item!r}")
        if not isinstance(values, list) or len(values) != category_count or not all(
            isinstance(value, (int, float)) for value in values
        ):
            raise ValueError(
                f"Series {label!r} must contain {category_count} numeric values."
            )

        normalized_series.append(
            {
                "label": label,
                "color": color,
                "values": [float(value) for value in values],
            }
        )

    return title, ylabel, categories, normalized_series


def plot(
    title: str,
    ylabel: str,
    categories: list[str],
    series: list[dict[str, object]],
    output_path: Path,
    font_size: float,
    textwidth_ratio: float,
    latex_textwidth_in: float,
    dpi: int,
    y_max: float,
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
    group_spacing = 0.28
    offsets = [
        (index - (len(series) - 1) / 2.0) * (bar_width + group_spacing / 2.0)
        for index in range(len(series))
    ]

    fig, ax = plt.subplots(figsize=spec.figsize)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for offset, item in zip(offsets, series):
        ax.bar(
            [index + offset for index in x],
            list(item["values"]),
            width=bar_width,
            color=str(item["color"]),
            edgecolor=str(item["color"]),
            linewidth=0.5,
            label=str(item["label"]),
            zorder=3,
        )

    ax.set_xlim(-0.55, len(categories) - 0.45)
    ax.set_ylim(0.0, y_max)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=spec.tick_size)
    ax.set_yticks(list(range(0, int(y_max) + 1, 2)))
    ax.tick_params(axis="x", length=0, pad=8.0)
    ax.tick_params(axis="y", length=0, labelsize=spec.tick_size, pad=8.0)
    ax.set_ylabel(ylabel, fontsize=spec.label_size, labelpad=10.0)

    ax.grid(axis="y", color="#D9D9D9", linewidth=1.6, zorder=0)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#D9D9D9")
    ax.spines["bottom"].set_linewidth(1.4)

    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=len(series),
        frameon=False,
        fontsize=spec.legend_size,
        handlelength=0.6,
        handletextpad=0.25,
        columnspacing=1.5,
        handles=ax.get_legend_handles_labels()[0],
        labels=ax.get_legend_handles_labels()[1],
    )
    fig.suptitle(title, fontsize=spec.title_size, y=0.98)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.82, bottom=0.16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    title, ylabel, categories, series = load_data(args.input)
    plot(
        title=title,
        ylabel=ylabel,
        categories=categories,
        series=series,
        output_path=args.output,
        font_size=args.font_size,
        textwidth_ratio=args.textwidth_ratio,
        latex_textwidth_in=args.latex_textwidth_in,
        dpi=args.dpi,
        y_max=args.y_max,
    )
    print(f"Saved figure to: {args.output}")


if __name__ == "__main__":
    main()
