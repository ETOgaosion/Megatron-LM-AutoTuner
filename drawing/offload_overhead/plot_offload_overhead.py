#!/usr/bin/env python3
"""Draw the CPU-GPU offload overhead figure from local JSON data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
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

FIGURE_ASPECT_RATIO = 7.63 / 7.24


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot CPU-GPU offload overhead with grouped bars and ratio annotation."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).with_name("data.json"),
        help="Input JSON path. Default: drawing/offload_overhead/data.json",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).with_name("offload_overhead.png"),
        help="Output image path. Default: drawing/offload_overhead/offload_overhead.png",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    add_article_figure_args(parser, default_width_ratio=0.6)
    return parser.parse_args()


def _validate_values(name: str, values: object, expected_len: int) -> list[float]:
    if not isinstance(values, list) or len(values) != expected_len:
        raise ValueError(
            f"Series {name!r} must contain {expected_len} numeric values, got: {values!r}"
        )
    if not all(isinstance(value, (int, float)) for value in values):
        raise ValueError(f"Series {name!r} contains non-numeric values: {values!r}")
    return [float(value) for value in values]


def load_data(
    path: Path,
) -> tuple[str, str, list[str], list[dict[str, object]], dict[str, object]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    title = payload.get("title")
    ylabel = payload.get("ylabel")
    categories = payload.get("categories")
    series = payload.get("series")
    annotation = payload.get("annotation")

    if not isinstance(title, str) or not title:
        raise ValueError(f"Invalid or missing title in: {path}")
    if not isinstance(ylabel, str):
        raise ValueError(f"Invalid ylabel in: {path}")
    if not isinstance(categories, list) or not categories or not all(
        isinstance(category, str) and category for category in categories
    ):
        raise ValueError(f"Invalid categories in: {path}")
    if not isinstance(series, list) or len(series) < 1:
        raise ValueError(f"Invalid or missing series in: {path}")
    if not isinstance(annotation, dict):
        raise ValueError(f"Invalid or missing annotation in: {path}")

    parsed_series: list[dict[str, object]] = []
    for item in series:
        if not isinstance(item, dict):
            raise ValueError(f"Each series item must be an object, got: {item!r}")

        name = item.get("name")
        color = item.get("color")
        values = item.get("values")
        if not isinstance(name, str) or not name:
            raise ValueError(f"Each series item requires a non-empty name: {item!r}")
        if not isinstance(color, str) or not color:
            raise ValueError(f"Each series item requires a color: {item!r}")

        parsed_series.append(
            {
                "name": name,
                "color": color,
                "values": _validate_values(name, values, len(categories)),
            }
        )

    return title, ylabel, categories, parsed_series, annotation


def _draw_ratio_annotation(
    ax: plt.Axes,
    x_positions: list[float],
    y_values: list[float],
    label: str,
    annotation_size: float,
) -> None:
    start_x, end_x = x_positions
    start_y, end_y = y_values

    arrow = FancyArrowPatch(
        (start_x + 0.02, start_y + 12.0),
        (end_x - 0.08, end_y + 6.0),
        arrowstyle="-|>",
        mutation_scale=18,
        color="#C0392B",
        linewidth=1.5,
        alpha=0.80,
        zorder=5,
    )
    ax.add_patch(arrow)
    ax.text(
        (start_x + end_x) / 2 - 0.02,
        max(start_y, end_y) + 14.0,
        label,
        color="#C0392B",
        fontsize=annotation_size,
        ha="center",
        va="center",
    )


def plot(
    title: str,
    ylabel: str,
    categories: list[str],
    series: list[dict[str, object]],
    annotation: dict[str, object],
    output_path: Path,
    dpi: int,
    font_size: float,
    textwidth_ratio: float,
    latex_textwidth_in: float,
) -> None:
    spec = build_article_figure_spec(
        width_ratio=textwidth_ratio,
        aspect_ratio=FIGURE_ASPECT_RATIO,
        font_size=font_size,
        textwidth_in=latex_textwidth_in,
    )
    setup_matplotlib(plt, spec.font_size)

    fig, ax = plt.subplots(figsize=spec.figsize)
    x = list(range(len(categories)))
    width = 0.26
    offsets = [
        (index - (len(series) - 1) / 2) * (width * 1.28)
        for index in range(len(series))
    ]

    named_positions: dict[str, list[float]] = {}
    named_values: dict[str, list[float]] = {}
    for offset, item in zip(offsets, series):
        name = str(item["name"])
        values = list(item["values"])
        positions = [center + offset for center in x]
        named_positions[name] = positions
        named_values[name] = values
        ax.bar(
            positions,
            values,
            width=width,
            color=str(item["color"]),
            label=name,
            edgecolor=str(item["color"]),
            linewidth=0.8,
            zorder=3,
        )

    all_values = [value for item in series for value in item["values"]]
    y_max = max(all_values)
    ax.set_ylim(0.0, y_max + 40.0)
    ax.set_xlim(-0.38, len(categories) - 0.62)
    ax.set_yticks(range(0, 601, 100))
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=spec.tick_size)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.tick_params(axis="y", length=0, labelsize=spec.tick_size, pad=10)
    ax.grid(axis="y", linestyle="-", linewidth=1.0, alpha=0.18, color="#4d4d4d")
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=spec.label_size)

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#d9d9d9")
    ax.spines["bottom"].set_linewidth(1.0)

    fig.legend(
        handles=ax.get_legend_handles_labels()[0],
        labels=ax.get_legend_handles_labels()[1],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=len(series),
        frameon=False,
        fontsize=spec.legend_size,
        handlelength=0.8,
        handletextpad=0.3,
        columnspacing=0.8,
    )
    fig.suptitle(title, fontsize=spec.title_size, y=0.98)

    annotation_series = annotation.get("series")
    start_index = annotation.get("start_index")
    end_index = annotation.get("end_index")
    label = annotation.get("text")
    if (
        isinstance(annotation_series, str)
        and annotation_series in named_positions
        and isinstance(start_index, int)
        and isinstance(end_index, int)
        and isinstance(label, str)
    ):
        _draw_ratio_annotation(
            ax,
            [
                named_positions[annotation_series][start_index],
                named_positions[annotation_series][end_index],
            ],
            [
                named_values[annotation_series][start_index],
                named_values[annotation_series][end_index],
            ],
            label,
            spec.legend_size,
        )

    fig.subplots_adjust(left=0.13, right=0.98, top=0.84, bottom=0.16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    title, ylabel, categories, series, annotation = load_data(args.input)
    plot(
        title=title,
        ylabel=ylabel,
        categories=categories,
        series=series,
        annotation=annotation,
        output_path=args.output,
        dpi=args.dpi,
        font_size=args.font_size,
        textwidth_ratio=args.textwidth_ratio,
        latex_textwidth_in=args.latex_textwidth_in,
    )
    print(f"Saved figure to: {args.output}")


if __name__ == "__main__":
    main()
