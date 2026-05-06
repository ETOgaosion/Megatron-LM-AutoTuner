#!/usr/bin/env python3
"""Draw pipeline activation-memory comparison from local data.json."""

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

FIGURE_ASPECT_RATIO = 14.5 / 6.75


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot GPU activation memory by pipeline rank."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).with_name("data.json"),
        help="Input JSON path. Default: drawing/pp_activation/data.json",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).with_name("pp_activation.png"),
        help="Output image path. Default: drawing/pp_activation/pp_activation.png",
    )
    add_article_figure_args(parser, default_width_ratio=0.8)
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    parser.add_argument(
        "--y-max",
        type=float,
        default=60.0,
        help="Upper bound of y-axis.",
    )
    return parser.parse_args()


def load_data(path: Path) -> tuple[str, str, list[int], list[dict[str, object]]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    xlabel = payload.get("xlabel")
    ylabel = payload.get("ylabel")
    ranks = payload.get("ranks")
    series = payload.get("series")

    if not isinstance(xlabel, str) or not isinstance(ylabel, str):
        raise ValueError(f"Expected string xlabel/ylabel in: {path}")
    if not isinstance(ranks, list) or not ranks or not all(
        isinstance(rank, int) for rank in ranks
    ):
        raise ValueError(f"Expected a non-empty integer ranks list in: {path}")
    if not isinstance(series, list) or len(series) < 1:
        raise ValueError(f"Expected a non-empty series list in: {path}")

    rank_count = len(ranks)
    normalized_series: list[dict[str, object]] = []
    for item in series:
        if not isinstance(item, dict):
            raise ValueError(f"Each series entry must be an object in: {path}")

        label = item.get("label")
        values = item.get("values")
        color = item.get("color", "#4472C4")

        if not isinstance(label, str):
            raise ValueError("Each series entry needs a string 'label'.")
        if not isinstance(values, list) or len(values) != rank_count or not all(
            isinstance(value, (int, float)) for value in values
        ):
            raise ValueError(
                f"Series '{label}' must provide {rank_count} numeric values."
            )
        if not isinstance(color, str) or not color:
            raise ValueError(f"Series '{label}' needs a non-empty color string.")

        normalized_series.append(
            {
                "label": label,
                "values": [float(value) for value in values],
                "color": color,
            }
        )

    return xlabel, ylabel, ranks, normalized_series


def plot(
    xlabel: str,
    ylabel: str,
    ranks: list[int],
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

    x = list(range(len(ranks)))
    bar_width = 0.22
    offsets = [
        (index - (len(series) - 1) / 2.0) * (bar_width + 0.05)
        for index in range(len(series))
    ]

    fig, ax = plt.subplots(figsize=spec.figsize)

    for offset, item in zip(offsets, series):
        label = str(item["label"])
        values = item["values"]
        color = str(item["color"])
        ax.bar(
            [index + offset for index in x],
            values,
            width=bar_width,
            color=color,
            label=label,
            zorder=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(rank) for rank in ranks], fontsize=spec.tick_size)
    ax.set_xlabel(xlabel, fontsize=spec.label_size)
    ax.set_ylabel(ylabel, fontsize=spec.label_size)
    ax.set_ylim(0.0, y_max)
    ax.set_yticks(list(range(0, int(y_max) + 1, 10)))
    ax.tick_params(axis="y", labelsize=spec.tick_size, pad=6.0)
    ax.tick_params(axis="x", pad=6.0)
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center",
        ncol=len(series),
        frameon=False,
        fontsize=spec.legend_size,
        bbox_to_anchor=(0.5, 1.02),
    )

    fig.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.20)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    xlabel, ylabel, ranks, series = load_data(args.input)
    plot(
        xlabel=xlabel,
        ylabel=ylabel,
        ranks=ranks,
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
