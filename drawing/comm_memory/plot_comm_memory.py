#!/usr/bin/env python3
"""Draw communication memory utilization from JSON data."""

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

FIGURE_ASPECT_RATIO = 8.6 / 5.4


def default_output_path() -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("outputs") / "drawing" / "comm_memory" / timestamp / "comm_memory.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot communication memory with dual y-axes (total bar + runtime bar)."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).with_name("data.json"),
        help="Input JSON path. Default: drawing/comm_memory/data.json",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_output_path(),
        help="Output image path. Default: outputs/drawing/comm_memory/<timestamp>/comm_memory.png",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    add_article_figure_args(parser, default_width_ratio=0.8)
    return parser.parse_args()


def load_data(path: Path) -> tuple[list[str], list[float], list[float]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    runtime = payload["runtime_memory"]
    offload = payload["offload_memory"]

    systems = list(runtime.keys())
    runtime_values = [float(runtime[name]) for name in systems]
    offload_values = [float(offload[name]) for name in systems]
    total_values = [
        runtime_v + offload_v
        for runtime_v, offload_v in zip(runtime_values, offload_values)
    ]

    return systems, runtime_values, total_values


def _build_axis_limits(
    values: list[float], lower_pad_ratio: float, upper_pad_ratio: float
) -> tuple[float, float]:
    min_v = min(values)
    max_v = max(values)
    span = max(1.0, max_v - min_v)
    y_min = min_v - lower_pad_ratio * span
    if y_min == 0:
        y_min = 0.01
    y_max = max_v + upper_pad_ratio * span
    return y_min, y_max


def plot(
    systems: list[str],
    runtime_values: list[float],
    total_values: list[float],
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
    x = list(range(len(systems)))
    fig, ax = plt.subplots(figsize=spec.figsize)
    ax_runtime = ax.twinx()
    total_label_size = spec.smaller(0.0, 8.5)
    runtime_label_size = spec.smaller(1.0, 8.0)

    bar_width = 0.28
    total_x = [idx - bar_width / 2 for idx in x]
    runtime_x = [idx + bar_width / 2 for idx in x]
    bars_total = ax.bar(
        total_x,
        total_values,
        color="#F58518",
        label="总显存",
        width=bar_width,
        alpha=0.85,
    )
    bars_runtime = ax_runtime.bar(
        runtime_x,
        runtime_values,
        color="#4C78A8",
        label="运行时显存",
        width=bar_width,
        alpha=0.9,
    )

    for bar, total_v in zip(bars_total, total_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            total_v + 0.35,
            f"{total_v:.2f}",
            ha="center",
            va="bottom",
            fontsize=total_label_size,
            color="#1f1f1f",
        )
    for bar, runtime_v in zip(bars_runtime, runtime_values):
        ax_runtime.text(
            bar.get_x() + bar.get_width() / 2,
            runtime_v + 0.20,
            f"{runtime_v:.2f}",
            ha="center",
            va="bottom",
            fontsize=runtime_label_size,
            color="#2E5E8C",
        )

    ax.set_xlim(-0.42, len(systems) - 0.58)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=spec.tick_size)
    ax.set_ylabel("总显存（GB）", fontsize=spec.label_size, color="#A04E09")
    ax_runtime.set_ylabel("运行时显存（GB）", fontsize=spec.label_size, color="#2E5E8C")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", colors="#A04E09")
    ax_runtime.tick_params(axis="y", colors="#2E5E8C")
    handles, labels = ax.get_legend_handles_labels()
    runtime_handles, runtime_labels = ax_runtime.get_legend_handles_labels()
    fig.suptitle("高效通信库显存节省", fontsize=spec.title_size, y=0.96)
    fig.legend(
        handles + runtime_handles,
        labels + runtime_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=2,
        fontsize=spec.legend_size,
        frameon=False,
    )
    _, shared_max = _build_axis_limits(
        total_values + runtime_values, lower_pad_ratio=0.0, upper_pad_ratio=0.22
    )
    shared_min = 0.0
    ax.set_ylim(shared_min, shared_max)
    ax_runtime.set_ylim(shared_min, shared_max)
    fig.subplots_adjust(left=0.13, right=0.87, top=0.79, bottom=0.16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    systems, runtime_values, total_values = load_data(args.input)
    plot(
        systems=systems,
        runtime_values=runtime_values,
        total_values=total_values,
        output_path=args.output,
        dpi=args.dpi,
        font_size=args.font_size,
        textwidth_ratio=args.textwidth_ratio,
        latex_textwidth_in=args.latex_textwidth_in,
    )
    print(f"Saved figure to: {args.output}")


if __name__ == "__main__":
    main()
