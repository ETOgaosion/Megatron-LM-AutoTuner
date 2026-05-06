#!/usr/bin/env python3
"""Draw CP overlap overhead from local data.json."""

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

FIGURE_ASPECT_RATIO = 9.4 / 5.6


def default_output_path() -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return (
        Path("outputs")
        / "drawing"
        / "cp_overlap_effect"
        / timestamp
        / "cp_overlap_effect.png"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot CP overlap overhead using original vs optimized latency."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).with_name("data.json"),
        help="Input JSON path. Default: drawing/cp_overlap_effect/data.json",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_output_path(),
        help="Output image path. Default: outputs/drawing/cp_overlap_effect/<timestamp>/cp_overlap_effect.png",
    )
    parser.add_argument(
        "--title", type=str, default="序列并行计算通信重叠开销", help="Figure title."
    )
    add_article_figure_args(parser, default_width_ratio=0.8)
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    return parser.parse_args()


def load_data(
    path: Path,
) -> tuple[list[str], list[float], list[float], list[float], str]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    models: list[str] = []
    original: list[float] = []
    optimized: list[float] = []
    blank: list[float] = []
    unit = "value"

    for item in payload:
        model = item.get("model")
        data = item.get("data", {})
        original_value = data.get("original")
        optimized_value = data.get("our")
        blank_value = data.get("blank")
        current_unit = item.get("unit")

        if (
            not isinstance(model, str)
            or not isinstance(original_value, (int, float))
            or not isinstance(optimized_value, (int, float))
            or not isinstance(blank_value, (int, float))
        ):
            raise ValueError(
                f"Invalid record in {path}: each item needs model + numeric data.original/data.our/data.blank"
            )

        models.append(model)
        original.append(float(original_value))
        optimized.append(float(optimized_value))
        blank.append(float(blank_value))
        if isinstance(current_unit, str) and current_unit:
            unit = current_unit

    if not models:
        raise ValueError(f"No valid data found in: {path}")

    return models, original, optimized, blank, unit


def plot(
    models: list[str],
    original: list[float],
    optimized: list[float],
    blank: list[float],
    unit: str,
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
    x = list(range(len(models)))
    width = 0.24

    fig, ax = plt.subplots(figsize=spec.figsize)
    ax.bar(
        [idx - width for idx in x],
        original,
        width=width,
        color="#9AA6B2",
        label="原始方案",
        alpha=0.95,
    )
    ax.bar(
        x,
        optimized,
        width=width,
        color="#2A9D8F",
        label="优化方案",
        alpha=0.95,
    )
    ax.bar(
        [idx + width for idx in x],
        blank,
        width=width,
        color="#E9C46A",
        label="无通信纯计算",
        alpha=0.95,
    )

    all_values = original + optimized + blank
    min_value = min(all_values)
    max_value = max(all_values)
    span = max(1.0, max_value - min_value)
    y_min = min_value - 0.12 * span
    y_max = max_value + 0.30 * span
    ax.set_ylim(y_min, y_max)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=spec.tick_size)
    ax.set_ylabel(f"时延（{unit}）", fontsize=spec.label_size)
    ax.set_title(title, fontsize=spec.title_size)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=spec.legend_size)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    models, original, optimized, blank, unit = load_data(args.input)
    plot(
        models=models,
        original=original,
        optimized=optimized,
        blank=blank,
        unit=unit,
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
