#!/usr/bin/env python3
"""Draw recompute figures from local JSON data."""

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


DEFAULT_FIGSIZE = (9.4, 5.8)
DEFAULT_COLOR = "#4472C4"
DEFAULT_GRID_COLOR = "#D9D9D9"


def default_output_dir() -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("outputs") / "drawing" / "recompute" / timestamp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot recompute memory/time figures from drawing/recompute/data.json."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).with_name("data.json"),
        help="Input JSON path. Default: drawing/recompute/data.json",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=default_output_dir(),
        help="Output directory used to save all rendered PNGs.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    add_article_figure_args(parser, default_width_ratio=0.8)
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Save figures with transparent background.",
    )
    return parser.parse_args()


def load_data(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    charts = payload.get("charts")
    if not isinstance(charts, list) or not charts:
        raise ValueError(f"Expected a non-empty 'charts' list in: {path}")
    return payload


def _require_string(record: dict[str, object], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Expected non-empty string for '{key}', got: {value!r}")
    return value


def _require_series(record: dict[str, object]) -> tuple[list[str], list[float]]:
    items = record.get("series")
    if not isinstance(items, list) or not items:
        raise ValueError("Each chart needs a non-empty 'series' list")

    labels: list[str] = []
    values: list[float] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"Invalid series item: {item!r}")
        label = item.get("label")
        value = item.get("value")
        if not isinstance(label, str) or not label:
            raise ValueError(f"Series item needs non-empty 'label': {item!r}")
        if not isinstance(value, (int, float)):
            raise ValueError(f"Series item needs numeric 'value': {item!r}")
        labels.append(label)
        values.append(float(value))
    return labels, values


def _require_string_map(record: dict[str, object], key: str) -> dict[str, str]:
    value = record.get(key)
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Expected non-empty object for '{key}', got: {value!r}")

    result: dict[str, str] = {}
    for item_key, item_value in value.items():
        if not isinstance(item_key, str) or not isinstance(item_value, str):
            raise ValueError(f"Expected string map for '{key}', got: {value!r}")
        result[item_key] = item_value
    return result


def _parse_original_values(raw_values: str) -> list[float]:
    values = [float(token) for token in raw_values.split()]
    if not values:
        raise ValueError("Expected at least one numeric token in original_data")
    return values


def _resolve_values(payload: dict[str, object], chart: dict[str, object]) -> list[float]:
    source_model = chart.get("source_model")
    source_metric = chart.get("source_metric")
    if isinstance(source_model, str) and isinstance(source_metric, str):
        original_data = payload.get("original_data")
        if not isinstance(original_data, dict):
            raise ValueError("Chart references original_data but original_data is missing")
        model_payload = _require_string_map(original_data, source_model)
        raw_values = model_payload.get(source_metric)
        if not isinstance(raw_values, str) or not raw_values.strip():
            raise ValueError(
                f"Missing original_data[{source_model!r}][{source_metric!r}] entry"
            )
        return _parse_original_values(raw_values)

    _, values = _require_series(chart)
    return values


def _resolve_labels(chart: dict[str, object], num_values: int) -> list[str]:
    labels = chart.get("labels")
    if isinstance(labels, list):
        if len(labels) != num_values:
            raise ValueError(
                f"Expected {num_values} labels for chart, got {len(labels)}: {labels!r}"
            )
        if not all(isinstance(item, str) and item for item in labels):
            raise ValueError(f"Expected non-empty string labels, got: {labels!r}")
        return list(labels)

    series_labels, series_values = _require_series(chart)
    if len(series_labels) != num_values or len(series_values) != num_values:
        raise ValueError(
            "Chart labels are ambiguous: provide explicit 'labels' when source data length "
            "does not match the fallback 'series' length."
        )
    return series_labels


def _compute_ylim(values: list[float], baseline_zero: bool) -> tuple[float, float]:
    min_value = min(values)
    max_value = max(values)
    span = max(max_value - min_value, 1.0)
    y_min = 0.0 if baseline_zero else max(0.0, min_value - 0.18 * span)
    y_max = max_value + 0.22 * span
    if y_max <= y_min:
        y_max = y_min + 1.0
    return y_min, y_max


def plot_chart(
    payload: dict[str, object],
    chart: dict[str, object],
    output_dir: Path,
    dpi: int,
    font_size: float,
    textwidth_ratio: float,
    latex_textwidth_in: float,
    transparent: bool,
) -> Path:
    filename = _require_string(chart, "filename")
    title = _require_string(chart, "title")
    ylabel = _require_string(chart, "ylabel")
    color = chart.get("color", DEFAULT_COLOR)
    if not isinstance(color, str) or not color:
        raise ValueError(f"Expected color string, got: {color!r}")

    values = _resolve_values(payload, chart)
    labels = _resolve_labels(chart, num_values=len(values))
    rotation = float(chart.get("rotation", 18.0))
    annotate = bool(chart.get("annotate", False))
    baseline_zero = bool(chart.get("baseline_zero", True))
    figsize = chart.get("figsize", list(DEFAULT_FIGSIZE))
    if (
        not isinstance(figsize, list)
        or len(figsize) != 2
        or not all(isinstance(item, (int, float)) for item in figsize)
    ):
        raise ValueError(f"Expected two-number 'figsize', got: {figsize!r}")

    spec = build_article_figure_spec(
        width_ratio=textwidth_ratio,
        aspect_ratio=float(figsize[0]) / float(figsize[1]),
        font_size=font_size,
        textwidth_in=latex_textwidth_in,
    )
    fig, ax = plt.subplots(figsize=spec.figsize)
    x = list(range(len(labels)))
    bars = ax.bar(x, values, width=0.56, color=color, edgecolor="none", alpha=0.95)

    y_min, y_max = _compute_ylim(values, baseline_zero=baseline_zero)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rotation, ha="right")
    ax.set_ylabel(ylabel, fontsize=spec.label_size)
    ax.set_title(title, fontsize=spec.title_size)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.65, color=DEFAULT_GRID_COLOR)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if annotate:
        value_offset = (y_max - y_min) * 0.018
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + value_offset,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=spec.smaller(1.0, 8.0),
                color="#1F1F1F",
            )

    fig.tight_layout()
    output_path = output_dir / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, transparent=transparent)
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    payload = load_data(args.input)
    charts = payload["charts"]
    setup_matplotlib(plt, args.font_size)

    output_paths = [
        plot_chart(
            payload=payload,
            chart=chart,
            output_dir=args.output_dir,
            dpi=args.dpi,
            font_size=args.font_size,
            textwidth_ratio=args.textwidth_ratio,
            latex_textwidth_in=args.latex_textwidth_in,
            transparent=args.transparent,
        )
        for chart in charts
    ]

    print("Saved figures:")
    for path in output_paths:
        print(path)


if __name__ == "__main__":
    main()
