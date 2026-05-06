#!/usr/bin/env python3
"""Draw simulator-vs-real correctness figures from JSON data."""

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
    from matplotlib.lines import Line2D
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


MODEL_COLORS = {
    "Qwen/Qwen3-0.6B": "#4C78A8",
    "Qwen/Qwen3-1.7B": "#F58518",
}
CONFIG_MARKERS = {1: "o", 2: "s", 3: "^"}
FIGURE_ASPECT_RATIO = 14.4 / 6.4


def default_output_path() -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return (
        Path("outputs")
        / "drawing"
        / "simulator_correctness"
        / timestamp
        / "simulator_vs_real.png"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot simulator-vs-real throughput and MFU correctness."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).with_name("data.json"),
        help="Input JSON path. Default: drawing/simulator_correctness/data.json",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_output_path(),
        help="Output image path. Default: outputs/drawing/simulator_correctness/<timestamp>/simulator_vs_real.png",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    add_article_figure_args(parser, default_width_ratio=1.0)
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Expected a non-empty object in: {path}")

    records: list[dict[str, object]] = []
    for model_name, model_payload in payload.items():
        if not isinstance(model_payload, dict):
            raise ValueError(f"Expected object for model: {model_name}")
        configs = model_payload.get("config")
        if not isinstance(configs, list) or not configs:
            raise ValueError(f"Expected non-empty config list for model: {model_name}")

        for config_idx, config_payload in enumerate(configs, start=1):
            if not isinstance(config_payload, dict):
                raise ValueError(f"Expected object for {model_name} config {config_idx}")
            simulator = config_payload.get("simulator")
            real = config_payload.get("real")
            if not isinstance(simulator, dict) or not isinstance(real, dict):
                raise ValueError(
                    f"Expected simulator/real objects for {model_name} config {config_idx}"
                )

            sim_throughput = simulator.get("throughput")
            sim_mfu = simulator.get("MFU")
            real_throughput = real.get("throughput")
            real_mfu = real.get("MFU")

            numeric_values = (
                sim_throughput,
                sim_mfu,
                real_throughput,
                real_mfu,
            )
            if not all(isinstance(value, (int, float)) for value in numeric_values):
                raise ValueError(
                    f"Expected numeric throughput/MFU for {model_name} config {config_idx}"
                )

            records.append(
                {
                    "model": model_name,
                    "config_idx": config_idx,
                    "sim_throughput": float(sim_throughput),
                    "real_throughput": float(real_throughput),
                    "sim_mfu": float(sim_mfu),
                    "real_mfu": float(real_mfu),
                }
            )

    return records


def _plot_metric(
    ax: plt.Axes,
    records: list[dict[str, object]],
    sim_key: str,
    real_key: str,
    title: str,
    axis_label: str,
    panel_title_size: float,
) -> None:
    values = [float(record[sim_key]) for record in records] + [
        float(record[real_key]) for record in records
    ]
    min_v = min(values)
    max_v = max(values)
    span = max(max_v - min_v, 1e-6)
    pad = span * 0.12
    lower = min_v - pad
    upper = max_v + pad

    for record in records:
        model = str(record["model"])
        config_idx = int(record["config_idx"])

        ax.scatter(
            float(record[sim_key]),
            float(record[real_key]),
            s=92,
            color=MODEL_COLORS.get(model, "#4C78A8"),
            marker=CONFIG_MARKERS.get(config_idx, "o"),
            edgecolor="white",
            linewidth=0.8,
            alpha=0.95,
            zorder=3,
        )

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        linewidth=1.2,
        color="#64748B",
        zorder=2,
    )
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel(f"模拟值{axis_label}")
    ax.set_ylabel(f"真实值{axis_label}")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)
    ax.text(
        0.03,
        0.96,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=panel_title_size,
        fontweight="bold",
        color="#1F2937",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
    )


def plot(
    records: list[dict[str, object]],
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

    fig, axes = plt.subplots(1, 2, figsize=spec.figsize, gridspec_kw={"wspace": 0.35})
    _plot_metric(
        axes[0],
        records,
        sim_key="sim_throughput",
        real_key="real_throughput",
        title="吞吐对比",
        axis_label="吞吐",
        panel_title_size=spec.smaller(0.5, 8.5),
    )
    _plot_metric(
        axes[1],
        records,
        sim_key="sim_mfu",
        real_key="real_mfu",
        title="MFU 对比",
        axis_label="MFU",
        panel_title_size=spec.smaller(0.5, 8.5),
    )

    model_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=8.5,
            label=model.split("/")[-1].replace("Qwen3-", ""),
        )
        for model, color in MODEL_COLORS.items()
    ]
    config_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="None",
            markerfacecolor="#475569",
            markeredgecolor="#475569",
            markersize=7.5,
            label=f"配置{config_idx}",
        )
        for config_idx, marker in CONFIG_MARKERS.items()
    ]
    ideal_handle = Line2D(
        [0],
        [0],
        linestyle="--",
        linewidth=1.2,
        color="#64748B",
        label="理想线",
    )

    legend_models = fig.legend(
        model_handles,
        [handle.get_label() for handle in model_handles],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.93),
        fontsize=spec.legend_size,
        columnspacing=1.2,
        handletextpad=0.4,
    )
    fig.add_artist(legend_models)
    fig.legend(
        config_handles + [ideal_handle],
        [handle.get_label() for handle in config_handles] + [ideal_handle.get_label()],
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.875),
        fontsize=spec.legend_size,
        columnspacing=1.0,
        handletextpad=0.5,
    )
    fig.suptitle("模拟器精度对比", fontsize=spec.title_size, y=0.98)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.77, bottom=0.19, wspace=0.34)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    records = load_records(args.input)
    plot(
        records,
        args.output,
        args.dpi,
        args.font_size,
        args.textwidth_ratio,
        args.latex_textwidth_in,
    )
    print(f"Saved figure to: {args.output}")


if __name__ == "__main__":
    main()
