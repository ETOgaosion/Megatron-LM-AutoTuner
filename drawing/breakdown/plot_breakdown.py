#!/usr/bin/env python3
"""Draw per-machine latency breakdown for baseline vs ours."""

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
    from matplotlib.patches import Patch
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


SEGMENTS = ("attn", "moe", "other")
SEGMENT_COLORS = {
    "attn": "#4C78A8",
    "moe": "#F58518",
    "other": "#9AA6B2",
}
SYSTEMS = ("baseline", "ours")
SYSTEM_LABELS = {"baseline": "基线方案", "ours": "优化方案"}
FIGURE_ASPECT_RATIO = 10.2 / 5.8


def default_output_path() -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("outputs") / "drawing" / "breakdown" / timestamp / "breakdown.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot breakdown latency for baseline vs ours on each machine."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).with_name("data.json"),
        help="Input JSON path. Default: drawing/breakdown/data.json",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_output_path(),
        help="Output image path. Default: outputs/drawing/breakdown/<timestamp>/breakdown.png",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="时延拆解：基线方案 vs 优化方案",
        help="Figure title.",
    )
    add_article_figure_args(
        parser,
        default_width_ratio=1.0,
        default_font_size=12.0,
    )
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    return parser.parse_args()


def _extract_duration(record: dict[str, object], key: str) -> tuple[float, str | None]:
    value = record.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Expected '{key}' to be an object, got: {type(value)!r}")

    duration = value.get("duration")
    unit = value.get("unit")
    if not isinstance(duration, (int, float)):
        raise ValueError(f"Expected '{key}.duration' to be numeric, got: {duration!r}")
    if unit is not None and not isinstance(unit, str):
        raise ValueError(f"Expected '{key}.unit' to be a string, got: {unit!r}")

    return float(duration), unit


def load_data(path: Path) -> tuple[list[str], dict[str, list[float]], str]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, list) or not payload:
        raise ValueError(f"Expected a non-empty list in: {path}")

    machines: list[str] = []
    series = {
        f"{system}_{segment}": []
        for system in SYSTEMS
        for segment in SEGMENTS
    }
    series.update({f"{system}_total": [] for system in SYSTEMS})
    expected_unit: str | None = None

    for item in payload:
        if not isinstance(item, dict):
            raise ValueError(f"Each record must be an object, got: {type(item)!r}")

        machine = item.get("machine")
        if not isinstance(machine, str) or not machine:
            raise ValueError(f"Each record must contain a non-empty 'machine': {item!r}")
        machines.append(machine)

        for system in SYSTEMS:
            values = item.get(system)
            if not isinstance(values, dict):
                raise ValueError(f"Record for {machine} is missing '{system}' data")

            attn, attn_unit = _extract_duration(values, "attn")
            moe, moe_unit = _extract_duration(values, "moe")
            total, total_unit = _extract_duration(values, "total")
            unit_candidates = [unit for unit in (attn_unit, moe_unit, total_unit) if unit]

            if unit_candidates:
                current_unit = unit_candidates[0]
                if any(unit != current_unit for unit in unit_candidates):
                    raise ValueError(
                        f"Inconsistent units for machine={machine}, system={system}: {unit_candidates}"
                    )
                if expected_unit is None:
                    expected_unit = current_unit
                elif expected_unit != current_unit:
                    raise ValueError(
                        f"Mixed units across records: expected {expected_unit}, got {current_unit}"
                    )

            other = total - attn - moe
            if other < -1e-6:
                raise ValueError(
                    f"total is smaller than attn + moe for machine={machine}, system={system}"
                )
            other = max(0.0, other)

            series[f"{system}_attn"].append(attn)
            series[f"{system}_moe"].append(moe)
            series[f"{system}_other"].append(other)
            series[f"{system}_total"].append(total)

    return machines, series, expected_unit or "value"


def plot(
    machines: list[str],
    series: dict[str, list[float]],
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
    fig, ax = plt.subplots(figsize=spec.figsize)
    x = list(range(len(machines)))
    width = 0.20
    offsets = {"baseline": -width * 0.70, "ours": width * 0.70}
    alphas = {"baseline": 0.55, "ours": 0.92}
    hatches = {"baseline": "//", "ours": None}

    all_totals = series["baseline_total"] + series["ours_total"]
    y_max = max(all_totals) * 1.24
    ax.set_ylim(0.0, y_max)

    for system in SYSTEMS:
        bottoms = [0.0] * len(machines)
        positions = [idx + offsets[system] for idx in x]

        for segment in SEGMENTS:
            heights = series[f"{system}_{segment}"]
            bars = ax.bar(
                positions,
                heights,
                width=width,
                bottom=bottoms,
                color=SEGMENT_COLORS[segment],
                alpha=alphas[system],
                hatch=hatches[system],
                edgecolor="#3A3A3A" if system == "baseline" else "none",
                linewidth=0.6 if system == "baseline" else 0.0,
            )

            for bar, height, bottom in zip(bars, heights, bottoms):
                if height <= 0:
                    continue
                if height >= y_max * 0.06:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bottom + height / 2,
                        f"{height:.1f}",
                        ha="center",
                        va="center",
                        fontsize=spec.smaller(0.5, 9.5),
                        color="white" if segment != "other" else "#1F1F1F",
                    )
            bottoms = [bottom + height for bottom, height in zip(bottoms, heights)]

        for xpos, total in zip(positions, series[f"{system}_total"]):
            ax.text(
                xpos,
                total + y_max * 0.018,
                f"{total:.1f}",
                ha="center",
                va="bottom",
                fontsize=spec.smaller(0.0, 10.0),
                fontweight="bold",
                color="#1F1F1F",
            )

    for idx, machine in enumerate(machines):
        baseline_total = series["baseline_total"][idx]
        ours_total = series["ours_total"][idx]
        reduction = (baseline_total - ours_total) / baseline_total * 100.0
        ax.text(
            idx,
            max(baseline_total, ours_total) + y_max * 0.08,
            f"-{reduction:.1f}%",
            ha="center",
            va="bottom",
            fontsize=spec.smaller(0.0, 10.5),
            color="#12715B",
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(machines, fontsize=spec.tick_size + 1.0)
    ax.set_ylabel(f"时延（{unit}）", fontsize=spec.label_size)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.4)
    ax.set_axisbelow(True)

    segment_handles = [
        Patch(
            facecolor=SEGMENT_COLORS[segment],
            label={"attn": "注意力", "moe": "MoE", "other": "其他"}[segment],
        )
        for segment in SEGMENTS
    ]
    system_handles = [
        Patch(
            facecolor="#D9D9D9",
            edgecolor="#3A3A3A",
            hatch="//",
            label="基线（斜线）",
        ),
        Patch(facecolor="#D9D9D9", edgecolor="#3A3A3A", label="优化（实色）"),
    ]
    fig.suptitle(title, fontsize=spec.title_size, y=0.98)
    legend_segments = fig.legend(
        handles=segment_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=3,
        fontsize=spec.legend_size,
        frameon=False,
    )
    fig.add_artist(legend_segments)
    fig.legend(
        handles=system_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.86),
        ncol=2,
        fontsize=spec.legend_size,
        frameon=False,
    )

    fig.subplots_adjust(left=0.10, right=0.98, top=0.70, bottom=0.15)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    machines, series, unit = load_data(args.input)
    plot(
        machines=machines,
        series=series,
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
