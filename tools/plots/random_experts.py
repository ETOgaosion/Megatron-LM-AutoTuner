import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = next(
    parent for parent in Path(__file__).resolve().parents if (parent / "AGENTS.md").exists()
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plot_style import build_article_figure_spec, setup_matplotlib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw a random expert token histogram.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("outputs") / "plots" / "no_meaning" / "random_experts.png",
        help="Output image path.",
    )
    parser.add_argument(
        "--textwidth-ratio",
        type=float,
        choices=(0.6, 0.8, 1.0),
        default=1.0,
        help="Figure width as a fraction of LaTeX text width.",
    )
    parser.add_argument(
        "--latex-textwidth-in",
        type=float,
        default=6.3,
        help="LaTeX text width in inches used to derive figure size.",
    )
    parser.add_argument(
        "--font-size",
        type=float,
        default=10.0,
        help="Base font size in points.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Figure DPI.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used to generate the mock data.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    num_experts = 128
    expert_indices = np.arange(num_experts)
    token_amounts = rng.integers(200, 700, num_experts)

    spec = build_article_figure_spec(
        width_ratio=args.textwidth_ratio,
        aspect_ratio=10.0 / 6.0,
        font_size=args.font_size,
        textwidth_in=args.latex_textwidth_in,
    )
    setup_matplotlib(plt, spec.font_size)

    plt.figure(figsize=spec.figsize)
    plt.bar(expert_indices, token_amounts, color="steelblue")
    plt.xlabel("Expert Index")
    plt.ylabel("Token Amounts")
    plt.title("Token Distribution Across Experts")
    plt.xticks([i for i in range(0, num_experts, 8)])
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=args.dpi)
    plt.close()
    print(f"Saved figure to: {args.output}")


if __name__ == "__main__":
    main()
