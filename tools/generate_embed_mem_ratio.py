import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = next(
    parent for parent in Path(__file__).resolve().parents if (parent / "AGENTS.md").exists()
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plot_style import add_article_figure_args, build_article_figure_spec, setup_matplotlib

MODELS = [
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-7B",
    "Qwen/Qwen2.5-72B",
    "Qwen/Qwen3-0.6B-Base",
    "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen3-4B-Base",
    "Qwen/Qwen3-8B-Base",
    "Qwen/Qwen3-14B-Base",
    "Qwen/Qwen3-30B-A3B-Base",
    "Qwen/Qwen3-235B-A22B",
    "deepseek-ai/DeepSeek-V3-Base",
]
FIGURE_ASPECT_RATIO = 14.0 / 16.0


def get_args():
    parser = argparse.ArgumentParser(
        description="Generate embedding memory ratio configuration file."
    )
    parser.add_argument(
        "--config-base-dir",
        type=str,
        help="Directory containing model configuration files.",
        default="/data/common/models",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Path to the output configuration file.",
        default="outputs/tools/embed",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Figure DPI.",
    )
    add_article_figure_args(parser, default_width_ratio=1.0)
    return parser.parse_args()


def validate_args(args):

    if not os.path.exists(args.config_base_dir):
        raise ValueError(
            f"Config base directory {args.config_base_dir} does not exist."
        )
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)

    return args


def get_model_embed_info(model_name: str, config_base_dir: str):
    config_path = os.path.join(config_base_dir, model_name, "config.json")
    if not os.path.exists(config_path):
        raise ValueError(f"Config file {config_path} does not exist.")

    with open(config_path, "r") as f:
        config = json.load(f)

    num_layers = config.get("num_hidden_layers", 1)

    vocab_size = config.get("vocab_size", None)
    hidden_size = config.get("hidden_size", None)
    num_attention_heads = config.get("num_attention_heads", 1)
    num_query_groups = config.get("num_key_value_heads", num_attention_heads)
    kv_channels = config.get("head_dim", hidden_size // num_attention_heads)
    query_proj_size = kv_channels * num_attention_heads
    kv_proj_size = kv_channels * num_query_groups
    ffn_hidden_size = config.get("intermediate_size", 4 * hidden_size)
    moe_ffn_hidden_size = config.get("moe_intermediate_size", ffn_hidden_size)
    num_experts = config.get("num_experts", config.get("n_routed_experts", 1))

    seqlen = 2048  # Assuming a default sequence length

    embedding_weights = (vocab_size * hidden_size) * 2 / (2**30)
    transformer_layer_weights = (
        (
            hidden_size * (query_proj_size + 2 * kv_proj_size)
            + hidden_size * query_proj_size
            + 3 * hidden_size * moe_ffn_hidden_size * num_experts
        )
        * 2
        / (2**30)
    )
    return {
        "model_name": model_name,
        "num_layers": num_layers,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_attention_heads": num_attention_heads,
        "num_query_groups": num_query_groups,
        "kv_channels": kv_channels,
        "query_proj_size": query_proj_size,
        "kv_proj_size": kv_proj_size,
        "ffn_hidden_size": ffn_hidden_size,
        "num_experts": num_experts,
        "embedding_weights": embedding_weights,
        "transformer_layer_weights": transformer_layer_weights,
    }


def plot_and_export_embed_info(
    config_base_dir,
    output_dir,
    *,
    font_size: float,
    dpi: int,
    textwidth_ratio: float,
    latex_textwidth_in: float,
):
    spec = build_article_figure_spec(
        width_ratio=textwidth_ratio,
        aspect_ratio=FIGURE_ASPECT_RATIO,
        font_size=font_size,
        textwidth_in=latex_textwidth_in,
    )
    setup_matplotlib(plt, spec.font_size)

    total_embedding_weights = []
    total_transformer_layer_weights = []
    total_configs = []
    for model in MODELS:
        print(f"Handling {model}")
        results = get_model_embed_info(model, config_base_dir)
        total_configs.append(results)
        total_embedding_weights.append(results["embedding_weights"])
        total_transformer_layer_weights.append(results["transformer_layer_weights"])

    # Create figure and axis
    fig, axes = plt.subplots(2, 1, figsize=spec.figsize)

    # Extract model names (short version)
    model_names = [model.split("/")[-1] for model in MODELS]

    # Set up bar positions
    x = np.arange(len(model_names))
    width = 0.6

    # Create stacked bar chart
    bars1 = axes[0].bar(x, total_embedding_weights, width, label="嵌入层权重")
    bars2 = axes[0].bar(
        x,
        total_transformer_layer_weights,
        width,
        bottom=total_embedding_weights,
        label="Transformer 层权重",
    )

    # Customize the plot
    axes[0].set_xlabel("模型", fontsize=spec.label_size)
    axes[0].set_ylabel("权重 (GB)", fontsize=spec.label_size)
    title_0 = axes[0].set_title(
        "不同模型的嵌入层权重与 Transformer 层权重对比",
        pad=14,
    )
    title_0.set_fontsize(spec.title_size)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names, rotation=45, ha="right", fontsize=spec.tick_size)
    axes[0].legend(fontsize=spec.legend_size)
    axes[0].tick_params(axis="y", labelsize=spec.tick_size)
    axes[0].grid(axis="y", alpha=0.3)

    # Create stacked bar chart
    ratio = [
        x / (x + y)
        for x, y in zip(total_embedding_weights, total_transformer_layer_weights)
    ]
    bars1 = axes[1].bar(x, ratio, width, label="嵌入层权重占比")
    axes[1].hlines(1, -1, len(x) + 1, colors="black", linestyles="dashed")

    # Customize the plot
    axes[1].set_xlabel("模型", fontsize=spec.label_size)
    axes[1].set_ylabel("占比", fontsize=spec.label_size)
    title_1 = axes[1].set_title(
        "不同模型的嵌入层权重与模型总权重占比",
        pad=14,
    )
    title_1.set_fontsize(spec.title_size)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_names, rotation=45, ha="right", fontsize=spec.tick_size)
    axes[1].legend(fontsize=spec.legend_size)
    axes[1].tick_params(axis="y", labelsize=spec.tick_size)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].set_xlim(-1, len(x))

    # Adjust layout to prevent label cutoff
    plt.tight_layout()

    # Save the figure
    output_path = os.path.join(output_dir, "embed_mem_ratio.png")
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    print(f"Figure saved to {output_path}")

    # Also save the data as JSON
    data = {
        "models": MODELS,
        "embedding_weights (GB)": total_embedding_weights,
        "transformer_layer_weights (GB)": total_transformer_layer_weights,
    }
    json_path = os.path.join(output_dir, "embed_mem_ratio.json")
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
    config_path = os.path.join(output_dir, "configs.json")
    with open(config_path, "w") as f:
        json.dump(total_configs, f, indent=2)
    print(f"Data saved to {json_path}")


args = get_args()
args = validate_args(args)
plot_and_export_embed_info(
    args.config_base_dir,
    args.output_dir,
    font_size=args.font_size,
    dpi=args.dpi,
    textwidth_ratio=args.textwidth_ratio,
    latex_textwidth_in=args.latex_textwidth_in,
)
