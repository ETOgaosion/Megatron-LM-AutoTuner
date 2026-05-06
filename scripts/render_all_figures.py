#!/usr/bin/env python3
"""Render all repo figure scripts into a structured outputs directory."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "figures"


@dataclass(frozen=True)
class FigureJob:
    name: str
    script: Path
    width_ratio: float
    output_arg: str
    output_value: Path
    extra_args: tuple[str, ...] = ()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render all drawing/tools figures into outputs/."
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Base output directory for all rendered figures.",
    )
    parser.add_argument(
        "--font-size",
        type=float,
        default=10.0,
        help="Base font size in points for all article figures.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output DPI used for rendered figures.",
    )
    parser.add_argument(
        "--latex-textwidth-in",
        type=float,
        default=6.3,
        help="LaTeX text width in inches used to derive figure sizes.",
    )
    parser.add_argument(
        "--config-base-dir",
        type=Path,
        default=Path("/data/common/models"),
        help="Model config directory used by tools/generate_embed_mem_ratio.py.",
    )
    parser.add_argument(
        "--nodes-memory-input",
        type=Path,
        default=None,
        help="Optional runtime_baseline.json input for drawing/nodes_memory.py.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately if one figure render fails.",
    )
    return parser.parse_args()


def build_jobs(args: argparse.Namespace) -> tuple[list[FigureJob], list[str]]:
    output_dir = args.output_dir
    warnings: list[str] = []
    jobs: list[FigureJob] = [
        FigureJob(
            name="algo_timing",
            script=REPO_ROOT / "drawing" / "algo_timing" / "plot_algo_timing.py",
            width_ratio=0.8,
            output_arg="--output",
            output_value=output_dir / "algo_timing" / "algo_timing.png",
        ),
        FigureJob(
            name="breakdown",
            script=REPO_ROOT / "drawing" / "breakdown" / "plot_breakdown.py",
            width_ratio=1.0,
            output_arg="--output",
            output_value=output_dir / "breakdown" / "breakdown.png",
        ),
        FigureJob(
            name="comm_memory",
            script=REPO_ROOT / "drawing" / "comm_memory" / "plot_comm_memory.py",
            width_ratio=0.8,
            output_arg="--output",
            output_value=output_dir / "comm_memory" / "comm_memory.png",
        ),
        FigureJob(
            name="cp_overlap_effect",
            script=REPO_ROOT / "drawing" / "cp_overlap_effect" / "plot_cp_overlap_effect.py",
            width_ratio=0.8,
            output_arg="--output",
            output_value=output_dir / "cp_overlap_effect" / "cp_overlap_effect.png",
        ),
        FigureJob(
            name="cpu_gpu_embedding",
            script=REPO_ROOT / "drawing" / "cpu_gpu_embedding" / "plot_cpu_gpu_embedding.py",
            width_ratio=0.8,
            output_arg="--output",
            output_value=output_dir / "cpu_gpu_embedding" / "cpu_gpu_embedding.png",
        ),
        FigureJob(
            name="module_queue_vs_prev",
            script=REPO_ROOT / "drawing" / "module_queue_vs_prev" / "plot_module_queue_vs_prev.py",
            width_ratio=0.8,
            output_arg="--output",
            output_value=output_dir / "module_queue_vs_prev" / "module_queue_vs_prev.png",
        ),
        FigureJob(
            name="offload_overhead",
            script=REPO_ROOT / "drawing" / "offload_overhead" / "plot_offload_overhead.py",
            width_ratio=0.6,
            output_arg="--output",
            output_value=output_dir / "offload_overhead" / "offload_overhead.png",
        ),
        FigureJob(
            name="overall_perf",
            script=REPO_ROOT / "drawing" / "overall_perf" / "plot_overall_perf.py",
            width_ratio=1.0,
            output_arg="--output-dir",
            output_value=output_dir / "overall_perf",
        ),
        FigureJob(
            name="pp_activation",
            script=REPO_ROOT / "drawing" / "pp_activation" / "plot_pp_activation.py",
            width_ratio=0.8,
            output_arg="--output",
            output_value=output_dir / "pp_activation" / "pp_activation.png",
        ),
        FigureJob(
            name="recompute",
            script=REPO_ROOT / "drawing" / "recompute" / "plot_recompute.py",
            width_ratio=0.8,
            output_arg="--output-dir",
            output_value=output_dir / "recompute",
        ),
        FigureJob(
            name="schedule_timing",
            script=REPO_ROOT / "drawing" / "schedule_timing" / "plot_schedule_timing.py",
            width_ratio=1.0,
            output_arg="--output",
            output_value=output_dir / "schedule_timing" / "schedule_timing.png",
        ),
        FigureJob(
            name="simulator_correctness",
            script=REPO_ROOT
            / "drawing"
            / "simulator_correctness"
            / "plot_simulator_correctness.py",
            width_ratio=1.0,
            output_arg="--output",
            output_value=output_dir / "simulator_correctness" / "simulator_vs_real.png",
        ),
        FigureJob(
            name="tp_overlap_effect",
            script=REPO_ROOT / "drawing" / "tp_overlap_effect" / "plot_tp_overlap_effect.py",
            width_ratio=0.8,
            output_arg="--output",
            output_value=output_dir / "tp_overlap_effect" / "tp_overlap_effect.png",
        ),
        FigureJob(
            name="embed_mem_ratio",
            script=REPO_ROOT / "tools" / "generate_embed_mem_ratio.py",
            width_ratio=1.0,
            output_arg="--output-dir",
            output_value=output_dir / "embed_mem_ratio",
            extra_args=("--config-base-dir", str(args.config_base_dir)),
        ),
        FigureJob(
            name="random_experts",
            script=REPO_ROOT / "tools" / "plots" / "random_experts.py",
            width_ratio=1.0,
            output_arg="--output",
            output_value=output_dir / "random_experts" / "random_experts.png",
        ),
    ]

    if args.nodes_memory_input is not None:
        jobs.append(
            FigureJob(
                name="nodes_memory",
                script=REPO_ROOT / "drawing" / "nodes_memory.py",
                width_ratio=1.0,
                output_arg="--output-dir",
                output_value=output_dir / "nodes_memory",
                extra_args=("--input", str(args.nodes_memory_input)),
            )
        )
    else:
        warnings.append(
            "Skipping nodes_memory because --nodes-memory-input was not provided."
        )

    if not args.config_base_dir.exists():
        warnings.append(
            f"Skipping embed_mem_ratio because config dir does not exist: {args.config_base_dir}"
        )
        jobs = [job for job in jobs if job.name != "embed_mem_ratio"]

    return jobs, warnings


def build_command(job: FigureJob, args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        str(job.script),
        job.output_arg,
        str(job.output_value),
        "--textwidth-ratio",
        str(job.width_ratio),
        "--font-size",
        str(args.font_size),
        "--dpi",
        str(args.dpi),
        "--latex-textwidth-in",
        str(args.latex_textwidth_in),
        *job.extra_args,
    ]


def run_job(job: FigureJob, args: argparse.Namespace) -> int:
    command = build_command(job, args)
    print(f"[render] {job.name}")
    print("  " + " ".join(command))
    if args.dry_run:
        return 0

    env = os.environ.copy()
    current_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(REPO_ROOT)
        if not current_pythonpath
        else f"{REPO_ROOT}{os.pathsep}{current_pythonpath}"
    )
    completed = subprocess.run(command, cwd=REPO_ROOT, env=env)
    return completed.returncode


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs, warnings = build_jobs(args)

    for warning in warnings:
        print(f"[warn] {warning}")

    failures: list[str] = []
    for job in jobs:
        exit_code = run_job(job, args)
        if exit_code != 0:
            failures.append(f"{job.name} (exit={exit_code})")
            if args.fail_fast:
                break

    if failures:
        print("[summary] failed jobs:")
        for item in failures:
            print(f"  - {item}")
        raise SystemExit(1)

    print(f"[summary] rendered {len(jobs)} figure jobs into: {args.output_dir}")


if __name__ == "__main__":
    main()
