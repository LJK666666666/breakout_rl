"""可视化训练结果：生成 4 张英文无 title 的 PNG 图表。

读取 configs/visualize.yaml 中 experiment_dir 指定的实验文件夹，
从 train_logs.csv 与 eval_results.csv 中读数。

用法:
    python src/plot_results.py
    python src/plot_results.py --config configs/visualize.yaml
    python src/plot_results.py --run-dir results/ppo_breakout_3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import detect_results_root, load_yaml_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/visualize.yaml")
    p.add_argument("--run-dir", type=str, default=None,
                   help="直接指定实验文件夹路径（覆盖 config 中的 experiment_dir）")
    return p.parse_args()


def smooth(series: pd.Series, window: int) -> pd.Series:
    if window <= 1:
        return series
    return series.rolling(window=window, min_periods=1).mean()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    figsize = tuple(cfg.get("figure_size", [10, 6]))
    dpi = int(cfg.get("dpi", 150))
    smooth_window = int(cfg.get("smooth_window", 10))

    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        run_dir = detect_results_root() / cfg["experiment_dir"]

    if not run_dir.exists():
        raise FileNotFoundError(f"Run dir not found: {run_dir}")

    plots_dir = run_dir / cfg.get("plots_subdir", "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 优先读取 SB3 自动生成的 progress.csv（详细 train/* 指标）；
    # 找不到时回退到老版本 train_logs.csv。
    progress_csv = run_dir / "tensorboard" / "progress.csv"
    legacy_csv = run_dir / "train_logs.csv"
    eval_csv = run_dir / "eval_results.csv"

    train_csv = progress_csv if progress_csv.exists() else legacy_csv

    # SB3 progress.csv 与老 train_logs.csv 的列名映射
    column_map = {
        "timesteps": ["time/total_timesteps", "timesteps"],
        "ep_rew_mean": ["rollout/ep_rew_mean", "ep_rew_mean"],
        "ep_len_mean": ["rollout/ep_len_mean", "ep_len_mean"],
        "loss": ["train/loss", "loss"],
        "policy_loss": ["train/policy_gradient_loss", "policy_gradient_loss"],
        "value_loss": ["train/value_loss", "value_loss"],
        "entropy_loss": ["train/entropy_loss", "entropy_loss"],
        "learning_rate": ["train/learning_rate", "learning_rate"],
    }

    def first_existing(df_cols, candidates):
        for c in candidates:
            if c in df_cols:
                return c
        return None

    # ---- Train logs 图表 ----
    if train_csv.exists():
        df = pd.read_csv(train_csv)
        if len(df) > 0:
            ts_col = first_existing(df.columns, column_map["timesteps"])
            if ts_col is None:
                print(f"[plot] WARN: no timesteps column found in {train_csv}")
                ts_col = df.columns[0]

            # Reward (rolling mean) over timesteps —— 英文且无 title (CLAUDE.md #4)
            rew_col = first_existing(df.columns, column_map["ep_rew_mean"])
            if rew_col and df[rew_col].notna().any():
                fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
                ax.plot(df[ts_col], df[rew_col], alpha=0.3, label="Raw")
                ax.plot(df[ts_col], smooth(df[rew_col], smooth_window),
                        label=f"Smoothed (w={smooth_window})")
                ax.set_xlabel("Timesteps")
                ax.set_ylabel("Episode Reward Mean")
                ax.legend()
                ax.grid(True, alpha=0.3)
                fig.tight_layout()
                fig.savefig(plots_dir / "reward_curve.png")
                plt.close(fig)

            # Loss curves
            loss_cols = [
                (first_existing(df.columns, column_map["loss"]), "Total Loss"),
                (first_existing(df.columns, column_map["policy_loss"]), "Policy Loss"),
                (first_existing(df.columns, column_map["value_loss"]), "Value Loss"),
                (first_existing(df.columns, column_map["entropy_loss"]), "Entropy Loss"),
            ]
            if any(c and df[c].notna().any() for c, _ in loss_cols):
                fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
                for col, label in loss_cols:
                    if col and df[col].notna().any():
                        ax.plot(df[ts_col], smooth(df[col], smooth_window), label=label)
                ax.set_xlabel("Timesteps")
                ax.set_ylabel("Loss Value")
                ax.legend()
                ax.grid(True, alpha=0.3)
                fig.tight_layout()
                fig.savefig(plots_dir / "loss_curve.png")
                plt.close(fig)

            # Learning rate
            lr_col = first_existing(df.columns, column_map["learning_rate"])
            if lr_col and df[lr_col].notna().any():
                fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
                ax.plot(df[ts_col], df[lr_col])
                ax.set_xlabel("Timesteps")
                ax.set_ylabel("Learning Rate")
                ax.grid(True, alpha=0.3)
                fig.tight_layout()
                fig.savefig(plots_dir / "lr_schedule.png")
                plt.close(fig)

            # Episode length
            len_col = first_existing(df.columns, column_map["ep_len_mean"])
            if len_col and df[len_col].notna().any():
                fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
                ax.plot(df[ts_col], df[len_col], alpha=0.3, label="Raw")
                ax.plot(df[ts_col], smooth(df[len_col], smooth_window),
                        label=f"Smoothed (w={smooth_window})")
                ax.set_xlabel("Timesteps")
                ax.set_ylabel("Episode Length Mean")
                ax.legend()
                ax.grid(True, alpha=0.3)
                fig.tight_layout()
                fig.savefig(plots_dir / "episode_length.png")
                plt.close(fig)
        print(f"[plot] {train_csv.name} -> {len(df)} rows -> plots saved to {plots_dir}")
    else:
        print(f"[plot] No train log csv found ({progress_csv} or {legacy_csv})")

    # ---- Eval results 图表 ----
    if eval_csv.exists():
        df_eval = pd.read_csv(eval_csv)
        if len(df_eval) > 0:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
            for ckpt, sub in df_eval.groupby("checkpoint"):
                ax.scatter(sub["episode"], sub["reward"], label=f"{ckpt}", alpha=0.7)
            ax.set_xlabel("Evaluation Episode")
            ax.set_ylabel("Episode Reward")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(plots_dir / "eval_rewards.png")
            plt.close(fig)
            print(f"[plot] eval_results.csv -> {len(df_eval)} rows -> eval_rewards.png saved")

    print(f"[plot] Done. Plots dir: {plots_dir}")


if __name__ == "__main__":
    main()
