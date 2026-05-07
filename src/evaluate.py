"""评估 + 演示脚本。

支持三种渲染模式：
- none:        纯指标评估，写 eval_results.csv
- rgb_array:   不弹窗，录制 mp4 到 results/{run}/videos/
- human:       弹窗实时渲染（本地观看 Agent 玩游戏）

用法:
    # 评估 best 权重 + 录视频
    python src/evaluate.py --run-dir results/ppo_breakout_1 --checkpoint best --n-episodes 10 --render-mode rgb_array

    # 实时窗口观看
    python src/evaluate.py --run-dir results/ppo_breakout_1 --checkpoint best --n-episodes 3 --render-mode human

    # 仅指标
    python src/evaluate.py --run-dir results/ppo_breakout_1 --n-episodes 20 --render-mode none
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.env_utils import make_eval_envs, make_render_env  # noqa: E402
from src.utils import ResultsManager  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate / demo a trained PPO Breakout agent")
    p.add_argument("--run-dir", type=str, required=True,
                   help="results/{exp_name}_{N} 文件夹路径")
    p.add_argument("--checkpoint", type=str, default="best", choices=["best", "last"])
    p.add_argument("--n-episodes", type=int, default=10)
    p.add_argument("--render-mode", type=str, default="none",
                   choices=["none", "human", "rgb_array"])
    p.add_argument("--deterministic", action="store_true",
                   help="actor 用 argmax；默认 stochastic 采样（Atari 评估更稳）")
    p.add_argument("--seed", type=int, default=12345)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    rm = ResultsManager.from_existing(args.run_dir)
    cfg = rm.load_config()
    if not cfg:
        raise RuntimeError(f"config.yaml not found in {rm.run_dir}, cannot determine env_id")

    ckpt_path = rm.best_model_path if args.checkpoint == "best" else rm.last_model_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    print(f"[eval] Loading {ckpt_path}")

    # 构建环境（render_mode 决定行为）
    if args.render_mode == "none":
        env = make_eval_envs(
            env_id=cfg["env_id"],
            seed=args.seed,
            frame_stack=int(cfg.get("frame_stack", 4)),
            noop_max=int(cfg.get("noop_max", 30)),
            frame_skip=int(cfg.get("frame_skip", 4)),
            screen_size=int(cfg.get("screen_size", 84)),
            n_envs=1,
        )
    else:
        env = make_render_env(
            env_id=cfg["env_id"],
            seed=args.seed,
            frame_stack=int(cfg.get("frame_stack", 4)),
            noop_max=int(cfg.get("noop_max", 30)),
            frame_skip=int(cfg.get("frame_skip", 4)),
            screen_size=int(cfg.get("screen_size", 84)),
            render_mode=args.render_mode,
            video_dir=rm.videos_dir if args.render_mode == "rgb_array" else None,
            video_prefix=f"eval_{args.checkpoint}",
        )

    model = PPO.load(str(ckpt_path), device="auto")

    # 评估循环：依赖 VecEnv 的 auto-reset（done 时自动重置，下一 step 返回新 obs）。
    # 不要在外层手动 reset，否则 RecordVideo 会多录一集。
    rewards, lengths = [], []
    obs = env.reset()
    pbar = tqdm(total=args.n_episodes, desc="Evaluating")
    ep_reward, ep_length = 0.0, 0
    while len(rewards) < args.n_episodes:
        action, _ = model.predict(obs, deterministic=args.deterministic)
        obs, reward, dones, infos = env.step(action)
        ep_reward += float(reward[0])
        ep_length += 1
        if args.render_mode == "human":
            env.render()
        if bool(dones[0]):
            rewards.append(ep_reward)
            lengths.append(ep_length)
            pbar.update(1)
            ep_reward, ep_length = 0.0, 0
    pbar.close()
    env.close()

    rewards_arr = np.asarray(rewards, dtype=np.float64)
    lengths_arr = np.asarray(lengths, dtype=np.int64)
    print(f"[eval] episodes={args.n_episodes}, "
          f"reward mean={rewards_arr.mean():.2f} ± {rewards_arr.std():.2f}, "
          f"min={rewards_arr.min():.2f}, max={rewards_arr.max():.2f}, "
          f"length mean={lengths_arr.mean():.1f}")

    # 写 eval_results.csv（追加）
    write_header = not rm.eval_results_path.exists()
    with rm.eval_results_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["checkpoint", "episode", "reward", "length", "deterministic", "render_mode"])
        for i, (r, l) in enumerate(zip(rewards, lengths)):
            writer.writerow([args.checkpoint, i, r, l, args.deterministic, args.render_mode])

    # 更新 overall_metrics
    rm.update_overall_metrics(
        cfg,
        {
            "eval_checkpoint": args.checkpoint,
            "eval_n_episodes": args.n_episodes,
            "eval_reward_mean": float(rewards_arr.mean()),
            "eval_reward_std": float(rewards_arr.std()),
            "eval_length_mean": float(lengths_arr.mean()),
        },
    )
    if args.render_mode == "rgb_array":
        print(f"[eval] Videos saved to: {rm.videos_dir}")


if __name__ == "__main__":
    main()
