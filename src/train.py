"""PPO 训练入口。

用法:
    # 完整训练（10M 步，约 6-12 小时 GPU）
    python src/train.py

    # 冒烟测试（极小步数，验证全链路）
    python src/train.py --single-iteration --n-envs 2 --n-steps 256 --eval-freq 512

    # 指定步数 + 实验名
    python src/train.py --total-timesteps 1000000 --exp-name ppo_breakout_short

    # 从已有实验恢复训练
    python src/train.py --resume-from results/ppo_breakout_1 --total-timesteps 10000000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, EvalCallback
from stable_baselines3.common.logger import configure as configure_sb3_logger
from stable_baselines3.common.utils import get_linear_fn, get_schedule_fn

# 允许 `python src/train.py` 从项目根直接运行（CLAUDE.md #1）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.callbacks import SaveLastCallback  # noqa: E402
from src.env_utils import make_eval_envs, make_train_envs  # noqa: E402
from src.utils import ResultsManager, load_yaml_config, merge_cli_into_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PPO on Atari Breakout (Stable-Baselines3)")
    # 高频参数（CLAUDE.md #17）
    p.add_argument("--config", type=str, default="configs/ppo_breakout.yaml")
    p.add_argument("--exp-name", type=str, default=None)
    p.add_argument("--total-timesteps", type=int, default=None)
    p.add_argument("--n-envs", type=int, default=None)
    p.add_argument("--n-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--clip-range", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default=None, choices=["auto", "cuda", "cpu"])
    p.add_argument("--eval-freq", type=int, default=None)
    p.add_argument("--n-eval-episodes", type=int, default=None)
    p.add_argument("--resume-from", type=str, default=None,
                   help="已有 results/{exp}_{N} 文件夹，恢复训练（沿用其 config）")
    p.add_argument("--single-iteration", action="store_true",
                   help="冒烟测试：只训练 1~2 个 PPO update")
    p.add_argument("--no-progress-bar", action="store_true")
    p.add_argument("--no-colab-detect", action="store_true",
                   help="禁用 Colab Drive 检测，强制使用本地 ./results")
    return p.parse_args()


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def make_lr_schedule(initial_lr: float, linear: bool):
    return get_linear_fn(initial_lr, 0.0, 1.0) if linear else get_schedule_fn(initial_lr)


def make_clip_schedule(initial_clip: float, linear: bool):
    return get_linear_fn(initial_clip, 0.0, 1.0) if linear else get_schedule_fn(initial_clip)


def build_or_load_model(
    cfg: Dict[str, Any],
    train_env,
    tensorboard_log: Path,
    device: torch.device,
    resume_from: Path | None,
) -> PPO:
    if resume_from is not None:
        last_path = resume_from / "checkpoints" / "last.zip"
        if not last_path.exists():
            raise FileNotFoundError(f"No last.zip in {last_path}")
        print(f"[train] Resuming from {last_path}")
        model = PPO.load(str(last_path), env=train_env, device=device,
                         tensorboard_log=str(tensorboard_log))
        return model

    model = PPO(
        policy=cfg["policy"],
        env=train_env,
        learning_rate=make_lr_schedule(float(cfg["learning_rate"]), bool(cfg.get("linear_schedule_lr", True))),
        n_steps=int(cfg["n_steps"]),
        batch_size=int(cfg["batch_size"]),
        n_epochs=int(cfg["n_epochs"]),
        gamma=float(cfg["gamma"]),
        gae_lambda=float(cfg["gae_lambda"]),
        clip_range=make_clip_schedule(float(cfg["clip_range"]), bool(cfg.get("linear_schedule_clip", True))),
        ent_coef=float(cfg["ent_coef"]),
        vf_coef=float(cfg["vf_coef"]),
        max_grad_norm=float(cfg["max_grad_norm"]),
        normalize_advantage=bool(cfg.get("normalize_advantage", True)),
        verbose=int(cfg.get("verbose", 1)),
        seed=int(cfg.get("seed", 42)),
        tensorboard_log=str(tensorboard_log),
        device=device,
    )
    return model


def main() -> None:
    args = parse_args()

    # 1) 加载 YAML 配置 + CLI 覆盖
    yaml_cfg = load_yaml_config(args.config)
    cli_overrides = {
        "exp_name": args.exp_name,
        "total_timesteps": args.total_timesteps,
        "n_envs": args.n_envs,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "clip_range": args.clip_range,
        "seed": args.seed,
        "device": args.device,
        "eval_freq": args.eval_freq,
        "n_eval_episodes": args.n_eval_episodes,
    }
    cfg = merge_cli_into_config(yaml_cfg, cli_overrides)

    # 2) 冒烟测试覆盖
    if args.single_iteration:
        cfg["total_timesteps"] = max(int(cfg.get("n_envs", 2)) * int(cfg.get("n_steps", 256)) * 2, 512)
        cfg["eval_freq"] = max(int(cfg["total_timesteps"]) // 2, 1)
        cfg["n_eval_episodes"] = 1
        print(f"[train] Single-iteration smoke test mode. total_timesteps={cfg['total_timesteps']}")

    # 3) 解析 / 创建实验目录
    if args.resume_from:
        rm = ResultsManager.from_existing(args.resume_from)
        # 恢复时 config 以原文件夹为准（避免 schedule 类型不一致）
        existing_cfg = rm.load_config()
        existing_cfg["total_timesteps"] = cfg["total_timesteps"]  # 允许扩展总步数
        cfg = existing_cfg
        is_resume = True
    else:
        rm = ResultsManager.create_new(
            cfg.get("exp_name", "ppo_breakout"),
            prefer_colab=not args.no_colab_detect,
        )
        rm.save_config(cfg)
        is_resume = False

    print(f"[train] Run dir: {rm.run_dir}")
    print(f"[train] Device: {cfg.get('device', 'auto')}, total_timesteps={cfg['total_timesteps']}")

    # 4) 构建环境
    train_env = make_train_envs(
        env_id=cfg["env_id"],
        n_envs=int(cfg["n_envs"]),
        seed=int(cfg.get("seed", 42)),
        frame_stack=int(cfg.get("frame_stack", 4)),
        noop_max=int(cfg.get("noop_max", 30)),
        frame_skip=int(cfg.get("frame_skip", 4)),
        screen_size=int(cfg.get("screen_size", 84)),
        terminal_on_life_loss=bool(cfg.get("terminal_on_life_loss", True)),
        clip_reward=bool(cfg.get("clip_reward", True)),
    )
    eval_env = make_eval_envs(
        env_id=cfg["env_id"],
        seed=int(cfg.get("seed", 42)) + 10000,
        frame_stack=int(cfg.get("frame_stack", 4)),
        noop_max=int(cfg.get("noop_max", 30)),
        frame_skip=int(cfg.get("frame_skip", 4)),
        screen_size=int(cfg.get("screen_size", 84)),
    )

    # 5) 模型
    device = resolve_device(cfg.get("device", "auto"))
    model = build_or_load_model(cfg, train_env, rm.tensorboard_dir, device,
                                resume_from=Path(args.resume_from) if args.resume_from else None)

    # 5.5) 配置 SB3 logger 写 progress.csv（含 train/* 指标，CLAUDE.md #3）
    sb3_logger = configure_sb3_logger(
        folder=str(rm.tensorboard_dir),
        format_strings=["stdout", "csv", "tensorboard"],
    )
    model.set_logger(sb3_logger)

    # 6) 回调
    eval_freq_per_env = max(int(cfg.get("eval_freq", 100_000)) // int(cfg["n_envs"]), 1)
    eval_cb = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=str(rm.checkpoints_dir),
        log_path=str(rm.run_dir),
        eval_freq=eval_freq_per_env,
        n_eval_episodes=int(cfg.get("n_eval_episodes", 5)),
        deterministic=False,  # Atari 通常 stochastic 评估更稳
        render=False,
        verbose=1,
    )
    save_last_cb = SaveLastCallback(
        last_model_path=rm.last_model_path,
        verbose=0,
    )
    callbacks = CallbackList([eval_cb, save_last_cb])

    # 7) 训练
    try:
        model.learn(
            total_timesteps=int(cfg["total_timesteps"]),
            callback=callbacks,
            log_interval=int(cfg.get("log_interval", 1)),
            tb_log_name="ppo",
            reset_num_timesteps=not is_resume,
            progress_bar=not args.no_progress_bar,
        )
    finally:
        # 即使中断也保存 last
        model.save(str(rm.last_model_path))
        # EvalCallback 会自动维护 best.zip
        # SB3 EvalCallback 默认存 best_model.zip，我们重命名为 best.zip
        bm = rm.checkpoints_dir / "best_model.zip"
        if bm.exists() and not rm.best_model_path.exists():
            bm.rename(rm.best_model_path)

    # 8) 更新 overall metrics
    last_eval_reward = float(eval_cb.last_mean_reward) if hasattr(eval_cb, "last_mean_reward") else None
    best_eval_reward = float(eval_cb.best_mean_reward) if hasattr(eval_cb, "best_mean_reward") else None
    metrics = {
        "total_timesteps_trained": int(model.num_timesteps),
        "last_eval_mean_reward": last_eval_reward,
        "best_eval_mean_reward": best_eval_reward,
    }
    rm.update_overall_metrics(cfg, metrics)
    print(f"[train] Done. last_eval={last_eval_reward}, best_eval={best_eval_reward}")
    print(f"[train] Artifacts saved to: {rm.run_dir}")


if __name__ == "__main__":
    main()
