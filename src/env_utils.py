"""Atari Breakout 训练 / 评估 env 工厂。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import gymnasium as gym
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecFrameStack

# 注册 ALE namespace；ale-py >= 0.8 自带 ROM
import ale_py  # noqa: F401

gym.register_envs(ale_py)


def make_train_envs(
    env_id: str,
    n_envs: int,
    seed: int = 0,
    frame_stack: int = 4,
    noop_max: int = 30,
    frame_skip: int = 4,
    screen_size: int = 84,
    terminal_on_life_loss: bool = True,
    clip_reward: bool = True,
    use_subproc: Optional[bool] = None,
) -> VecEnv:
    """构建训练用 VecEnv，含 SB3 标准 AtariWrapper 与 VecFrameStack(4)。

    AtariWrapper 默认包含: NoopReset / MaxAndSkip / EpisodicLife / FireReset / WarpFrame / ClipReward。
    """
    if use_subproc is None:
        use_subproc = n_envs > 1
    vec_cls = SubprocVecEnv if use_subproc else DummyVecEnv

    wrapper_kwargs = dict(
        noop_max=noop_max,
        frame_skip=frame_skip,
        screen_size=screen_size,
        terminal_on_life_loss=terminal_on_life_loss,
        clip_reward=clip_reward,
    )

    vec_env = make_atari_env(
        env_id,
        n_envs=n_envs,
        seed=seed,
        vec_env_cls=vec_cls,
        wrapper_kwargs=wrapper_kwargs,
    )
    vec_env = VecFrameStack(vec_env, n_stack=frame_stack)
    return vec_env


def make_eval_envs(
    env_id: str,
    seed: int = 0,
    frame_stack: int = 4,
    noop_max: int = 30,
    frame_skip: int = 4,
    screen_size: int = 84,
    n_envs: int = 1,
) -> VecEnv:
    """评估用 VecEnv：不裁剪 reward、不按 life-loss 截断（获取真实 episode 分数）。"""
    wrapper_kwargs = dict(
        noop_max=noop_max,
        frame_skip=frame_skip,
        screen_size=screen_size,
        terminal_on_life_loss=False,
        clip_reward=False,
    )
    vec_env = make_atari_env(
        env_id,
        n_envs=n_envs,
        seed=seed,
        vec_env_cls=DummyVecEnv,
        wrapper_kwargs=wrapper_kwargs,
    )
    vec_env = VecFrameStack(vec_env, n_stack=frame_stack)
    return vec_env


def make_render_env(
    env_id: str,
    seed: int = 0,
    frame_stack: int = 4,
    noop_max: int = 30,
    frame_skip: int = 4,
    screen_size: int = 84,
    render_mode: str = "human",
    video_dir: Optional[Path] = None,
    video_prefix: str = "eval_episode",
) -> VecEnv:
    """单环境，带 render_mode 的评估 env。

    - render_mode="human": 弹窗实时渲染
    - render_mode="rgb_array": 不弹窗，外层套 RecordVideo 录 mp4

    注意：env.render() 返回的是 raw RGB 帧（与 obs 处理无关），所以套 AtariWrapper
    不会影响渲染显示，只会改变 model 输入。
    """
    def _factory():
        env = gym.make(env_id, render_mode=render_mode)
        if render_mode == "rgb_array" and video_dir is not None:
            _vd = Path(video_dir)
            _vd.mkdir(parents=True, exist_ok=True)
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=str(_vd),
                episode_trigger=lambda ep_id: True,  # 录每一集
                name_prefix=video_prefix,
                disable_logger=True,
            )
        env = AtariWrapper(
            env,
            noop_max=noop_max,
            frame_skip=frame_skip,
            screen_size=screen_size,
            terminal_on_life_loss=False,
            clip_reward=False,
        )
        env.reset(seed=seed)
        return env

    vec_env = DummyVecEnv([_factory])
    vec_env = VecFrameStack(vec_env, n_stack=frame_stack)
    return vec_env
