"""自定义回调：每次 PPO update 后保存 last.zip。

详细的训练指标由 SB3 内置 logger 写入 progress.csv（在 train.py 中配置），
本回调只负责满足 CLAUDE.md #3 "每 epoch 立即保存 last 权重" 的要求。
"""
from __future__ import annotations

from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback


class SaveLastCallback(BaseCallback):
    """每次 rollout 结束后覆盖式保存 `last.zip`，便于训练中断后恢复。"""

    def __init__(
        self,
        last_model_path: str | Path,
        verbose: int = 0,
    ):
        super().__init__(verbose=verbose)
        self.last_model_path = Path(last_model_path)
        self._iteration = 0

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        self._iteration += 1
        self.model.save(str(self.last_model_path))
        if self.verbose >= 1:
            print(f"[SaveLast] saved last.zip @ step {self.num_timesteps}, iter {self._iteration}")
