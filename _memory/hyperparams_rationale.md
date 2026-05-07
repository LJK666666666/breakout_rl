# PPO Breakout 超参选择理由

## 来源
全部沿用 [Stable-Baselines3 RL Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) 在 `BreakoutNoFrameskip-v4` / `ALE/Breakout-v5` 上的标准 PPO 配置。这套配置已在多个 Atari 游戏上反复验证。

## 完整配置（`configs/ppo_breakout.yaml`）

```yaml
# 环境
env_id: ALE/Breakout-v5
frame_stack: 4
clip_reward: true
terminal_on_life_loss: true
noop_max: 30
frame_skip: 4
screen_size: 84

# PPO 系数
policy: CnnPolicy
n_envs: 8
n_steps: 128
batch_size: 256
n_epochs: 4
learning_rate: 2.5e-4
clip_range: 0.1
ent_coef: 0.01
vf_coef: 0.5
max_grad_norm: 0.5
gae_lambda: 0.95
gamma: 0.99
linear_schedule_lr: true
linear_schedule_clip: true

# 训练
total_timesteps: 10000000
eval_freq: 100000
n_eval_episodes: 5
```

## 各参数说明

### 环境包装器
| 参数 | 值 | 说明 |
|---|---|---|
| `frame_stack` | 4 | 标准 Atari 输入：堆 4 帧捕捉运动 |
| `clip_reward` | true (训练) | 把 reward 裁到 {-1, 0, 1}，让信号在不同游戏间统一 |
| `terminal_on_life_loss` | true (训练) | 每丢一条命视为 episode 结束，提升信号密度 |
| `noop_max` | 30 | 每集起始随机 0-30 帧 NOOP，破除确定性起始 |
| `frame_skip` | 4 | 每 4 帧选一次动作（取最近 2 帧 max 防闪烁） |
| `screen_size` | 84 | DeepMind 论文标准尺寸，灰度化后 84×84 |

> **评估时**关闭 `clip_reward` 和 `terminal_on_life_loss`，以获得真实 episode 分数。

### PPO 核心系数
| 参数 | 值 | 说明 |
|---|---|---|
| `n_envs` | 8 | 8 路并行采样，每次 rollout 收集 `8×128=1024` 个 transition |
| `n_steps` | 128 | 每个 env 跑 128 步触发一次 PPO update |
| `batch_size` | 256 | 把 1024 个 transition 切成 4 个 mini-batch |
| `n_epochs` | 4 | 每个 rollout 上做 4 个 epoch 的优化 |
| `learning_rate` | 2.5e-4 | 标准 Adam lr，配合 linear schedule 衰减到 0 |
| `clip_range` | 0.1 | PPO 比率裁剪范围（Atari 经验值，比 MuJoCo 的 0.2 更保守） |
| `ent_coef` | 0.01 | 熵正则鼓励探索 |
| `vf_coef` | 0.5 | value loss 系数 |
| `max_grad_norm` | 0.5 | 全局梯度裁剪 |
| `gae_lambda` | 0.95 | GAE 平滑系数 |
| `gamma` | 0.99 | 折扣因子 |

### 学习率/clip 线性衰减
设 `linear_schedule_lr: true` 与 `linear_schedule_clip: true` 是 RL Zoo 的默认。两者都从初始值线性衰减到 0：
- 训练前期高 lr 快速学习
- 训练后期低 lr 微调避免发散

> SB3 通过 `_current_progress_remaining` 跟踪进度；恢复训练时会自动延续，无需手工干预。

## 训练步数与性能预期

| 总步数 | 预期 mean_reward | 训练时间（GTX 3060 等中端 GPU） |
|---|---|---|
| 100K | 1-3（基本随机） | < 5 分钟 |
| 1M | 5-15（学会击球） | 30-60 分钟 |
| 10M | 80-150（可玩水平） | 6-12 小时 |
| 25-50M | 300+（强水平） | 1-2 天 |

> Breakout 学习曲线非线性：前 5M 比较慢，5-15M 之间会有明显跃升（学会"挖洞"策略）。

## 调优建议（按重要性排序）

1. **加 `n_envs`**：从 8 提到 16/32 通常加速明显（如果 CPU 核心多）。
2. **降 `learning_rate`**：训练后期发散时改成 1e-4 或 5e-5。
3. **加 `n_steps`**：128 → 256，rollout 更长，更新更稳。需相应调 `batch_size`。
4. **关 `clip_reward`** 不可取（除非用 PopArt / r2d2 类技巧，不在本项目范围内）。
5. **`policy_kwargs={'features_extractor_class': NatureCNN}` 已是默认**，一般不动。

## 与 DQN 配置的对比（仅供参考，本项目用 PPO）

| 维度 | PPO | DQN |
|---|---|---|
| 经验回放 | 无（on-policy） | 100 万规模 replay buffer |
| 采样 | 多并行 env | 单 env + buffer 采样 |
| 总步数 | 10M 可玩 | 10M 可玩，50M 强 |
| 调参敏感度 | 中（lr、clip） | 高（target update、epsilon decay） |
| GPU 利用率 | 中（CPU 瓶颈明显） | 高（buffer 反复采样） |
