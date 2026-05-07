# 项目架构

## 整体目录结构

```
breakout_rl/
├── CLAUDE.md                   # 项目级指令（21 条规则）
├── chat_history.md             # 对话历史
├── requirements.txt            # 依赖（pin 在 SB3 2.3+ / Gymnasium 0.29+）
├── configs/
│   ├── ppo_breakout.yaml       # 低频调整：环境包装器参数 + PPO 系数 + 调度策略
│   └── visualize.yaml          # 可视化目标：experiment_dir + 图表参数
├── src/
│   ├── __init__.py
│   ├── utils.py                # ResultsManager + Colab 检测 + 全局指标
│   ├── env_utils.py            # 训练/评估/渲染 env 工厂
│   ├── callbacks.py            # SaveLastAndLogCallback
│   ├── train.py                # 训练入口
│   ├── evaluate.py             # 评估 + 录制 + 实时渲染
│   └── plot_results.py         # 可视化脚本
├── results/
│   ├── overall_config_metrics.csv|.json   # 全局实验指标台账
│   └── {exp_name}_{N}/         # 单次实验文件夹（自增编号）
│       ├── config.yaml         # 当次完整配置快照
│       ├── checkpoints/{best,last}.zip
│       ├── tensorboard/        # SB3 TB 日志 + progress.csv（SB3 自动生成的指标 CSV）
│       ├── evaluations.npz     # SB3 EvalCallback 自动写
│       ├── eval_results.csv    # evaluate.py 写的每集评估结果
│       ├── plots/*.png         # 英文无 title 图表
│       └── videos/*.mp4
├── _memory/                    # 全局工作记忆（本目录）
└── GUIDE/                      # markdown 解释文件（按需）
```

## 模块职责

### `src/utils.py`
- `detect_results_root(prefer_colab=True)`：返回 results 根目录，自动识别 Colab Drive。
- `next_run_dir(root, exp_name)`：扫描 `{exp_name}_{N}` 取最大 N，新建 `_{N+1}`。
- `ResultsManager`：单次实验的目录管理 + config 存取 + `update_overall_metrics`。

### `src/env_utils.py`
- `make_train_envs`：训练用 VecEnv（SubprocVecEnv + AtariWrapper + VecFrameStack(4)）。
- `make_eval_envs`：评估用单环境 VecEnv，关闭 `clip_reward` 和 `terminal_on_life_loss`。
- `make_render_env`：单环境 + `render_mode` (human/rgb_array) + 可选 RecordVideo。

### `src/callbacks.py`
- `SaveLastCallback`：在 `_on_rollout_end` 时保存 `last.zip`（每次 PPO update 后）。
- 详细的训练指标由 SB3 内置 logger 写入 `tensorboard/progress.csv`（在 `train.py` 中通过 `configure_sb3_logger(format_strings=["stdout", "csv", "tensorboard"])` 配置）。
- 与 SB3 内置 `EvalCallback`（自动保存 `best_model.zip`）配合使用，覆盖"每 update 保存 best/last"的需求。

### `src/train.py`
- 加载 YAML → CLI 覆盖 → 构建 env / 模型 → 注册回调 → `model.learn(progress_bar=True)`。
- 支持 `--resume-from`（从 `last.zip` 加载继续训练，沿用原 config）。
- 支持 `--single-iteration` 冒烟测试模式（只训练几个 update，验证全链路）。
- 训练结束 / 异常退出时统一保存 last.zip 并把 `best_model.zip` 重命名为 `best.zip`。

### `src/evaluate.py`
- 加载 best/last 权重 → 构建 env（按 render_mode 选择工厂） → 运行 N 集 → 写 `eval_results.csv` + 更新 overall_metrics。

### `src/plot_results.py`
- 读取 `configs/visualize.yaml` 指定的实验文件夹。
- 生成 `reward_curve / loss_curve / lr_schedule / episode_length / eval_rewards` 5 张 PNG。
- 全英文，无 title（CLAUDE.md #4）。

## 数据流

```
configs/ppo_breakout.yaml ──┐
                            ├─→ train.py ─→ ResultsManager ─→ results/{exp}_{N}/
CLI args ───────────────────┘                                 ├── checkpoints/
                                                              ├── tensorboard/progress.csv  ←── SB3 内置 logger (CSV format)
                                                              ├── tensorboard/events.*       ←── SB3 内置 TB writer
                                                              ├── eval_results.csv ←── EvalCallback (best) + evaluate.py
                                                              ├── plots/ ←── plot_results.py (读 progress.csv)
                                                              └── videos/ ←── evaluate.py (--render-mode rgb_array)

results/{exp}_{N}/ ─→ overall_config_metrics.{csv,json}  ←── ResultsManager.update_overall_metrics
                       (台账，每次实验追加/更新)
```

## 关键设计权衡

| 议题 | 选择 | 替代方案 | 理由 |
|---|---|---|---|
| 算法 | PPO | DQN, Rainbow | wall-clock 快，主流，SB3 实现最成熟 |
| Vec 后端 | SubprocVecEnv (n_envs>1) | DummyVecEnv | Atari 瓶颈在 CPU，多进程能 ~5x 加速 |
| 评估 env wrapper | 关闭 clip_reward / terminal_on_life_loss | 训练时一致 | 评估需要真实 episode 分数 |
| best 模型管理 | SB3 EvalCallback 自动 | 自己写 | 已被广泛验证，不重复造轮子 |
| last 模型管理 | 自定义 SaveLastCallback | SB3 CheckpointCallback | 后者按步数固定保存，不能保证"每次 update 后" |
| 训练指标 CSV | SB3 内置 logger (progress.csv) | 自定义 callback 写 CSV | EvalCallback 会清空 logger.name_to_value 导致 callback 读不到 train/* |
| batch_size 自动 | 不实现 | 自动检测最大 | rollout buffer 仅 11MB，无意义（CLAUDE.md #21 例外） |
| 实时演示 | 与评估合并 | 独立 play.py | 逻辑高度重叠，避免重复维护 |
