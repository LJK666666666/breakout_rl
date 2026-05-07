# Chat History

> 本文件记录每次对话的关键信息（用户提示词 + 工作摘要），由助手在每次会话末尾追加（CLAUDE.md #19）。

---

## 2026-05-06 — 项目初始化：PPO Breakout RL Agent

### 用户提示词
> 帮我选取一个最合适最高效的强化学习算法，完成 breakout 游戏 RL Agent 的训练和演示。

### 决策对齐过程
- 助手提出推荐方案：**PPO + Stable-Baselines3 + Gymnasium ALE**，用户确认。
- 用户额外要求 TPU 兼容；助手按 CLAUDE.md #0 指出 SB3+TPU 不属于主流（PyTorch/XLA 在 SB3 训练循环未优化、Atari 瓶颈在 CPU、社区无成熟参考），用户接受**放弃 TPU**。
- 最终方案确认：**PPO + SB3 + 本地 GPU + Colab GPU + mp4 视频 + 实时窗口渲染**。

### 工作摘要
1. **依赖与配置**：`requirements.txt`（SB3≥2.3、Gymnasium≥0.29、ale-py≥0.8.1，自带 ROM 无需 autorom）、`.gitignore`、`configs/ppo_breakout.yaml`（沿用 RL Zoo 标准超参：n_envs=8, n_steps=128, batch_size=256, lr=2.5e-4 linear schedule, clip=0.1 linear, ent=0.01）、`configs/visualize.yaml`。
2. **核心模块**：
   - `src/utils.py`：`ResultsManager` 自增编号文件夹 + Colab Drive 自动检测 + 全局指标 CSV/JSON 维护。
   - `src/env_utils.py`：`make_train_envs`（SubprocVecEnv + AtariWrapper + VecFrameStack(4)）、`make_eval_envs`（关闭 clip_reward 和 terminal_on_life_loss 以测真实分数）、`make_render_env`（human/rgb_array + RecordVideo）。
   - `src/callbacks.py`：`SaveLastAndLogCallback` 在每次 PPO update 后保存 `last.zip` 并写一行 `train_logs.csv`（满足 CLAUDE.md #3）。
   - `src/train.py`：CLI（高频参数）+ YAML（低频参数）合并，支持 `--single-iteration` 冒烟测试、`--resume-from` 恢复训练；用 SB3 内置 EvalCallback 自动管理 `best.zip`。
   - `src/evaluate.py`：合并了 play.py 功能，通过 `--render-mode {none, human, rgb_array}` 三选一切换。
   - `src/plot_results.py`：5 张英文无 title PNG（reward/loss/lr/episode_length/eval_rewards）。
3. **记忆体系**（CLAUDE.md #18）：`_memory/index.md` 索引 + `_memory/user.md`（命令、配置、决策记录）+ `_memory/architecture.md`（结构与数据流）+ `_memory/hyperparams_rationale.md`（每个超参的理由）。
4. **CLAUDE.md 规则覆盖检查**：#1（项目根运行）、#2（自增编号 + overall 台账）、#3（每 update 存 best/last + 支持 1 iteration 测试）、#4（图表英文无 title）、#9（中文交流）、#11（progress_bar=True + tqdm）、#13（GUIDE 待按需创建）、#15（全相对路径）、#17（CLI/YAML 双层）、#18（_memory 文档树）、#19（本文件）、#20（Colab 路径检测）、#21（不实现 batch_size 自动 — 已说明理由）。

### 下一步
- 用户决定是否安装依赖、是否运行冒烟测试。
- 若环境就绪：执行 `python src/train.py --single-iteration --n-envs 2 --n-steps 256 --eval-freq 512`。

### 环境与冒烟测试结果

**环境搭建**：
- 用户 base conda env 中 SB3 因 NumPy 2.x 与 TensorFlow 2.15 冲突无法导入。
- 按用户选择**新建 `breakout_rl` conda env**（python 3.10），通过 `requirements.txt` 装齐 SB3 2.8.0、Gymnasium 1.2.3、ale-py 0.11.2、torch 2.11.0(**CPU-only**)、moviepy 2.2.1、imageio-ffmpeg 0.6.0 等。
- ⚠️ 注意 pypi 默认 torch 是 CPU 版，本地 GPU 训练前需手动升级到 CUDA 版（已在 `_memory/user.md` 第 0 节写入升级命令）。

**冒烟测试发现并修复的问题**：
1. **`SaveLastAndLogCallback` 写出的 `train_logs.csv` 字段全空**：根因是 SB3 EvalCallback 调 `logger.dump()` 清空 `name_to_value`，导致回调读不到 train/* 指标。**改为让 SB3 内置 logger 写 `tensorboard/progress.csv`**（通过 `configure_sb3_logger(format_strings=["stdout", "csv", "tensorboard"])`），自定义回调瘦身为只保存 `last.zip`。`plot_results.py` 同步改为优先读 `progress.csv`，老 CSV 字段名作为 fallback 兼容。
2. **`make_render_env` 闭包变量 bug**：`video_dir` 在内部 `if` 分支被重赋值，Python 视作局部变量导致 `UnboundLocalError`。修复为使用 `_vd` 局部别名。
3. **evaluate.py 多录 mp4 视频**：原代码 `done` 后又显式 `env.reset()`，与 VecEnv 的 auto-reset 重复触发 RecordVideo 开新文件。修复为移除显式 reset，直接靠 `dones[0]` 判断 episode 结束。

**最终冒烟测试通过**（`--single-iteration --n-envs 2 --n-steps 256 --eval-freq 512`，CPU 跑约 5 秒）：
- ✅ `results/ppo_breakout_1/` 自动创建（CLAUDE.md #2）
- ✅ `checkpoints/{best,last}.zip` 各保存（CLAUDE.md #3 满足）
- ✅ `tensorboard/progress.csv` 含完整 train/* + rollout/* + eval/* 指标（lr=0.000125, loss=0.068, value_loss=0.221, ...）
- ✅ `plots/` 下 4 张英文无 title PNG（reward_curve, loss_curve, lr_schedule, episode_length）
- ✅ `videos/` 下 4 个 mp4（best 模型评估录制）
- ✅ `eval_results.csv` 与 `results/overall_config_metrics.{csv,json}` 全部正确写入

### 文档树更新
- `_memory/user.md` 增加第 0 节 GPU torch 升级命令；环境前缀说明改用 `conda run -n breakout_rl`。
- `_memory/architecture.md` 反映 SB3 native CSV 决策（删除 `train_logs.csv`，改用 `tensorboard/progress.csv`）。

### 待用户决定
1. 是否升级 CUDA 版 torch 跑正式 GPU 训练
2. 跑多少步：1M（学习启动）/ 10M（默认，可玩水平）/ 25M+（强水平）
3. 训练完成后跑 `python src/evaluate.py --run-dir results/ppo_breakout_1 --render-mode human` 实时观看 Agent 玩游戏
