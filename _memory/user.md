# 用户须知 (User Memory)

> 该文件记录所有需要用户长期记住的信息：常用命令、配置位置、开放性决策记录。

## 一、常用命令

> 注：所有命令均从项目根目录执行（CLAUDE.md #1，使用相对路径）。

> **环境前缀**：所有 `python` 命令都需在 `breakout_rl` conda 环境下执行。两种方式：
> - 一次性激活：`conda activate breakout_rl`，之后直接 `python ...`
> - 一次性运行：`conda run -n breakout_rl --no-capture-output python ...`

### 0. ⚠️ GPU 训练前置：升级到 CUDA 版 torch

当前 `breakout_rl` 环境装的是 **CPU-only torch 2.11.0**（pypi 默认）。本地 GPU 训练前请升级：

```powershell
conda run -n breakout_rl pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
```

升级后 `python -c "import torch; print(torch.cuda.is_available())"` 应返回 True。Colab 有自带 CUDA torch，无需升级。


### 1. 安装依赖（首次）

```powershell
conda create -n breakout_rl python=3.10 -y
conda run -n breakout_rl pip install -r requirements.txt
```

> `ale-py>=0.8.1` 已自带 ROM，无需 `autorom`。Windows 下若 mp4 录制报错，确认 `imageio-ffmpeg` 已安装。

### 2. 冒烟测试（验证全链路是否通畅）

```powershell
python src/train.py --single-iteration --n-envs 2 --n-steps 256 --eval-freq 512
```

预期：1 分钟内跑完，产出 `results/ppo_breakout_1/` 含 `checkpoints/{best,last}.zip`、`train_logs.csv` 等。

### 3. 正式训练

```powershell
# 默认 10M steps，本地 GPU 约 6-12 小时
python src/train.py

# 指定步数
python src/train.py --total-timesteps 5000000

# 指定实验名（结果会保存到 results/my_run_{N}/）
python src/train.py --exp-name my_run
```

### 4. 恢复训练

```powershell
python src/train.py --resume-from results/ppo_breakout_1 --total-timesteps 10000000
```

### 5. 评估

```powershell
# 仅指标（最快）
python src/evaluate.py --run-dir results/ppo_breakout_1 --n-episodes 20 --render-mode none

# 录制 mp4 视频到 results/ppo_breakout_1/videos/
python src/evaluate.py --run-dir results/ppo_breakout_1 --n-episodes 10 --render-mode rgb_array

# 实时弹窗观看
python src/evaluate.py --run-dir results/ppo_breakout_1 --n-episodes 3 --render-mode human
```

### 6. 生成图表

```powershell
# 修改 configs/visualize.yaml 中 experiment_dir 字段，然后:
python src/plot_results.py

# 或直接指定:
python src/plot_results.py --run-dir results/ppo_breakout_1
```

### 7. TensorBoard 监控

```powershell
tensorboard --logdir results/ppo_breakout_1/tensorboard
```

## 二、配置位置

### 1. 高频调整参数 → CLI 参数（`python src/train.py --help` 查看）
- `--total-timesteps`、`--n-envs`、`--n-steps`、`--batch-size`
- `--learning-rate`、`--clip-range`、`--seed`、`--device`
- `--eval-freq`、`--n-eval-episodes`

### 2. 低频调整参数 → `configs/ppo_breakout.yaml`
- 环境包装器参数（`frame_stack`、`frame_skip`、`screen_size` 等）
- PPO 系数（`ent_coef`、`vf_coef`、`gae_lambda`、`gamma` 等）
- 学习率/clip 是否使用 linear schedule

### 3. 可视化目标 → `configs/visualize.yaml`
- `experiment_dir`: 要可视化的实验文件夹名（如 `ppo_breakout_3`）

## 三、关键决策记录

### 决策 1：算法选 PPO 而非 DQN
**理由**：PPO + 8 路并行向量化环境在 wall-clock 时间上优于 DQN，是当前 Atari RL 主流首选。SB3 提供最成熟的 PPO 实现，调参鲁棒。

### 决策 2：放弃 TPU 兼容
**理由**：SB3 基于 PyTorch，TPU 接入需 PyTorch/XLA，但 SB3 训练循环未针对 XLA 优化。Atari 瓶颈在 CPU 环境步进，TPU 算力优势用不上。如未来真需 TPU，应迁移至 SBX (SB3-JAX)。

### 决策 3：不实现 batch_size 自动检测（CLAUDE.md #21）
**理由**：PPO Atari rollout buffer 仅约 11MB（`8 × 128 × 84² × 4` bytes），GPU 显存绝非瓶颈，自动调整无意义。`batch_size` 通过 CLI 暴露，默认 256。

### 决策 4：评估 env 不裁剪 reward 也不按 life-loss 截断
**理由**：训练时 `clip_reward=True` + `terminal_on_life_loss=True` 是 Atari 标准实践（提升信号密度）；但评估时需要真实分数和真实 episode 长度，所以 `make_eval_envs` 关闭这两项。

### 决策 5：`best.zip` 由 SB3 EvalCallback 自动管理，`last.zip` 由自定义 SaveLastAndLogCallback 每次 PPO update 后保存
**理由**：满足 CLAUDE.md #3 "每 epoch 保存 best/last" 的要求。SB3 EvalCallback 默认保存 `best_model.zip`，训练结束时统一重命名为 `best.zip`。

### 决策 6：`play.py` 合并到 `evaluate.py`
**理由**：评估和演示逻辑高度重叠，区别仅在 `--render-mode` 参数。合并后维护成本更低。

## 四、Colab 兼容

代码会自动检测 `/content/drive/MyDrive` 或 `../drive/MyDrive`，存在则结果保存到该路径下的 `results/` 目录（CLAUDE.md #20）。如需禁用，传 `--no-colab-detect`。

## 五、注意事项

1. **首次运行可能很慢**：SB3 第一次创建 8 路 SubprocVecEnv + 编译 CNN 大约需要 30-60 秒。
2. **Windows 多进程**：SubprocVecEnv 在 Windows 上要求脚本通过 `if __name__ == "__main__":` 保护，本项目已处理。
3. **mp4 录制**：依赖 `imageio-ffmpeg`，已在 `requirements.txt`。如仍报错，可 `pip install moviepy`。
4. **实时渲染窗口（human）**：仅本地有效，Colab 无图形界面，会失败。Colab 上请用 `rgb_array` 模式录视频后下载查看。
