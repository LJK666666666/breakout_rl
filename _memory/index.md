# Memory Index

本项目 `_memory/` 目录维护全局工作记忆（CLAUDE.md #18）。

## 文件清单

| 文件 | 说明 |
|---|---|
| [user.md](user.md) | 用户须知：常用命令、配置位置、关键决策记录 |
| [architecture.md](architecture.md) | 项目结构与模块划分要点 |
| [hyperparams_rationale.md](hyperparams_rationale.md) | PPO 超参选择理由（来源、调优方向） |

## 模块化记忆（位于子文件夹）

目前所有记忆都集中在 `_memory/`，未在子文件夹下放置 `memory.md`。如未来 `src/` 内逻辑分支变得复杂，可在对应子目录新增 `memory.md` 并在此索引。

## 维护规则

- 代码新增/修改/删除时，同步更新本目录的 memory 文件。
- 跨会话需要保留的全局信息放这里；本次对话内的临时状态用 TaskCreate / Plan，**不要写入 memory**。
- 用户提示词与对话摘要写入项目根 `chat_history.md`（CLAUDE.md #19）。
