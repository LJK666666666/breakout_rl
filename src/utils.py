"""通用工具：实验文件夹管理、Colab 路径检测、全局指标 CSV/JSON 维护。"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import yaml


def detect_results_root(prefer_colab: bool = True) -> Path:
    """检测 results 根目录。

    优先级：
    1. 若挂载了 Colab Drive (`/content/drive/MyDrive` 或 `../drive/MyDrive`)，使用 `MyDrive/results`
    2. 否则使用项目根 `./results`

    所有路径均为相对路径或基于 cwd 的相对路径，符合 CLAUDE.md #15 要求。
    """
    if prefer_colab:
        for candidate in (Path("/content/drive/MyDrive"), Path("../drive/MyDrive")):
            try:
                if candidate.exists():
                    root = candidate / "results"
                    root.mkdir(parents=True, exist_ok=True)
                    return root
            except (OSError, PermissionError):
                continue
    root = Path("results")
    root.mkdir(parents=True, exist_ok=True)
    return root


def next_run_dir(results_root: Path, exp_name: str) -> Path:
    """在 results_root 下查找 `{exp_name}_{N}` 的最大 N，返回 N+1 的新路径。"""
    pattern = re.compile(rf"^{re.escape(exp_name)}_(\d+)$")
    max_n = 0
    if results_root.exists():
        for child in results_root.iterdir():
            if child.is_dir():
                m = pattern.match(child.name)
                if m:
                    max_n = max(max_n, int(m.group(1)))
    new_dir = results_root / f"{exp_name}_{max_n + 1}"
    new_dir.mkdir(parents=True, exist_ok=False)
    return new_dir


class ResultsManager:
    """管理单次实验的输出目录和全局指标文件。"""

    SUBDIRS = ("checkpoints", "tensorboard", "plots", "videos")

    def __init__(self, run_dir: Path, results_root: Optional[Path] = None):
        self.run_dir = Path(run_dir)
        self.results_root = Path(results_root) if results_root else self.run_dir.parent
        for sub in self.SUBDIRS:
            (self.run_dir / sub).mkdir(parents=True, exist_ok=True)

    @classmethod
    def create_new(cls, exp_name: str, prefer_colab: bool = True) -> "ResultsManager":
        root = detect_results_root(prefer_colab=prefer_colab)
        run_dir = next_run_dir(root, exp_name)
        return cls(run_dir, results_root=root)

    @classmethod
    def from_existing(cls, run_dir: str | Path) -> "ResultsManager":
        path = Path(run_dir)
        if not path.exists():
            raise FileNotFoundError(f"Run dir not found: {path}")
        return cls(path, results_root=path.parent)

    # ---- 路径访问 ----
    @property
    def checkpoints_dir(self) -> Path:
        return self.run_dir / "checkpoints"

    @property
    def tensorboard_dir(self) -> Path:
        return self.run_dir / "tensorboard"

    @property
    def plots_dir(self) -> Path:
        return self.run_dir / "plots"

    @property
    def videos_dir(self) -> Path:
        return self.run_dir / "videos"

    @property
    def best_model_path(self) -> Path:
        return self.checkpoints_dir / "best.zip"

    @property
    def last_model_path(self) -> Path:
        return self.checkpoints_dir / "last.zip"

    @property
    def config_path(self) -> Path:
        return self.run_dir / "config.yaml"

    @property
    def train_logs_path(self) -> Path:
        return self.run_dir / "train_logs.csv"

    @property
    def eval_results_path(self) -> Path:
        return self.run_dir / "eval_results.csv"

    # ---- 配置存取 ----
    def save_config(self, config: Dict[str, Any]) -> None:
        with self.config_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(_make_yaml_safe(config), f, sort_keys=False, allow_unicode=True)

    def load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            return {}
        with self.config_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    # ---- 全局指标 ----
    def update_overall_metrics(self, config: Dict[str, Any], metrics: Dict[str, Any]) -> None:
        """同时更新 overall_config_metrics.csv 和 .json (CLAUDE.md #2)。

        以 run_dir 名称作为唯一标识；如已存在则覆盖该行。
        """
        record = {
            "run_dir": self.run_dir.name,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            **{f"cfg.{k}": _flatten_value(v) for k, v in _make_yaml_safe(config).items()},
            **{f"metric.{k}": _flatten_value(v) for k, v in metrics.items()},
        }

        # CSV
        csv_path = self.results_root / "overall_config_metrics.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            df = df[df["run_dir"] != record["run_dir"]]  # 去重
            df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
        else:
            df = pd.DataFrame([record])
        df.to_csv(csv_path, index=False, encoding="utf-8")

        # JSON
        json_path = self.results_root / "overall_config_metrics.json"
        if json_path.exists():
            with json_path.open("r", encoding="utf-8") as f:
                records = json.load(f)
        else:
            records = []
        records = [r for r in records if r.get("run_dir") != record["run_dir"]]
        records.append(record)
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)


def _make_yaml_safe(obj: Any) -> Any:
    """把 dataclass / Path / numpy 标量等转换成 yaml/json 可序列化对象。"""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj):
        return _make_yaml_safe(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _make_yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_yaml_safe(v) for v in obj]
    return str(obj)


def _flatten_value(v: Any) -> Any:
    """list/dict 等复杂值转为字符串，方便 CSV 单元格存储。"""
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v, ensure_ascii=False)
    return v


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    """加载 yaml 配置文件，返回 dict。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge_cli_into_config(config: Dict[str, Any], cli_overrides: Dict[str, Any]) -> Dict[str, Any]:
    """CLI 覆盖 YAML，None 值不覆盖。"""
    merged = dict(config)
    for k, v in cli_overrides.items():
        if v is not None:
            merged[k] = v
    return merged
