"""Bootstrap — 启动时性能调优 + 项目初始化

在 import torch / pytorch 之前调用 bootstrap()，设置线程数环境变量，
避免 PyTorch 自动启动过多线程导致 CPU 争抢。

init_project() 用于初始化项目目录结构 + meta.yaml 模板。
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

DEFAULT_META_TEMPLATE = """\
# Meeting Minutes Agent 元数据模板
# 填写以下会议信息后，Pipeline 将自动引用

title: ""          # 会议标题
datetime: ""       # 会议时间（格式：YYYY-MM-DD HH:MM）
location: ""       # 会议地点
host: ""           # 主持人
recorder: ""       # 记录人
attendees: []      # 参会人列表
agenda: []         # 议题列表

# 以下字段由 Pipeline 自动填充，无需手动编辑：
# _version: 1
# _source_path: meta.yaml
"""


def init_project(output_dir: str = ".") -> None:
    """
    初始化项目目录结构 + 生成 meta.yaml 模板。

    创建以下目录结构：
        <output_dir>/
        ├── meta.yaml          # 会议元数据模板
        ├── outputs/           # 输出产物
        ├── logs/              # 日志
        └── data/              # 数据库和产物

    Args:
        output_dir: 初始化目标目录（默认：当前目录）
    """
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    # 创建目录
    for subdir in ["outputs", "logs", "data"]:
        (root / subdir).mkdir(exist_ok=True)

    # 生成 meta.yaml（如已存在则跳过）
    meta_path = root / "meta.yaml"
    if not meta_path.exists():
        meta_path.write_text(DEFAULT_META_TEMPLATE, encoding="utf-8")
        print(f"已创建: {meta_path}")
    else:
        print(f"已存在: {meta_path}（跳过）")

    print(f"项目初始化完成: {root}")


def bootstrap(config_path: str = "config.yaml") -> None:
    """
    读取 config.yaml 的 performance 段，设置环境变量。

    此函数必须在 import torch 之前调用。

    Args:
        config_path: 配置文件路径

    performance 配置项（默认值）：
        torch_num_threads: 11 — torch 线程数
        omp_num_threads: null — OMP 线程数（默认同 torch_num_threads）
        mkl_num_threads: null — MKL 线程数（默认同 torch_num_threads）
        omp_wait_policy: "ACTIVE" — OMP 等待策略
    """
    if yaml is None:
        # 无 PyYAML，使用默认值
        _set_env_defaults()
        return

    path = Path(config_path)
    if not path.exists():
        _set_env_defaults()
        return

    try:
        with path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:  # noqa: BLE001
        _set_env_defaults()
        return

    perf = cfg.get("performance", {}) or {}
    omp_threads = perf.get("omp_num_threads")
    mkl_threads = perf.get("mkl_num_threads")
    omp_policy = perf.get("omp_wait_policy", "ACTIVE")

    # 默认线程数
    n_threads = perf.get("torch_num_threads", 11)

    os.environ.setdefault("OMP_NUM_THREADS", str(omp_threads if omp_threads is not None else n_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(mkl_threads if mkl_threads is not None else n_threads))
    os.environ.setdefault("OMP_WAIT_POLICY", str(omp_policy))


def _set_env_defaults() -> None:
    """设置默认线程数环境变量"""
    os.environ.setdefault("OMP_NUM_THREADS", "11")
    os.environ.setdefault("MKL_NUM_THREADS", "11")
    os.environ.setdefault("OMP_WAIT_POLICY", "ACTIVE")
