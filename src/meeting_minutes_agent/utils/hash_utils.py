"""
哈希工具：文件哈希 + 输出数据哈希

提供：
- compute_file_hash: 计算文件 SHA256，分块读取
- compute_output_hash: 对序列化后的输出数据做 SHA256
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def compute_file_hash(file_path: str, algo: str = "sha256", chunk_size: int = 8192) -> str:
    """
    计算文件 SHA256 哈希值，分块读取避免大文件内存溢出。

    Args:
        file_path: 文件路径
        algo: 哈希算法（默认 sha256）
        chunk_size: 分块大小（默认 8KB）

    Returns:
        十六进制哈希字符串
    """
    h = hashlib.new(algo)
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def compute_content_hash(file_path: str, chunk_size: int = 8192) -> str:
    """
    计算音频内容哈希（SHA256 前 8 位十六进制）。

    用于目录命名和去重判断。内容相同的音频始终产生相同 hash。

    Args:
        file_path: 音频文件路径
        chunk_size: 分块大小（默认 8KB）

    Returns:
        SHA256 十六进制前 8 位（如 "a3f8b2c1"）
    """
    full_hash = compute_file_hash(file_path, chunk_size=chunk_size)
    return full_hash[:8]


def _make_hashable(obj: Any, _seen: set[int] | None = None) -> Any:
    """
    递归将 dict 的 key 统一转为 str，避免 sort_keys=True 时
    混合类型 key（str vs int）比较崩溃。

    自动检测循环引用：同一对象 ID 出现超过 2 次（第 3 次=循环）时
    截断为 "<circular>" 占位符，防止 RecursionError。

    Args:
        obj: 任意嵌套的 Python 对象
        _seen: 内部参数，追踪已访问对象的 id()

    Returns:
        所有 dict key 均为 str 的等价对象
    """
    if _seen is None:
        _seen = set()

    obj_id = id(obj)
    if obj_id in _seen:
        # 循环引用：已访问过此对象
        return "<circular>"
    if isinstance(obj, dict):
        _seen.add(obj_id)
        try:
            return {str(k): _make_hashable(v, _seen) for k, v in obj.items()}
        finally:
            _seen.discard(obj_id)
    if isinstance(obj, list):
        _seen.add(obj_id)
        try:
            return [_make_hashable(item, _seen) for item in obj]
        finally:
            _seen.discard(obj_id)
    return obj


def compute_output_hash(data: Any) -> str:
    """
    对序列化后的输出数据做 SHA256（用于缓存指纹）。

    使用 sort_keys=True 确保相同数据产生相同哈希。
    自动将混合类型 dict key 转为 str，避免比较崩溃。

    Args:
        data: 任意可序列化对象

    Returns:
        十六进制哈希字符串
    """
    normalized = _make_hashable(data)
    serialized = json.dumps(normalized, ensure_ascii=False, default=str, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
