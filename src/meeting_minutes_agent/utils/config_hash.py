"""
配置段哈希函数

提供：
- hash_config_section: 对单个配置段做 SHA256
- hash_config_sections: 对多个配置段一起做哈希

关键设计：
- 排除不影响结果的字段（logging.*、paths.*、retention.*、service_url、base_url）
- 使用 sort_keys=True 确保确定性序列化
- 浮点数精度保护（round(val, 6)）
- None 配置段返回固定值 "none"
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel

# 默认排除的字段集合（不影响阶段结果的配置）
DEFAULT_EXCLUDE_FIELDS: set[str] = {
    "service_url",
    "base_url",
}


def _normalize_for_hash(data: Any) -> Any:
    """
    递归规范化数据，确保序列化确定性。

    - 字典：按键排序
    - 列表：保持原序（顺序可能影响结果，如 hotwords）
    - 浮点数：精度保护
    """
    if isinstance(data, dict):
        return {k: _normalize_for_hash(v) for k, v in sorted(data.items())}
    if isinstance(data, list):
        return [_normalize_for_hash(v) for v in data]
    if isinstance(data, float):
        return round(data, 6)
    return data


def _exclude_fields(data: Mapping[str, Any], exclude: set[str]) -> dict[str, Any]:
    """排除指定字段"""
    return {k: v for k, v in data.items() if k not in exclude}


def _to_hashable_value(value: Any) -> Any:
    """将单个值递归转为 JSON 可序列化形态（用于 list/tuple 输入的元素规范化）。

    - Pydantic BaseModel → model_dump(mode="json")
    - dataclass 实例 → dataclasses.asdict()
    - Mapping → 逐值递归
    - list/tuple → 逐元素递归
    - 其他（基本类型）→ 原样
    """
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, Mapping):
        return {k: _to_hashable_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_hashable_value(v) for v in value]
    return value


def hash_config_section(
    section: BaseModel | SimpleNamespace | dict | list | tuple | None,
    exclude: set[str] | None = None,
) -> str:
    """
    对单个配置段做 SHA256。

    Args:
        section: Pydantic 配置对象、SimpleNamespace（resolve_layer2_config 返回）、
                 dict，或 list/tuple（如 report 阶段的 final_segments: list[Sentence]），
                 None 返回 "none"
        exclude: 额外要排除的字段名集合（仅对 Mapping 输入生效，list/tuple 跳过）

    Returns:
        十六进制 SHA256 哈希字符串
    """
    if section is None:
        return "none"

    # Convert SimpleNamespace (returned by resolve_layer2_config) to dict
    if isinstance(section, SimpleNamespace):
        data: Any = {k: v for k, v in vars(section).items()}
    elif isinstance(section, BaseModel):
        data = section.model_dump(mode="json")
    elif isinstance(section, (list, tuple)):
        # 列表/元组（report 阶段 final_segments: list[Sentence]）：逐元素规范化
        data = [_to_hashable_value(v) for v in section]
    else:
        # Fallback: assume dict-like
        data = section if isinstance(section, dict) else vars(section)

    # 排除默认字段 + 额外字段（仅对 Mapping 生效，list/tuple 跳过）
    all_exclude = DEFAULT_EXCLUDE_FIELDS | (exclude or set())
    if isinstance(data, Mapping):
        data = _exclude_fields(data, all_exclude)

    # 规范化（排序 + 浮点精度）
    data = _normalize_for_hash(data)

    # 序列化并哈希
    serialized = json.dumps(data, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def hash_config_sections(*sections: BaseModel) -> str:
    """
    对多个配置段一起做哈希（用于 Stage 8 同时依赖 llm + enrichment）。

    各段哈希用 "|" 拼接后再次 SHA256。
    单段时直接返回该段哈希，保证与 hash_config_section 一致。

    Args:
        *sections: 一个或多个 Pydantic 配置对象

    Returns:
        十六进制 SHA256 哈希字符串
    """
    hashes = [hash_config_section(s) for s in sections]
    if len(hashes) == 1:
        return hashes[0]
    combined = "|".join(hashes)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()
