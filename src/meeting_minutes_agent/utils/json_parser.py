"""LLM JSON 响应解析工具

提供容错的 3-strategy JSON 解析：
1. 直接解析
2. 提取 JSON 代码块（```json ... ``` 或 ``` ... ```）
3. 找到第一个 { 和最后一个 } 提取

用于解析 LLM 返回的非严格 JSON 响应。
"""

from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger(__name__)


def parse_llm_json(text: str) -> dict | list:
    """
    解析 LLM 返回的 JSON 响应（容错处理）。

    解析策略（按优先级）：
    1. 直接 json.loads(text)
    2. 提取 JSON 代码块 ```json ... ``` 或 ``` ... ```
    3. 找到第一个 { 和最后一个 } 提取

    Args:
        text: LLM 返回的原始文本

    Returns:
        解析后的 dict 或 list，失败时返回空 dict
    """
    # Strategy 1: 直接解析
    try:
        data = json.loads(text)
        return data
    except json.JSONDecodeError:
        pass

    # Strategy 2: 提取 JSON 代码块
    json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(1).strip())
            return data
        except json.JSONDecodeError:
            pass

    # Strategy 3: 找到第一个 { 和最后一个 }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            return data
        except json.JSONDecodeError as e:
            logger.error("LLM JSON parse: failed to extract JSON: %s", e)

    logger.error("LLM JSON parse: could not parse JSON from response: %s", text[:200])
    return {}


def parse_llm_json_list(text: str) -> list:
    """
    解析 LLM 返回的 JSON 数组响应（容错处理）。

    与 parse_llm_json 相同，但额外校验返回类型是否为 list。
    如果不是 list，返回空列表。

    Args:
        text: LLM 返回的原始文本

    Returns:
        解析后的 list，失败或非 list 类型时返回空列表
    """
    data = parse_llm_json(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # 如果返回的是 dict 而非 list，尝试提取其中的列表值
        # 常见模式：{"corrections": [...]} 或 {"data": [...]}
        for key in ("corrections", "data", "items", "results"):
            if key in data and isinstance(data[key], list):
                return data[key]
        # 如果 dict 只有一个键且值是 list，返回该值
        if len(data) == 1:
            value = next(iter(data.values()))
            if isinstance(value, list):
                return value
    logger.warning("LLM JSON parse: expected list, got %s", type(data).__name__)
    return []
