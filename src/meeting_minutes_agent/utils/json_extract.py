"""从 LLM 输出中提取 JSON。

策略（按优先级）：
1. 直接 json.loads()
2. 提取 ```json ... ``` 代码块
3. 从后往前找第一个有效的 JSON 对象/数组

返回 dict 或 list；提取失败时抛出 ValueError。
"""

from __future__ import annotations

import json
import re


def extract_json(text: str) -> dict | list:
    """
    从 LLM 输出中提取 JSON。

    Args:
        text: LLM 原始响应文本

    Returns:
        解析后的 dict 或 list

    Raises:
        ValueError: 无法从文本中提取有效 JSON
    """
    if not text:
        raise ValueError("空文本")

    text = text.strip()

    # 1. 直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. ```json ... ``` 或 ``` ... ``` 代码块
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3. 从后往前找第一个有效的 JSON 对象/数组
    for start_char in ("[", "{"):
        positions = [i for i, c in enumerate(text) if c == start_char]
        for pos in reversed(positions):
            try:
                return json.loads(text[pos:])
            except json.JSONDecodeError:
                continue

    # 4. 从前往后找第一个完整的 JSON 对象/数组（含前后杂文场景）
    for start_char, end_char in (("[", "]"), ("{", "}")):
        starts = [i for i, c in enumerate(text) if c == start_char]
        for si, start_pos in enumerate(starts):
            # 找对应的结束符
            depth = 0
            end_pos = -1
            for j in range(start_pos, len(text)):
                if text[j] == start_char:
                    depth += 1
                elif text[j] == end_char:
                    depth -= 1
                    if depth == 0:
                        end_pos = j
                        break
            if end_pos > start_pos:
                candidate = text[start_pos : end_pos + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    continue

    raise ValueError(f"无法提取 JSON: {text[:200]}")
