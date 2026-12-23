"""SRT 字幕渲染器。

从 Sentence 列表渲染 SRT 格式字幕，支持 monolingual / original / bilingual 三种模式。

核心约束：
- 字幕行业标准时长：0.5~10 秒（硬编码，不暴露配置）
- SRT 时间戳用逗号分隔毫秒（非点号）
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from meeting_minutes_agent.schemas import Sentence

logger = logging.getLogger(__name__)

# 字幕行业标准（硬编码，不暴露配置）
MIN_DURATION_SEC = 0.5  # 低于 0.5 秒人眼来不及读
MAX_DURATION_SEC = 10.0  # 超过 10 秒观众读不完


def format_srt_time(seconds: float) -> str:
    """格式化 SRT 时间戳。

    Args:
        seconds: 秒数（浮点数）

    Returns:
        SRT 格式时间戳，如 ``00:06:05,500``

    Note:
        SRT 用逗号分隔毫秒，不是点号。
    """
    if seconds < 0:
        seconds = 0.0

    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))

    # 处理 999.999 -> 1000ms 的进位
    if ms >= 1000:
        ms -= 1000
        s += 1
        if s >= 60:
            s -= 60
            m += 1
            if m >= 60:
                m -= 60
                h += 1

    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def render_srt(sentences: list[Sentence], mode: str = "monolingual") -> str:
    """渲染 SRT 字幕。

    Args:
        sentences: Sentence 列表
        mode:
            - ``"monolingual"``: 单语字幕（sent.text）
            - ``"original"``: 强制原文（sent.text_original 或 sent.text）
            - ``"bilingual"``: 双语（text_original + text 上下两行）

    Returns:
        SRT 格式字符串

    Raises:
        ValueError: mode 参数不合法
    """
    if not sentences:
        return ""

    if mode not in ("monolingual", "original", "bilingual"):
        raise ValueError(f"invalid render_srt mode: {mode!r}")

    # 时长规范化
    sentences = _normalize_durations(sentences)

    lines = []
    for i, sent in enumerate(sentences, 1):
        start = format_srt_time(sent.start)  # type: ignore[reportArgumentType]
        end = format_srt_time(sent.end)  # type: ignore[reportArgumentType]

        lines.append(str(i))
        lines.append(f"{start} --> {end}")

        if mode == "bilingual":
            original = sent.text_original or sent.text
            primary = sent.text
            if original != primary:
                lines.append(original)
                lines.append(primary)
            else:
                lines.append(primary)
        elif mode == "original":
            original = sent.text_original or sent.text
            lines.append(original)
        else:  # monolingual
            lines.append(sent.text)

        lines.append("")

    return "\n".join(lines)


def _normalize_durations(sentences: list[Sentence]) -> list[Sentence]:
    """规范化句子时长（合并过短、切分过长）。

    Args:
        sentences: Sentence 列表

    Returns:
        时长规范化后的 Sentence 列表
    """
    if not sentences:
        return []

    result: list[Sentence] = []
    i = 0
    while i < len(sentences):
        sent = sentences[i]
        duration = sent.end - sent.start  # type: ignore[operator]

        # 过短：与下一句合并
        if duration < MIN_DURATION_SEC and i + 1 < len(sentences):
            next_sent = sentences[i + 1]
            if next_sent.start - sent.end < 0.5:  # type: ignore[operator]
                result.append(_merge_sentences(sent, next_sent))
                i += 2
                continue

        # 过长：切分
        if duration > MAX_DURATION_SEC:
            result.extend(_split_sentence(sent))
            i += 1
            continue

        result.append(sent)
        i += 1

    return result


def _merge_sentences(a: Sentence, b: Sentence) -> Sentence:
    """合并两个句子（文本拼接、时间取并集）。

    Args:
        a: 前一个句子
        b: 后一个句子

    Returns:
        合并后的 Sentence
    """
    return replace(
        a,
        end=b.end,
        text=f"{a.text} {b.text}",
        text_original=(f"{(a.text_original or a.text)} {(b.text_original or b.text)}"),
    )


def _split_sentence(sent: Sentence) -> list[Sentence]:
    """按时间等分切分过长句子。

    Args:
        sent: 过长的 Sentence

    Returns:
        切分后的 Sentence 列表
    """
    duration = sent.end - sent.start  # type: ignore[operator]
    n_parts = int(duration / MAX_DURATION_SEC) + 1
    part_duration = duration / n_parts

    text_len = len(sent.text)  # type: ignore[arg-type]
    part_len = text_len // n_parts
    original = sent.text_original or sent.text

    parts: list[Sentence] = []
    for i in range(n_parts):
        start = sent.start + i * part_duration  # type: ignore[operator]
        end = min(start + part_duration, sent.end)  # type: ignore[arg-type]
        text_start = i * part_len
        text_end = (i + 1) * part_len if i < n_parts - 1 else text_len

        parts.append(
            replace(
                sent,
                start=start,
                end=end,
                text=sent.text[text_start:text_end],  # type: ignore[index]
                text_original=original[text_start:text_end],  # type: ignore[index]
            )
        )

    return parts
