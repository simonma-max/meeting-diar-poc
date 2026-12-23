"""
Timeline 产物渲染器

从 Sentence 列表渲染时间窗聚合视图，填补 report.md（议题级）和
transcript.md（句级）之间的空白 — 时间窗级视角。

核心设计：
- 相对秒数为主：时间戳直接对应音频播放器时间轴
- 绝对时间作装饰：文件头可选显示会议开始时间，解析失败自动省略
- LLM 摘要：按时间切块 + 递归 token 保护 + 并发调用 + 三层降级
- 不新增 stage：只在 OutputWriter 渲染层加产物

数据流：
    sentences (list[Sentence])
        + display_map (dict[str, str])
        + meta (dict | None)
        + config (TimelineConfig)
        ↓
    render_timeline() → timeline_md (str)
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

from meeting_minutes_agent.prompts import load_prompt
from meeting_minutes_agent.utils.json_extract import extract_json

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 时间格式化
# ---------------------------------------------------------------------------


def _format_relative(seconds: float) -> str:
    """
    相对秒数 → HH:MM:SS 或 MM:SS。

    示例：
        5.5        → "00:05.50"
        365.5      → "06:05.50"
        3661.25    → "01:01:01.25"

    Args:
        seconds: 相对音频开头的秒数

    Returns:
        格式化的时间字符串
    """
    total_ms = round(seconds * 100)  # 保留两位小数
    h = total_ms // 360000
    remainder = total_ms % 360000
    m = remainder // 6000
    s = remainder % 6000
    ss = s // 100
    ms = s % 100

    if h > 0:
        return f"{h:02d}:{m:02d}:{ss:02d}.{ms:02d}"
    return f"{m:02d}:{ss:02d}.{ms:02d}"


def _format_relative_short(seconds: float) -> str:
    """
    相对秒数 → HH:MM:SS 或 MM:SS（无毫秒，用于 timeline.md）。

    示例：
        5.5        → "00:05"
        365.5      → "06:05"
        3661.25    → "01:01:01"

    Args:
        seconds: 相对音频开头的秒数

    Returns:
        格式化的时间字符串（无毫秒）
    """
    total_sec = int(seconds)
    h = total_sec // 3600
    remainder = total_sec % 3600
    m = remainder // 60
    s = remainder % 60

    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# 会议开始时间解析
# ---------------------------------------------------------------------------

# 支持的 datetime 格式列表（按常见度排序）
_DATETIME_FORMATS = [
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M",
    "%Y/%m/%d %H:%M",
    "%Y年%m月%d日 %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
    "%Y年%m月%d日 %H:%M:%S",
]


def _convert_ampm_to_24h(time_str: str) -> str:
    """
    将 "上午9:30" / "下午2:30" / "上午9点30分" 等中文 AM/PM 标记转为 24 小时制。

    支持完整 datetime 字符串，如 "2026年9月13日下午2:30" 或 "2026年9月13日下午2点30分"。
    核心：用正则只匹配时间部分 HH[:|点|时]MM，日期部分原样保留。
    输出统一为冒号格式（如 "2026年9月13日14:30"），以便 _DATETIME_FORMATS 解析。

    Args:
        time_str: 可能包含"上午"/"下午"的字符串

    Returns:
        转换后的字符串（不含上午/下午标记，时间统一为 HH:MM 冒号格式）
    """
    # 匹配：小时 + 分隔符(: / ： / 点 / 时) + 可选分钟 + 可选"分"
    time_pattern = re.compile(r"(\d{1,2})\s*(?::|：|点|时)\s*(\d{1,2})?\s*分?")
    match = time_pattern.search(time_str)
    if not match:
        return time_str  # 没有时间部分，直接返回

    hour = int(match.group(1))
    minute = int(match.group(2)) if match.group(2) else 0

    # 根据上午/下午调整小时
    if "下午" in time_str and hour < 12:
        hour += 12
    elif "上午" in time_str and hour == 12:
        hour = 0

    new_time = f"{hour:02d}:{minute:02d}"

    # 移除上午/下午标记，并替换时间部分（只替换第一个匹配）
    result = time_str.replace("上午", "").replace("下午", "")
    result = time_pattern.sub(new_time, result, count=1)
    return result


def parse_meeting_start(datetime_str: str | None) -> datetime | None:
    """
    尝试解析 meta.datetime，返回 datetime 或 None。

    支持的格式：
        - "2026-09-13 09:30"
        - "2026/09/13 09:30"
        - "2026年09月13日 09:30"
        - "2026年9月13日上午9:30"
        - "2026年9月13日下午2:30"
        - "2026年9月13日上午9点30分"
        - "2026年9月13日下午2点30分"
        - "2026年9月13日下午2点"

    Args:
        datetime_str: meta 中的 datetime 字段

    Returns:
        解析后的 datetime 或 None（解析失败/输入为空）
    """
    if not datetime_str:
        return None

    raw = datetime_str.strip()

    # 步骤 1：中文 AM/PM → 24 小时制（在日期解析前处理）
    normalized = _convert_ampm_to_24h(raw)

    # 步骤 2：中文日期分隔符标准化
    normalized = normalized.replace("年", "-").replace("月", "-").replace("日", " ")
    # 清理多余空格
    normalized = " ".join(normalized.split())

    # 步骤 3：逐格式尝试
    for fmt in _DATETIME_FORMATS:
        try:
            return datetime.strptime(normalized, fmt)
        except ValueError:
            continue

    logger.warning("无法解析 datetime 字符串: %s", datetime_str)
    return None


# ---------------------------------------------------------------------------
# 窗口分组
# ---------------------------------------------------------------------------


def _group_by_window(
    sentences: list,
    window_sec: float,
    max_windows: int = 20,
) -> list[dict]:
    """
    按时间窗口分组 sentences。

    从 sentences[0].start 开始累积，遇到 s.start - current.start >
    window_sec 时开启新窗口。

    当总窗口数超过 max_windows 时，自动放大 window_sec 以保证不超限。

    Args:
        sentences: 按时间排序的句子列表
        window_sec: 窗口大小（秒）
        max_windows: 窗口数上限，超限自动放大 window_sec

    Returns:
        [{"start": float, "end": float, "sentences": list[Sentence]}, ...]

    边界：
        - 空输入 → []
        - 单句 → 1 个窗口
        - 长发言跨窗口 → 分裂到两个窗口（可接受）
    """
    if not sentences:
        return []

    # 超限检测：自动放大 window_sec
    total_duration = sentences[-1].end - sentences[0].start
    if total_duration > 0 and (total_duration / window_sec) > max_windows:
        adjusted_window_sec = total_duration / max_windows
        logger.info(
            "Timeline 窗口数超限（%.0f/%.0f 秒 / %d），自动调整窗口大小为 %.1f 秒",
            total_duration,
            window_sec,
            max_windows,
            adjusted_window_sec,
        )
        window_sec = adjusted_window_sec

    windows: list[dict] = []
    current = {
        "start": sentences[0].start,
        "end": sentences[0].end,
        "sentences": [sentences[0]],
    }

    for s in sentences[1:]:
        if s.start - current["start"] > window_sec:
            # 当前窗口已满，开启新窗口
            windows.append(current)
            current = {
                "start": s.start,
                "end": s.end,
                "sentences": [s],
            }
        else:
            current["end"] = max(current["end"], s.end)
            current["sentences"].append(s)

    # 追加最后一个窗口
    windows.append(current)
    return windows


# ---------------------------------------------------------------------------
# 主导 Speaker 统计
# ---------------------------------------------------------------------------


def _dominant_speaker(
    sentences: list,
    display_map: dict[str, str],
    min_ratio: float = 0.6,
) -> str:
    """
    统计窗口内主导 speaker（出现次数最多且占比达标）。

    平局处理：取先出现的 speaker_id（按时间顺序第一个）。
    占比不足 min_ratio 时返回所有 speaker 的前两名。
    display_map 中缺失的 speaker_id 回退到原始 ID。

    Args:
        sentences: 窗口内的句子列表
        display_map: speaker_id → 真实姓名映射
        min_ratio: 主导 speaker 最低占比阈值

    Returns:
        主导 speaker 的显示名称
    """
    counter: Counter[str] = Counter()
    first_seen_order: list[str] = []

    for s in sentences:
        spk = s.speaker_id
        if spk not in counter:
            first_seen_order.append(spk)
        counter[spk] += 1

    if not counter:
        return "未知"

    # 取出现次数最多的；平局时取先出现的
    max_count = max(counter.values())
    total = len(sentences)

    for spk in first_seen_order:
        if counter[spk] == max_count:
            ratio = counter[spk] / total
            if ratio >= min_ratio:
                # 占比达标，直接返回
                return str(display_map.get(spk, spk))
            else:
                # 占比不足，返回前两名
                top_speakers = []
                seen = set()
                for s in sentences:
                    name = str(display_map.get(s.speaker_id, s.speaker_id))
                    if s.speaker_id not in seen:
                        top_speakers.append(name)
                        seen.add(s.speaker_id)
                    if len(top_speakers) >= 2:
                        break
                return " / ".join(top_speakers)

    # 理论上不会到达这里
    return str(display_map.get(first_seen_order[0], first_seen_order[0]))


# ---------------------------------------------------------------------------
# 规则摘要
# ---------------------------------------------------------------------------


def _rule_summary(
    sentences: list,
    max_sentences: int,
    display_map: dict[str, str],
) -> str:
    """
    规则摘要：拼接窗口内前 N 句。

    格式："{speaker}：{text}"，用"；"连接。

    Args:
        sentences: 窗口内的句子列表
        max_sentences: 最多取前 N 句
        display_map: speaker_id → 真实姓名映射

    Returns:
        摘要文本
    """
    if not sentences:
        return ""

    limit = min(max_sentences, len(sentences))
    parts = []
    for s in sentences[:limit]:
        name = str(display_map.get(s.speaker_id, s.speaker_id))
        text = s.text
        parts.append(f"{name}：{text}")

    return "；".join(parts)


# ---------------------------------------------------------------------------
# Token 估算
# ---------------------------------------------------------------------------


def _estimate_tokens(text: str) -> int:
    """
    估算文本的 token 数。

    经验公式：中文字符数 × 1.5 + 英文单词数 + 格式开销。

    Args:
        text: 输入文本

    Returns:
        估算 token 数
    """
    chinese_chars = sum(1 for c in text if "一" <= c <= "鿿")
    other_chars = len(text) - chinese_chars
    # 中文字符约 1.5 token/字，英文字符约 0.25 token/字（含空格）
    return int(chinese_chars * 1.5 + other_chars * 0.25 + 10)


def _estimate_window_tokens(window: dict) -> int:
    """
    估算单个窗口的 token 数。

    Args:
        window: 窗口 dict（含 sentences 列表）

    Returns:
        估算 token 数
    """
    text_len = sum(len(s.text) for s in window["sentences"])
    return int(text_len * 1.5) + 50


# ---------------------------------------------------------------------------
# 时间切块
# ---------------------------------------------------------------------------


def _split_by_time(
    windows: list[dict],
    chunk_duration_sec: float,
) -> list[list[dict]]:
    """
    按时间切分成大块。

    从第一个窗口开始累积，遇到距块起始超过 chunk_duration_sec 的窗口时
    开启新块。

    Args:
        windows: 窗口列表（已按时间排序）
        chunk_duration_sec: 每块目标时长（秒）

    Returns:
        窗口块的列表
    """
    if not windows:
        return []

    chunks: list[list[dict]] = []
    current: list[dict] = [windows[0]]
    chunk_start = windows[0]["start"]

    for w in windows[1:]:
        if w["start"] - chunk_start > chunk_duration_sec and current:
            chunks.append(current)
            current = [w]
            chunk_start = w["start"]
        else:
            current.append(w)

    if current:
        chunks.append(current)

    return chunks


# ---------------------------------------------------------------------------
# 递归 token 保护
# ---------------------------------------------------------------------------


def _recursive_token_split(
    chunk: list[dict],
    max_tokens: int,
    depth: int = 0,
) -> list[list[dict]]:
    """
    递归二分，保证每块 token 不超限。

    终止条件：
    - token 未超 → 返回 [chunk]
    - chunk 只有 1 个窗口 → 无法再分，直接返回（即使超限）

    Args:
        chunk: 窗口块
        max_tokens: 每块 token 上限
        depth: 递归深度（调试用）

    Returns:
        拆分后的窗口块列表
    """
    if not chunk:
        return []

    total_tokens = sum(_estimate_window_tokens(w) for w in chunk)

    if total_tokens <= max_tokens:
        # 未超限，直接返回
        return [chunk]

    if len(chunk) <= 1:
        # 只有一个窗口，无法再分，强制返回
        logger.warning(
            "窗口 %d 单独 token %d 超限 %d，无法再分",
            chunk[0]["idx"],
            total_tokens,
            max_tokens,
        )
        return [chunk]

    # 二分
    mid = len(chunk) // 2
    left = chunk[:mid]
    right = chunk[mid:]

    logger.info(
        "块 token %d 超限 %d，二分：%d + %d",
        total_tokens,
        max_tokens,
        len(left),
        len(right),
    )

    return _recursive_token_split(left, max_tokens, depth + 1) + _recursive_token_split(right, max_tokens, depth + 1)


def split_with_token_guard(
    windows: list[dict],
    chunk_duration_sec: float = 3600.0,
    max_tokens_per_chunk: int = 15000,
) -> list[list[dict]]:
    """
    按时间切块，递归保证每块 token 不超限。

    流程：
        1. 按 chunk_duration_sec 切分成大块
        2. 对每块检查 token：
           - 未超 → 保留
           - 超过 → 二分，递归检查
        3. 返回所有合格的块

    Args:
        windows: 窗口列表（已按时间排序，含 start/end/sentences）
        chunk_duration_sec: 每块目标时长（秒），默认 3600（60 分钟）
        max_tokens_per_chunk: 每块 token 上限，默认 15000

    Returns:
        窗口块的列表（每块 token 不超限）
    """
    if not windows:
        return []

    # 第 1 级：按时间切大块
    time_chunks = _split_by_time(windows, chunk_duration_sec)

    # 第 2 级：对每块递归 token 保护
    result: list[list[dict]] = []
    for time_chunk in time_chunks:
        result.extend(_recursive_token_split(time_chunk, max_tokens_per_chunk))

    return result


# ---------------------------------------------------------------------------
# 降级摘要
# ---------------------------------------------------------------------------


def _fallback_summary(sentences: list, max_chars: int = 50) -> str:
    """
    降级方案：纯规则截断。

    Args:
        sentences: 窗口内的句子列表
        max_chars: 最大字符数

    Returns:
        截断后的文本
    """
    text = "".join(s.text for s in sentences)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


# ---------------------------------------------------------------------------
# LLM 摘要
# ---------------------------------------------------------------------------


def summarize_windows_llm(
    windows: list[dict],
    display_map: dict[str, str],
    llm_service: Any,
    max_chars: int = 50,
    chunk_duration_sec: float = 3600.0,
    max_tokens_per_chunk: int = 15000,
    max_workers: int = 4,
) -> dict[int, str]:
    """
    按时间切块 + 递归 token 保护，并发调用 LLM。

    Args:
        windows: 已含 idx/start_str/end_str/dominant/sentences 的窗口列表
        display_map: {spk_id: display_name}
        llm_service: LLMService 实例
        max_chars: 每个摘要最大字符数
        chunk_duration_sec: 每块目标时长（秒）
        max_tokens_per_chunk: 每块 token 上限
        max_workers: 并发数

    Returns:
        {window_idx: summary}
    """
    if not windows:
        return {}

    # 1. 切块（时间 + 递归 token 保护）
    chunks = split_with_token_guard(windows, chunk_duration_sec, max_tokens_per_chunk)

    logger.info(
        "LLM 摘要：%d 个窗口 → %d 块（每块 %.0f 分钟，token 上限 %d）",
        len(windows),
        len(chunks),
        chunk_duration_sec / 60,
        max_tokens_per_chunk,
    )

    # 2. 并发调用
    results: dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _summarize_chunk,
                chunk,
                display_map,
                llm_service,
                max_chars,
            ): chunk
            for chunk in chunks
        }

        for future in as_completed(futures):
            chunk = futures[future]
            try:
                chunk_result = future.result()
                results.update(chunk_result)
            except Exception:
                logger.exception("块摘要失败")
                for w in chunk:
                    results[w["idx"]] = _fallback_summary(w["sentences"], max_chars)

    return results


def _summarize_chunk(
    chunk: list[dict],
    display_map: dict[str, str],
    llm_service: Any,
    max_chars: int,
) -> dict[int, str]:
    """
    一块窗口一次 LLM 调用。

    Args:
        chunk: 窗口块
        display_map: {spk_id: display_name}
        llm_service: LLMService 实例
        max_chars: 每个摘要最大字符数

    Returns:
        {window_idx: summary}
    """
    window_data: list[dict[str, Any]] = [
        {
            "idx": w["idx"],
            "start": w["start_str"],
            "end": w["end_str"],
            "dominant": w["dominant"],
            "sentences": [
                {
                    "speaker": str(display_map.get(s.speaker_id, s.speaker_id)),
                    "text": s.text,
                }
                for s in w["sentences"]
            ],
        }
        for w in chunk
    ]

    user_prompt = load_prompt(
        "user_timeline_summary",
        windows=window_data,
    )
    system_prompt = load_prompt("system_common")

    raw = llm_service.chat(
        prompt=user_prompt,
        system_prompt=system_prompt,
        temperature=0.1,
    )

    try:
        data = extract_json(raw)
    except ValueError as e:
        logger.warning("块 JSON 解析失败：%s，降级为规则摘要", e)
        return {w["idx"]: _fallback_summary(w["sentences"], max_chars) for w in chunk}

    if not isinstance(data, list):
        logger.warning("期望 list，实际 %s，降级为规则摘要", type(data))
        return {w["idx"]: _fallback_summary(w["sentences"], max_chars) for w in chunk}

    result: dict[int, str] = {}
    for item in data:
        idx = item.get("window_idx")
        summary = item.get("summary", "")
        if idx is not None:
            result[idx] = summary.strip()

    # 补齐缺失
    for w in chunk:
        if w["idx"] not in result:
            logger.warning("窗口 %d 摘要缺失，降级为规则", w["idx"])
            result[w["idx"]] = _fallback_summary(w["sentences"], max_chars)

    return result


# ---------------------------------------------------------------------------
# 主渲染函数
# ---------------------------------------------------------------------------


def render_timeline(
    sentences: list,
    display_map: dict[str, str],
    meta: dict | None,
    window_sec: float = 300.0,
    max_windows: int = 20,
    dominant_min_ratio: float = 0.6,
    summary_mode: str = "llm",
    summary_max_chars: int = 50,
    summary_max_sentences: int = 5,
    time_format: str = "relative",
    llm_service: Any = None,
    chunk_duration_sec: float = 3600.0,
    max_tokens_per_chunk: int = 15000,
    max_workers: int = 4,
) -> str:
    """
    从 sentences 渲染时间线 markdown。

    流程：
        1. 边界检查：空 sentences → 返回 ""
        2. 渲染文件头：标题 + 可选会议开始时间 + 分隔线
        3. 窗口分组：按 window_sec 分组（超限自动放大）
        4. 生成摘要：LLM / rule / none
        5. 逐窗口渲染：时间戳 + 主导 speaker + 摘要

    Args:
        sentences: 按时间排序的句子列表
        display_map: speaker_id → 真实姓名映射
        meta: 元信息（含 title, datetime）
        window_sec: 窗口大小（秒），默认 300（5 分钟）
        max_windows: 窗口数上限，超限自动放大 window_sec
        dominant_min_ratio: 主导 speaker 最低占比阈值
        summary_mode: 摘要模式 — "llm" / "rule" / "none"
        summary_max_chars: LLM 模式摘要最大字符数
        summary_max_sentences: rule 模式取前 N 句
        time_format: 时间格式（"relative" / "absolute"）
        llm_service: LLMService 实例（summary_mode="llm" 时必需）
        chunk_duration_sec: LLM 每块目标时长（秒），默认 3600
        max_tokens_per_chunk: LLM 每块 token 上限，默认 15000
        max_workers: LLM 并发数，默认 4

    Returns:
        渲染后的 markdown 字符串（空 sentences 返回 ""）

    示例输出（有 datetime）：
        # 20260913会议记录 时间线

        **会议开始时间：**2026-09-13 09:30

        ---

        **00:00 - 05:00** (张总)
        > 开场，介绍会议议题...

        **05:00 - 10:00** (李工)
        > 讨论新车间投资规模...

    示例输出（无 datetime）：
        # 20260913会议记录 时间线

        ---

        **00:00 - 05:00** (张总)
        > 开场...
    """
    if not sentences:
        return ""

    # 文件头
    title = (meta.get("title", "会议") if meta else "会议") if meta else "会议"
    lines = [f"# {title} 时间线\n"]

    # 会议开始时间（可选）
    if meta and meta.get("datetime"):
        meeting_start = parse_meeting_start(meta["datetime"])
        if meeting_start:
            lines.append(f"**会议开始时间：**{meeting_start.strftime('%Y-%m-%d %H:%M')}\n")

    lines.append("---\n")

    # 窗口分组
    windows = _group_by_window(sentences, window_sec, max_windows)

    # 补充展示字段
    for idx, w in enumerate(windows):
        w["idx"] = idx
        w["start_str"] = _format_relative_short(w["start"])
        w["end_str"] = _format_relative_short(w["end"])
        w["dominant"] = _dominant_speaker(w["sentences"], display_map, dominant_min_ratio)

    # 生成摘要（llm 模式无服务时降级为 rule）
    effective_mode = summary_mode
    if effective_mode == "llm" and llm_service is None:
        effective_mode = "rule"

    if effective_mode == "llm":
        summaries = summarize_windows_llm(
            windows,
            display_map,
            llm_service,
            max_chars=summary_max_chars,
            chunk_duration_sec=chunk_duration_sec,
            max_tokens_per_chunk=max_tokens_per_chunk,
            max_workers=max_workers,
        )
    elif effective_mode == "rule":
        summaries = {w["idx"]: _rule_summary(w["sentences"], summary_max_sentences, display_map) for w in windows}
    else:  # "none"
        summaries = {w["idx"]: "" for w in windows}

    # 渲染
    for w in windows:
        lines.append(f"**{w['start_str']} - {w['end_str']}** ({w['dominant']})")
        summary = summaries.get(w["idx"], "")
        if summary:
            lines.append(f"> {summary}\n")
        else:
            lines.append("")

    return "\n".join(lines)
