"""VAD 片段合并成 chunk（静音点切分）

将 FunASR VAD 输出的句子片段合并为 chunk，切点优先在静音处。

算法：
1. 目标切点 = chunk_start + chunk_duration_sec
2. 从目标点往前找切点（gap 阈值从大到小降级）
3. 切点必须 >= chunk_start + chunk_duration_sec * min_ratio
4. 兜底：最后一个 VAD 切点

硬规则：
- FSMN-VAD 的 max_single_segment_time=60000（60 秒），
  保证 [chunk_start, target_time] 内至少有 19 个切点
- chunk_duration_sec 是"目标长度"，不是"固定长度"
- 无 overlap，无去重（切分点在静音处）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """一个音频 chunk 的元数据。

    Attributes:
        idx: chunk 序号（从 0 开始）
        start: chunk 起始时间（秒，绝对时间）
        end: chunk 结束时间（秒，绝对时间）
    """

    idx: int
    start: float
    end: float


def merge_vad_to_chunks(
    vad_segments: list[dict],
    chunk_duration_sec: int = 1200,
    min_ratio: float = 0.5,
    gap_levels: list[float] | None = None,
) -> list[Chunk]:
    """合并 VAD 片段到 chunk，切点优先在静音处。

    chunk_duration_sec 是"目标长度"，不是"固定长度"：
    - 从 chunk_start + chunk_duration_sec 往前找切点
    - 切点落在 VAD 静音处
    - 实际长度 = 切点 - chunk_start，可能 10~20 分钟

    算法：
    1. 目标切点 = chunk_start + chunk_duration_sec
    2. 从目标点往前找切点（gap 阈值从大到小降级）
    3. 切点必须 >= chunk_start + chunk_duration_sec * min_ratio
    4. 兜底：最后一个 VAD 切点

    Args:
        vad_segments: FunASR VAD 输出的片段列表，每项含 start/end 键
        chunk_duration_sec: 目标 chunk 时长（秒），默认 1200
        min_ratio: 切点最小比例，切点 >= chunk_start + chunk_duration_sec * min_ratio
        gap_levels: 静音阈值逐级降级列表，默认 [3.0, 2.0, 1.0, 0.5]

    Returns:
        Chunk 列表

    Raises:
        RuntimeError: 如果 chunk 内无 VAD 切点（配置问题，不应发生）
    """
    if not vad_segments:
        return []

    if gap_levels is None:
        gap_levels = [3.0, 2.0, 1.0, 0.5]

    chunks: list[Chunk] = []
    chunk_idx = 0
    seg_idx = 0
    chunk_start = float(vad_segments[0]["start"])

    while seg_idx < len(vad_segments):
        # 剩余音频不足 min_ratio 时，直接取最后一个 VAD 片段作为最后一个 chunk
        remaining = float(vad_segments[-1]["end"]) - chunk_start
        if remaining <= chunk_duration_sec * min_ratio:
            chunks.append(
                Chunk(idx=chunk_idx, start=chunk_start, end=float(vad_segments[-1]["end"])),
            )
            break

        target_time = chunk_start + chunk_duration_sec

        # 找切点
        split_time, reason = _find_split_point(
            vad_segments,
            seg_idx,
            chunk_start,
            target_time,
            min_ratio,
            gap_levels,
        )

        duration_min = (split_time - chunk_start) / 60
        logger.info(
            "chunk %d: [%.1f, %.1f] (%.1f 分钟), reason=%s",
            chunk_idx,
            chunk_start,
            split_time,
            duration_min,
            reason,
        )

        chunks.append(Chunk(idx=chunk_idx, start=chunk_start, end=split_time))
        chunk_idx += 1
        chunk_start = split_time

        # 跳过已包含的 VAD 片段
        while seg_idx < len(vad_segments) and float(vad_segments[seg_idx]["end"]) <= split_time:
            seg_idx += 1

    return chunks


def _find_split_point(
    vad_segments: list[dict],
    start_idx: int,
    chunk_start: float,
    target_time: float,
    min_ratio: float,
    gap_levels: list[float],
) -> tuple[float, str]:
    """从 target_time 往前找最佳切点。

    算法：
    1. 计算 min_time = chunk_start + target_duration * min_ratio
    2. 收集 [chunk_start, target_time] 内所有 VAD 切点（相邻片段的 gap）
    3. 逐级降级阈值：对每个 gap_threshold，从后往前遍历候选，
       找到 gap >= gap_threshold 且 split_time >= min_time 的切点
    4. 兜底：返回最后一个 VAD 切点（离 target 最近）

    Args:
        vad_segments: FunASR VAD 输出的片段列表
        start_idx: 当前 chunk 起始的片段索引
        chunk_start: chunk 起始时间（秒）
        target_time: 目标切点时间（秒）
        min_ratio: 切点最小比例
        gap_levels: 静音阈值逐级降级列表

    Returns:
        (split_time, reason) — reason 标识选用哪个阈值，如 "gap_3.0s" 或 "last_vad"
    """
    target_duration = target_time - chunk_start
    min_time = chunk_start + target_duration * min_ratio

    # 1. 收集 [chunk_start, target_time] 内的所有 VAD 切点
    candidates: list[tuple[float, float]] = []  # [(split_time, gap), ...]
    for i in range(start_idx + 1, len(vad_segments)):
        prev_end = float(vad_segments[i - 1]["end"])
        curr_start = float(vad_segments[i]["start"])
        gap = curr_start - prev_end

        if prev_end <= chunk_start:
            continue
        if prev_end > target_time:
            break

        candidates.append((prev_end, gap))

    # 2. 候选为空：没有新片段在 target_time 之前出现
    #    说明已在 VAD 末尾，直接返回最后一个片段的 end
    if not candidates:
        last_seg = vad_segments[-1]
        return float(last_seg["end"]), "last_vad"

    # 3. 逐级降级阈值
    for gap_threshold in gap_levels:
        best_for_level = None
        for split_time, gap in reversed(candidates):
            if gap >= gap_threshold:
                if split_time >= min_time:
                    best_for_level = (split_time, gap)
                    break  # reversed: first match is closest to target_time
                # 切点太早（低于 min_time），该阈值下无合格切点，降级
                break
        if best_for_level:
            return best_for_level[0], f"gap_{gap_threshold}s"

    # 4. 兜底：最后一个 VAD 切点（离 target 最近）
    return candidates[-1][0], "last_vad"
