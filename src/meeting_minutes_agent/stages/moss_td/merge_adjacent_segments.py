"""Stage 4.5: 合并相邻同 speaker 片段

在 moss_raw 之后、segment_embedding_extractor 之前执行。

MOSS 端到端模型会输出很多短片段（61% < 3s），
直接用于 embedding 会产生大量噪声向量。
本 stage 通过合并相邻同 speaker 片段来增加片段长度，
保留所有信息而非过滤丢弃。

数据流：
  chunks (enriched with moss_segments)
    -> merge_adjacent_same_speaker()
    -> chunks (enriched with merged moss_segments) + merge_stats
    -> 04_merge/merge_stats.json（materialize）
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from meeting_minutes_agent.orchestration.stage_io import StageIO
from meeting_minutes_agent.schemas.session import SessionData

logger = logging.getLogger(__name__)


@dataclass
class MergeStats:
    """合并统计。"""

    input_segments: int = 0
    output_segments: int = 0
    merged_count: int = 0
    gap_tolerance_count: int = 0
    duration_limit_count: int = 0

    @property
    def reduction_ratio(self) -> float:
        """片段减少比例。"""
        if self.input_segments == 0:
            return 0.0
        return 1.0 - self.output_segments / self.input_segments


def merge_adjacent_same_speaker(
    segments: list[dict[str, Any]],
    max_gap: float = 1.0,
    max_merged_duration: float = 30.0,
) -> tuple[list[dict[str, Any]], MergeStats]:
    """合并相邻的同一 speaker 片段。

    合并条件：
    - 同一 speaker_id (local_speaker)
    - 间隙 < max_gap（允许小间隙合并）
    - 合并后时长 < max_merged_duration

    Args:
        segments: MOSS 输出的片段列表，每个片段包含
            - local_speaker: speaker 标签 (S01, S02...)
            - start: 起始时间（秒）
            - end: 结束时间（秒）
            - text: 转录文本
        max_gap: 最大允许间隙（秒），相邻片段间隙 < 此值则合并
        max_merged_duration: 合并后最大时长（秒），超过则断开

    Returns:
        (合并后的片段列表, 合并统计)

    Examples:
        >>> segs = [
        ...     {"local_speaker": "S01", "start": 0.0, "end": 5.0, "text": "hello"},
        ...     {"local_speaker": "S02", "start": 5.5, "end": 8.0, "text": "hi"},
        ...     {"local_speaker": "S01", "start": 8.5, "end": 12.0, "text": "world"},
        ... ]
        >>> merged, stats = merge_adjacent_same_speaker(segs, max_gap=1.0)
        >>> len(merged)
        2
        >>> merged[0]["local_speaker"]
        'S01'
        >>> merged[0]["text"]
        'hello world'
    """
    if not segments:
        return [], MergeStats()

    stats = MergeStats(input_segments=len(segments))

    # Sort by start time (stable sort preserves original order for same start)
    sorted_segs = sorted(segments, key=lambda s: s.get("start", 0))

    merged: list[dict[str, Any]] = []
    current: dict[str, Any] = dict(sorted_segs[0])

    for seg in sorted_segs[1:]:
        current_speaker = current.get("local_speaker", "")
        seg_speaker = seg.get("local_speaker", "")

        if current_speaker != seg_speaker:
            # 不同 speaker，结束当前片段
            merged.append(current)
            current = dict(seg)
            continue

        # 同一 speaker，检查是否可合并（gap <= max_gap，含重叠 gap < 0）
        current_end = current.get("end", 0)
        seg_start = seg.get("start", 0)
        gap = seg_start - current_end

        if gap <= max_gap:
            # 先计算候选结果，检查通过后再提交，避免超限时重复文本/修改旧片段
            new_start = min(current.get("start", 0), seg.get("start", 0))
            new_end = max(current.get("end", 0), seg.get("end", 0))
            current_text = current.get("text", "")
            seg_text = seg.get("text", "")
            if gap < 0:
                # 重叠片段文本去重
                if seg_text and seg_text not in current_text:
                    new_text = current_text + " " + seg_text
                else:
                    new_text = current_text
            else:
                new_text = current_text + " " + seg_text

            if (new_end - new_start) > max_merged_duration:
                # 超过最大时长，断开（旧 current 保持未修改）
                merged.append(current)
                current = dict(seg)
                stats.duration_limit_count += 1
            else:
                current["start"] = new_start
                current["end"] = new_end
                current["text"] = new_text
                if gap >= 0:
                    stats.gap_tolerance_count += 1
        else:
            # 间隙大，断开
            merged.append(current)
            current = dict(seg)

    # 添加最后一个片段
    if current:
        merged.append(current)

    stats.output_segments = len(merged)
    stats.merged_count = stats.input_segments - stats.output_segments

    return merged, stats


class MergeAdjacentSegmentsStage:
    """合并相邻同 speaker 片段。

    在 moss_raw 之后执行，将 MOSS 输出的短片段合并为更长的片段，
    减少 embedding 提取时的噪声。
    """

    stage_name = "merge_adjacent_segments"
    config_section_name = "merge_adjacent_segments"

    io: ClassVar[StageIO] = StageIO(
        depends_on=("moss_raw",),
        output_fields=("chunks", "merge_stats"),
        required_output_fields=("chunks",),
    )

    def __init__(self, cfg: Any = None):
        self.cfg = cfg
        self._max_gap: float = 1.0
        self._max_merged_duration: float = 30.0

    def _load_config(self, config_section: Any) -> None:
        """从配置加载参数。"""
        if hasattr(config_section, "max_gap"):
            self._max_gap = float(config_section.max_gap)
        if hasattr(config_section, "max_merged_duration"):
            self._max_merged_duration = float(config_section.max_merged_duration)

    def run(self, session: SessionData, config: Any) -> SessionData:
        """执行片段合并。

        Args:
            session: SessionData（读 chunks，来自 moss_raw）
            config: AppConfig（读 merge_adjacent_segments 段）

        Returns:
            session（chunks 已合并、merge_stats 已写回，stage 已标记完成）
        """
        section = getattr(config, self.config_section_name, None)
        if section is not None:
            self._load_config(section)

        chunks = session.chunks
        if not chunks:
            logger.warning("MergeAdjacentSegments: no chunks to merge")
            session.mark_stage_completed(self.stage_name)
            return session

        total_stats = MergeStats()

        for chunk in chunks:
            moss_segments = chunk.get("moss_segments")
            if not moss_segments:
                continue

            merged, stats = merge_adjacent_same_speaker(
                moss_segments,
                max_gap=self._max_gap,
                max_merged_duration=self._max_merged_duration,
            )

            chunk["moss_segments"] = merged
            chunk["merge_stats"] = {
                "input_segments": stats.input_segments,
                "output_segments": stats.output_segments,
                "merged_count": stats.merged_count,
                "reduction_ratio": round(stats.reduction_ratio, 3),
            }
            total_stats.input_segments += stats.input_segments
            total_stats.output_segments += stats.output_segments
            total_stats.merged_count += stats.merged_count
            total_stats.gap_tolerance_count += stats.gap_tolerance_count
            total_stats.duration_limit_count += stats.duration_limit_count

        logger.info(
            "MergeAdjacentSegments: %d -> %d segments (reduction: %.1f%%)",
            total_stats.input_segments,
            total_stats.output_segments,
            total_stats.reduction_ratio * 100,
        )

        session.chunks = chunks
        session.merge_stats = {
            "total_input": total_stats.input_segments,
            "total_output": total_stats.output_segments,
            "total_merged": total_stats.merged_count,
            "reduction_ratio": round(total_stats.reduction_ratio, 3),
        }

        session.mark_stage_completed(self.stage_name)
        return session

    def materialize_to_disk(self, session: SessionData) -> None:
        """落盘 04_merge/merge_stats.json（从 session.merge_stats 派生）。

        Args:
            session: SessionData（读 meeting_dir / merge_stats）
        """
        merge_stats = session.merge_stats
        if not merge_stats:
            return
        if session.meeting_dir is None:
            return  # 纯内存 session（N4）：无目录，跳过磁盘物化

        merge_dir = Path(session.meeting_dir) / "04_merge"
        merge_dir.mkdir(parents=True, exist_ok=True)

        output_file = merge_dir / "merge_stats.json"
        output_file.write_text(
            json.dumps(merge_stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("MergeAdjacentSegments: merge stats saved to %s", output_file)
