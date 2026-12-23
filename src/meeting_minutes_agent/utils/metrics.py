"""全链路指标计算"""

from __future__ import annotations

from typing import Any


def compute_metrics(
    cache: dict[str, Any],
    vad_segments: list,
    speaker_segments: list,
    attributed_segments: list,
    transcribed_segments: list,
    sentences: list,
) -> dict[str, float]:
    """
    计算各阶段指标。

    Args:
        cache: 阶段结果缓存
        vad_segments: VAD 片段
        speaker_segments: 说话人片段
        attributed_segments: 带标注的片段
        transcribed_segments: 转录片段
        sentences: 句子列表

    Returns:
        指标字典
    """
    # Phase 4.3: speaker_summary
    speaker_matches = cache.get("speaker_matches", {})
    total_speakers = len(speaker_matches)

    # Support SpeakerMatchInfo object, dict, or string values
    def _match_method(v):
        if hasattr(v, "match_method"):
            return v.match_method
        if isinstance(v, dict):
            return v.get("match_method", None)
        # Plain string (speaker display name) — no match method
        return None

    auto_matched = sum(1 for v in speaker_matches.values() if _match_method(v) == "auto")
    pending_review = sum(1 for v in speaker_matches.values() if _match_method(v) == "pending_review")
    unknown = sum(1 for v in speaker_matches.values() if _match_method(v) in ("unknown", "passthrough", None))

    report = cache.get("report", type("obj", (), {"topics": []}))

    return {
        "vad_segment_count": float(len(vad_segments)),
        "speaker_segment_count": float(len(speaker_segments)),
        "attributed_segment_count": float(len(attributed_segments)),
        "transcribed_segment_count": float(len(transcribed_segments)),
        "sentence_count": float(len(sentences)),
        "topic_count": float(len(report.topics)),
        # Phase 4.3: speaker summary
        "speaker_summary.total_speakers": float(total_speakers),
        "speaker_summary.auto_matched": float(auto_matched),
        "speaker_summary.pending_review": float(pending_review),
        "speaker_summary.unknown": float(unknown),
    }
