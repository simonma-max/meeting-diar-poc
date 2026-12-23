"""Stage 5: 片段嵌入提取 — 新决策树版本

输入：session.chunks（enriched with moss_segments，来自 merge_adjacent_segments）+ session.audio_path
输出：session.local_speaker_aggregated / short_speakers / speaker_index /
    overlap_debug_records / segment_embeddings_npz_path；
    05_embeddings/（2 npz 由 run 写 + 4 JSON 由 materialize 写）

新决策树（Phase 4 重写）：
  1. 去重叠：subtract_intervals 切掉任何与其他 speaker 的重叠
  2. 短时长判断：clean_total_dur < MIN_SEGMENT_DUR (1s) → 进入 fallback 或 short
     - Fallback：raw_dur >= MIN_SEGMENT_DUR 时，用原始 interval（含重叠）提取，quality="fallback"
     - Short：raw_dur < MIN_SEGMENT_DUR 时，跳过，quality="low"
  3. 独立 6s 段检测：clean_intervals 中长度 >= INDEPENDENT_SEG_MIN_DUR (6s) 的段
  4. 规则 3：独立 6s 段 >= RULE3_MIN_INDEPENDENT (3) 且时间跨度 >= chunk_dur * RULE3_SPAN_RATIO (0.5)
     - 分散场景：时间轴均匀取 3 段，每段独立提取 + 平均
     - 集中场景：取最长 1 段
  5. 普通路径：
     - DIRECT_EXTRACT_MIN (6s) <= clean_total_dur <= DIRECT_EXTRACT_MAX (8s)：不切分，直接整段提取
     - clean_total_dur > DIRECT_EXTRACT_MAX (8s)：拼接 + silence_pad_ms (100ms) + split_target_duration (8s) 切分
     - MIN_SEGMENT_DUR (1s) <= clean_total_dur < DIRECT_EXTRACT_MIN (6s)：直接提取，标记 short_medium
  6. L2 归一化：每段先归一化，平均后再归一化

数据流：
  chunks + audio -> 新决策树 -> embeddings -> 05_embeddings/
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from meeting_minutes_agent.config import OverlapRemovalConfig
from meeting_minutes_agent.orchestration.stage_io import StageIO
from meeting_minutes_agent.schemas import AudioInput
from meeting_minutes_agent.schemas.session import SessionData
from meeting_minutes_agent.services.moss_td_embedding_service import (
    TDEmbeddingService,
    get_td_embedding_service,
)
from meeting_minutes_agent.utils.audio_io import load_audio
from meeting_minutes_agent.utils.segment_time import get_end, get_start

logger = logging.getLogger(__name__)

# ============================================================
# 新决策树常量
# ============================================================

MIN_SEGMENT_DUR: float = 1.0  # < 1s → short 路径（从 3.0 降低，减少 overlap removal 导致的跳过率）
INDEPENDENT_SEG_MIN_DUR: float = 6.0  # 独立段阈值（>= 此长度视为独立段）
DIRECT_EXTRACT_MIN: float = 6.0  # 普通路径直接提取下限
DIRECT_EXTRACT_MAX: float = 8.0  # 普通路径直接提取上限
SPLIT_TARGET_DUR: float = 8.0  # > 8s 拼接后切分目标时长
SILENCE_PAD_MS: int = 100  # 拼接时插入的静音缓冲（毫秒）
RULE3_MIN_INDEPENDENT: int = 3  # 规则 3 最少独立 6s 段数
RULE3_SPAN_RATIO: float = 0.5  # 规则 3 时间跨度要求（占 chunk_dur 比例）

_EPS: float = 0.01  # 10ms 容差，处理浮点误差


# ============================================================
# 区间工具函数
# ============================================================


def subtract_intervals(
    target: tuple[float, float],
    others: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """从 target 中减去 others，返回剩下的独占区间列表。

    Args:
        target: (t0, t1) 目标区间
        others: [(o0, o1), ...] 其他 speaker 的区间列表

    Returns:
        独占区间列表，无独占则返回 []
    """
    result = [target]
    for o0, o1 in others:
        new_result: list[tuple[float, float]] = []
        for s, e in result:
            if o1 <= s + _EPS or o0 >= e - _EPS:
                # 不重叠，保留
                new_result.append((s, e))
            else:
                # 有重叠，切分
                if o0 > s + _EPS:
                    new_result.append((s, o0))
                if o1 < e - _EPS:
                    new_result.append((o1, e))
        result = new_result
        if not result:
            break
    return result


def merge_intervals(
    intervals: list[tuple[float, float]],
    gap_tolerance: float = 0.05,
) -> list[tuple[float, float]]:
    """合并重叠/相邻区间。

    Args:
        intervals: [(s1, e1), (s2, e2), ...] 原始区间列表
        gap_tolerance: 间隙容差（秒），默认 0.05s

    Returns:
        合并后的区间列表（已排序，无重叠）
    """
    if not intervals:
        return []
    sorted_iv = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_iv[0]]
    for s, e in sorted_iv[1:]:
        if s <= merged[-1][1] + gap_tolerance:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


# ============================================================
# Silero VAD 全局缓存
# ============================================================

_silero_vad_model: Any = None
_silero_loaded: bool = False


def _get_silero_vad_model() -> Any:
    """懒加载 Silero VAD 模型（线程安全）。"""
    global _silero_vad_model, _silero_loaded
    if not _silero_loaded:
        try:
            import torch  # type: ignore
            from silero_vad import load_silero_vad  # type: ignore

            _silero_vad_model = load_silero_vad()
            torch.set_num_threads(1)
            _silero_loaded = True
            logger.debug("Silero VAD model loaded (cached)")
        except ImportError:
            _silero_loaded = True
            logger.warning("Silero VAD 不可用（pip install silero-vad），长片段将使用固定长度切分")
    return _silero_vad_model


# ============================================================
# 数据类
# ============================================================


@dataclass
class ShortSpeakerInfo:
    """Short speaker 记录。"""

    chunk_idx: int
    local_speaker: int | str
    raw_duration: float  # 原始总时长（秒）
    clean_duration: float  # 去重叠后干净时长（秒）
    n_segments: int  # 原始 segment 数
    reason: str  # 跳过原因

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_idx,
            "chunk_idx": self.chunk_idx,  # 旧字段兼容
            "local_speaker": self.local_speaker,
            "raw_duration": round(self.raw_duration, 3),
            "clean_duration": round(self.clean_duration, 3),
            "n_segments": self.n_segments,
            "reason": self.reason,
        }


# ============================================================
# Stage 类
# ============================================================


class SegmentEmbeddingExtractorStage:
    """从 chunk 音频 + MOSS raw 输出中提取声纹嵌入（新决策树）。

    流程：
    1. 读取 enriched chunks（含 moss_segments）
    2. 按 (chunk_idx, local_speaker) 分组 segments
    3. 对每组执行新决策树：
       - 去重叠 → short 判断 → 独立段检测 → 规则3/普通路径
    4. 提取嵌入并保存
    5. 结果写回 session + 落盘 05_embeddings/（materialize_to_disk）
    """

    stage_name = "segment_embedding_extractor"
    config_section_name = "embedding"

    io: ClassVar[StageIO] = StageIO(
        depends_on=("merge_adjacent_segments",),
        output_fields=(
            "local_speaker_aggregated",
            "short_speakers",
            "speaker_index",
            "overlap_debug_records",
            "segment_embeddings_npz_path",
        ),
        required_output_fields=("local_speaker_aggregated",),
    )

    def __init__(self, cfg: Any = None):
        self.cfg = cfg
        self._service: TDEmbeddingService | None = None

        # 新决策树参数（从 config 读取，带默认值）
        self.min_segment_duration: float = self._get_float(cfg, "min_segment_duration", MIN_SEGMENT_DUR)
        self.independent_segment_min_duration: float = self._get_float(
            cfg, "independent_segment_min_duration", INDEPENDENT_SEG_MIN_DUR
        )
        self.direct_extract_min: float = self._get_float(cfg, "direct_extract_min", DIRECT_EXTRACT_MIN)
        self.direct_extract_max: float = self._get_float(cfg, "direct_extract_max", DIRECT_EXTRACT_MAX)
        self.split_target_duration: float = self._get_float(cfg, "split_target_duration", SPLIT_TARGET_DUR)
        self.silence_pad_ms: int = self._get_int(cfg, "silence_pad_ms", SILENCE_PAD_MS)
        self.rule3_min_independent: int = self._get_int(cfg, "rule3_min_independent", RULE3_MIN_INDEPENDENT)
        self.rule3_span_ratio: float = self._get_float(cfg, "rule3_span_ratio", RULE3_SPAN_RATIO)

        # 去重叠配置
        _orm = getattr(cfg, "overlap_removal", None)
        if _orm is None:
            _orm = OverlapRemovalConfig()
        elif not isinstance(_orm, OverlapRemovalConfig):
            _orm = OverlapRemovalConfig(**_orm)
        self.overlap_removal_cfg: OverlapRemovalConfig = _orm

        logger.info(
            "SegmentEmbeddingExtractorStage (new tree) init: "
            "min_seg=%.1f, indep_min=%.1f, direct=[%.1f, %.1f], "
            "split_target=%.1f, rule3_min=%d, rule3_span=%.1f, overlap=%s",
            self.min_segment_duration,
            self.independent_segment_min_duration,
            self.direct_extract_min,
            self.direct_extract_max,
            self.split_target_duration,
            self.rule3_min_independent,
            self.rule3_span_ratio,
            self.overlap_removal_cfg.enabled,
        )

    @staticmethod
    def _get_float(cfg: Any, key: str, default: float) -> float:
        val = getattr(cfg, key, None) if cfg is not None else None
        return float(val) if val is not None else default

    @staticmethod
    def _get_int(cfg: Any, key: str, default: int) -> int:
        val = getattr(cfg, key, None) if cfg is not None else None
        return int(val) if val is not None else default

    @property
    def service(self) -> TDEmbeddingService:
        """懒加载嵌入服务。"""
        if self._service is None:
            self._service = get_td_embedding_service(self.cfg)
        return self._service

    def run(self, session: SessionData, config: Any) -> SessionData:
        """执行片段嵌入提取（新决策树）。

        Args:
            session: SessionData（读 chunks / audio_path，写回 local_speaker_aggregated 等）
            config: AppConfig（读 embedding 段 + 嵌入服务工厂）

        Returns:
            session（嵌入提取结果已写回，stage 已标记完成）

        Raises:
            ValueError: session.audio_path 缺失
        """
        section = getattr(config, self.config_section_name, None)
        if section is not None and self._service is None:
            self._service = get_td_embedding_service(config)

        # 输入 chunks 为 merge_adjacent_segments 的合并结果（F5 写回 session.chunks）
        chunks = session.chunks
        audio = self._load_audio(session)
        meeting_dir = session.meeting_dir
        if meeting_dir is None:
            raise ValueError("SegmentEmbeddingExtractorStage.run 需要 session.meeting_dir（嵌入输出目录）")

        if not chunks:
            logger.warning("SegmentEmbeddingExtractorStage: 无输入 chunks，跳过")
            session.mark_stage_completed(self.stage_name)
            return session

        # 1. 准备输出目录
        emb_dir = Path(meeting_dir) / "05_embeddings"
        emb_dir.mkdir(parents=True, exist_ok=True)

        # 2. 提取音频波形
        waveform = self._get_waveform(audio)
        sample_rate = self._get_sample_rate(audio)
        logger.info(
            "SegmentEmbeddingExtractorStage: %d chunks, audio sr=%d, waveform len=%d",
            len(chunks),
            sample_rate,
            len(waveform),
        )

        # 3. 按 (chunk_idx, local_speaker) 分组 segments
        #    同时构建 per-chunk 所有 speaker 的时间区间（用于去重叠）
        groups: dict[tuple[int, int | str], list[dict]] = {}
        chunk_speaker_intervals: dict[tuple[int, int | str], list[tuple[float, float]]] = {}
        chunks_with_segs = 0
        total_segs = 0

        for chunk in chunks:
            if not chunk.get("moss_segments"):
                continue
            chunks_with_segs += 1
            chunk_idx = chunk["idx"]
            chunk_start = chunk.get("start", 0.0)
            chunk_end = chunk.get("end", chunk_start + 300.0)
            chunk_dur = chunk_end - chunk_start

            for seg in chunk["moss_segments"]:
                total_segs += 1
                local_spk = seg["speaker_id"]
                key = (chunk_idx, local_spk)

                # 将 MOSS 相对时间转换为绝对时间
                raw_t0 = chunk_start + get_start(seg)
                raw_t1 = chunk_start + get_end(seg)
                t0_abs = max(chunk_start, min(chunk_end, raw_t0))
                t1_abs = max(chunk_start, min(chunk_end, raw_t1))

                groups.setdefault(key, []).append(
                    {
                        **seg,
                        "_t0_abs": t0_abs,
                        "_t1_abs": t1_abs,
                        "_chunk_dur": chunk_dur,
                    }
                )

                # 收集同 chunk 所有 speaker 的区间
                chunk_speaker_intervals.setdefault(key, []).append((t0_abs, t1_abs))

        logger.info(
            "SegmentEmbeddingExtractorStage: %d groups from %d chunks (%d total segments)",
            len(groups),
            chunks_with_segs,
            total_segs,
        )

        if not groups:
            logger.warning(
                "SegmentEmbeddingExtractorStage: 0 groups found — "
                "check if chunks have moss_segments and audio is available"
            )

        # 4. 对每个 group 执行新决策树
        all_embeddings: dict[str, list[np.ndarray]] = {}  # key → [emb, ...]
        speaker_index: dict[str, dict] = {}  # key → index info
        aggregated: dict[str, Any] = {}  # normal speaker 聚合
        short_list: list[ShortSpeakerInfo] = []  # short speaker 记录
        overlap_debug_records: list[dict] = []  # 去重叠诊断
        total_saved = 0
        emb_dim: int | None = None

        for (chunk_idx, local_spk), segments in sorted(groups.items()):
            result = self._process_group(
                waveform=waveform,
                sample_rate=sample_rate,
                segments=segments,
                chunk_idx=chunk_idx,
                local_speaker=local_spk,
                chunk_speaker_intervals=chunk_speaker_intervals,
                emb_dim=emb_dim,
            )
            emb_dim = result.emb_dim

            if result.skip:
                # Short speaker 或完全跳过
                raw_dur = sum(s["_t1_abs"] - s["_t0_abs"] for s in segments)
                clean_dur = result.clean_duration if result.clean_duration is not None else 0.0
                short_list.append(
                    ShortSpeakerInfo(
                        chunk_idx=chunk_idx,
                        local_speaker=local_spk,
                        raw_duration=raw_dur,
                        clean_duration=clean_dur,
                        n_segments=len(segments),
                        reason=result.skip_reason or "no_valid_segments",
                    )
                )
                continue

            # Fallback 路径：clean 不足但 raw 足够，用原始 interval 提取
            if result.fallback_intervals is not None:
                logger.info(
                    "Chunk %d speaker %s: fallback overlap removal, extracting from raw intervals",
                    chunk_idx,
                    local_spk,
                )
                fallback_result = self._extract_from_intervals(
                    waveform=waveform,
                    sample_rate=sample_rate,
                    intervals=result.fallback_intervals,
                    emb_dim=result.emb_dim,
                )
                # 原始区间可能由多个 < min_segment_duration 的短段组成；
                # 逐个提取会全部被跳过。此时用拼接路径提取（仅当当前结果为空）。
                if not fallback_result.embs and len(result.fallback_intervals) > 1:
                    fallback_result = self._extract_split_long(
                        waveform=waveform,
                        sample_rate=sample_rate,
                        clean_intervals=result.fallback_intervals,
                        emb_dim=fallback_result.emb_dim,
                    )
                result.emb_dim = fallback_result.emb_dim
                result.embs = fallback_result.embs

            # 无有效嵌入：跳过（VAD split 后无有效片段等）
            if not result.embs:
                logger.warning(
                    "Chunk %d speaker %s: no valid embeddings (empty result), skipping",
                    chunk_idx,
                    local_spk,
                )
                continue

            # 保存嵌入
            key = f"emb_{chunk_idx}_{local_spk}"
            all_embeddings[key] = result.embs
            total_saved += len(result.embs)

            # 构建 index 条目
            # 使用 clean_duration 作为总时长
            clean_dur = result.clean_duration or sum(e.shape[0] / sample_rate for e in result.embs)
            speaker_index[key] = {
                "chunk_idx": chunk_idx,
                "local_speaker": local_spk,
                "segment_count": len(segments),
                "total_duration_s": round(clean_dur, 3),
                "n_embeddings": len(result.embs),
                "embedding_dim": result.emb_dim or len(result.embs[0]) if result.embs else 0,
                "speaker_type": "normal",
                "extractor_quality": result.quality,
            }

            # 聚合嵌入（平均）
            avg_emb = np.mean(result.embs, axis=0)
            # 确保 1D（某些 embedding service 返回 2D 导致 normalize 报错）
            if avg_emb.ndim != 1:
                avg_emb = avg_emb.reshape(-1)
            avg_emb = self.service.normalize(avg_emb)

            # 计算组内一致性（pairwise cosine 均值）
            consistency = self._compute_consistency(result.embs)
            # 质量分层（基于 duration + consistency）
            quality = self._classify_quality(clean_dur, consistency)

            # 构建聚合记录
            agg_key = f"{chunk_idx}_{local_spk}"
            aggregated[agg_key] = {
                "chunk_idx": chunk_idx,
                "local_speaker": local_spk,
                "embedding": avg_emb.tolist(),
                "duration_s": round(clean_dur, 3),
                "total_duration": round(clean_dur, 3),
                "n_segments": len(segments),
                "n_embeddings": len(result.embs),
                "consistency": round(consistency, 4),
                "quality": quality,
                "speaker_type": "normal",
            }

            # 诊断记录
            raw_dur = sum(s["_t1_abs"] - s["_t0_abs"] for s in segments)
            overlap_debug_records.append(
                {
                    "chunk_idx": chunk_idx,
                    "local_speaker": local_spk,
                    "raw_duration": round(raw_dur, 4),
                    "clean_duration": round(result.clean_duration or raw_dur, 4),
                    "n_segments": len(segments),
                    "n_embeddings": len(result.embs),
                    "quality": result.quality,
                    "decision_tree_path": result.tree_path or "unknown",
                }
            )

        # 5. 保存 .npz（per-segment embeddings）
        if all_embeddings:
            save_dict = {}
            for key, embs in all_embeddings.items():
                if len(embs) == 1:
                    save_dict[key] = embs[0]
                else:
                    save_dict[key] = np.stack(embs)
            np.savez(str(emb_dir / "local_speaker_embeddings.npz"), **save_dict)
            logger.info(
                "SegmentEmbeddingExtractorStage: saved %d embeddings to .npz",
                len(save_dict),
            )

        # 5.5 保存 segment_embeddings.npz（每个独立提取段的 embedding）
        seg_emb_dict: dict[str, Any] = {}
        for key, embs in all_embeddings.items():
            for i, emb in enumerate(embs):
                seg_key = f"{key}_seg{i}"
                seg_emb_dict[seg_key] = emb
        if seg_emb_dict:
            np.savez(str(emb_dir / "segment_embeddings.npz"), **seg_emb_dict)
            logger.info(
                "SegmentEmbeddingExtractorStage: saved %d segment embeddings to segment_embeddings.npz",
                len(seg_emb_dict),
            )
            session.segment_embeddings_npz_path = emb_dir / "segment_embeddings.npz"

        # 6. 去重 overlap debug 记录（按 (chunk_idx, local_speaker) 保留首个）
        #    Historical bug: old code path could produce duplicate records with
        #    floating-point imprecision in raw_duration (e.g. 68.43 vs 68.43000000000002).
        dedup_seen: set[tuple[int, int | str]] = set()
        unique_records: list[dict[str, Any]] = []
        for rec in overlap_debug_records:
            dk = (rec["chunk_idx"], rec["local_speaker"])
            if dk not in dedup_seen:
                dedup_seen.add(dk)
                unique_records.append(rec)
            else:
                logger.warning(
                    "SegmentEmbeddingExtractorStage: duplicate debug record for chunk=%s speaker=%s, keeping first",
                    rec["chunk_idx"],
                    rec["local_speaker"],
                )

        # 7. 回写 chunks 到 session
        for chunk in chunks:
            chunk["embedding_path"] = str(emb_dir / "local_speaker_embeddings.npz")
            chunk["index_path"] = str(emb_dir / "local_speaker_index.json")
        session.chunks = chunks

        # 8. 写回 aggregated / short / index / debug 到 session（供下游 stage + materialize）
        session.local_speaker_aggregated = aggregated
        session.short_speakers = [s.to_dict() for s in short_list]
        session.speaker_index = speaker_index
        session.overlap_debug_records = unique_records

        logger.info(
            "SegmentEmbeddingExtractorStage: %d embeddings saved, %d short speakers",
            total_saved,
            len(short_list),
        )
        session.mark_stage_completed(self.stage_name)
        return session

    def materialize_to_disk(self, session: SessionData) -> None:
        """落盘 05_embeddings/ 4 个 JSON（从 session 派生）。

        2 个 npz（local_speaker_embeddings.npz / segment_embeddings.npz）
        已在 run() 中写入（文档化偏差：大二进制文件不从 session 派生）。

        Args:
            session: SessionData（读 meeting_dir / local_speaker_aggregated /
                short_speakers / speaker_index / overlap_debug_records）
        """
        if not session.local_speaker_aggregated:
            return
        if session.meeting_dir is None:
            return  # 纯内存 session（N4）：无目录，跳过磁盘物化

        emb_dir = Path(session.meeting_dir) / "05_embeddings"
        emb_dir.mkdir(parents=True, exist_ok=True)

        # local_speaker_aggregated.json
        agg_path = emb_dir / "local_speaker_aggregated.json"
        agg_path.write_text(
            json.dumps(session.local_speaker_aggregated, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("SegmentEmbeddingExtractorStage: saved aggregated to %s", agg_path)

        # short_speakers.json
        short_path = emb_dir / "short_speakers.json"
        short_path.write_text(
            json.dumps(session.short_speakers, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info(
            "SegmentEmbeddingExtractorStage: saved %d short speakers to %s",
            len(session.short_speakers),
            short_path,
        )

        # local_speaker_index.json
        index_path = emb_dir / "local_speaker_index.json"
        index_path.write_text(
            json.dumps(session.speaker_index, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("SegmentEmbeddingExtractorStage: saved index.json")

        # overlap_removal_debug.json（仅当 records 非空）
        records = session.overlap_debug_records
        if records:
            total_speakers = len(records)
            skipped_speakers = len(session.short_speakers)
            avg_clean_ratio = (
                sum(r["clean_duration"] / max(r["raw_duration"], 1e-8) for r in records) / total_speakers
                if total_speakers > 0
                else 0.0
            )
            debug_data = {
                "records": records,
                "summary": {
                    "total_speakers": total_speakers,
                    "skipped_speakers": skipped_speakers,
                    "avg_clean_ratio": round(avg_clean_ratio, 4),
                },
            }
            debug_path = emb_dir / "overlap_removal_debug.json"
            debug_path.write_text(
                json.dumps(debug_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info(
                "Overlap removal debug: %d speakers, %d skipped, avg clean ratio=%.2f",
                total_speakers,
                skipped_speakers,
                avg_clean_ratio,
            )

    @staticmethod
    def _load_audio(session: SessionData) -> AudioInput:
        """从 session.audio_path 加载音频。

        Args:
            session: SessionData

        Returns:
            AudioInput

        Raises:
            ValueError: session.audio_path 缺失
        """
        if session.audio_path is None:
            raise ValueError("session 中缺少 audio_path")
        return load_audio(str(session.audio_path))

    # ================================================================
    # 新决策树核心逻辑
    # ================================================================

    def _process_group(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        segments: list[dict],
        chunk_idx: int,
        local_speaker: int | str,
        chunk_speaker_intervals: dict[tuple[int, int | str], list[tuple[float, float]]],
        emb_dim: int | None,
    ) -> _GroupResult:
        """对一组 segment 执行新决策树。

        Args:
            waveform: 完整音频波形
            sample_rate: 采样率
            segments: 同一 (chunk_idx, local_speaker) 的 MOSS segments
            chunk_idx: chunk 索引
            local_speaker: 局部 speaker 标签
            chunk_speaker_intervals: {(ci, ls): [(t0, t1), ...]}
            emb_dim: 当前已推断的嵌入维度

        Returns:
            _GroupResult 包含嵌入列表和决策信息
        """
        # --- Step 1: 去重叠 ---
        other_intervals: list[tuple[float, float]] = []
        if self.overlap_removal_cfg.enabled and chunk_speaker_intervals:
            for (ci, ls), intervals in chunk_speaker_intervals.items():
                if ci == chunk_idx and ls != local_speaker:
                    other_intervals.extend(intervals)

        # 合并其他 speaker 的区间（去重叠前先去重）
        if other_intervals:
            other_intervals = merge_intervals(other_intervals, gap_tolerance=0.1)

        clean_intervals: list[tuple[float, float]] = []
        raw_intervals: list[tuple[float, float]] = []
        raw_dur = 0.0
        for seg in segments:
            t0 = seg["_t0_abs"]
            t1 = seg["_t1_abs"]
            raw_dur += t1 - t0
            raw_intervals.append((t0, t1))
            if other_intervals:
                sub = subtract_intervals((t0, t1), other_intervals)
                # 过滤 < min_clean_duration 的区间
                sub = [(s, e) for s, e in sub if (e - s) >= self.overlap_removal_cfg.min_clean_duration]
                clean_intervals.extend(sub)
            else:
                clean_intervals.append((t0, t1))

        # 合并同 speaker 的 clean 区间
        clean_intervals = merge_intervals(clean_intervals, gap_tolerance=0.05)
        clean_total_dur = sum(e - s for s, e in clean_intervals)

        # --- Step 2: 短时长判断 ---
        if clean_total_dur < self.min_segment_duration:
            # Fallback：clean 不足但 raw 足够时，用原始 interval（含重叠部分）提取
            if raw_dur >= self.min_segment_duration and other_intervals:
                logger.info(
                    "Chunk %d speaker %s: clean=%.1fs < min=%.1f, fallback to raw=%.1fs",
                    chunk_idx,
                    local_speaker,
                    clean_total_dur,
                    self.min_segment_duration,
                    raw_dur,
                )
                # 用 raw_intervals 作为 fallback（与 clean_intervals 相同的路径处理）
                fallback_intervals = merge_intervals(raw_intervals, gap_tolerance=0.05)
                return _GroupResult(
                    embs=[],  # embs 由下游 _process_normal/rule3 填充
                    clean_duration=raw_dur,
                    raw_duration=raw_dur,
                    skip=False,
                    skip_reason=None,
                    quality="fallback",
                    tree_path="fallback_overlap",
                    fallback_intervals=fallback_intervals,
                    emb_dim=emb_dim,
                )
            return _GroupResult(
                embs=[],
                clean_duration=clean_total_dur,
                skip=True,
                skip_reason="short",
                quality="low",
                tree_path="short",
                emb_dim=emb_dim,
            )

        # --- Step 3: 独立 6s 段检测 ---
        independent_segs = [(s, e) for s, e in clean_intervals if (e - s) >= self.independent_segment_min_duration]

        # --- Step 4: 规则 3 判断 ---
        if (
            len(independent_segs) >= self.rule3_min_independent
            and len(segments) > 1  # 至少 2 个原始 segment 才算是"分散"
        ):
            # 计算时间跨度（从第一个 clean interval 到最后一个）
            span_start = clean_intervals[0][0]
            span_end = clean_intervals[-1][1]
            chunk_dur = segments[0].get("_chunk_dur", span_end - span_start)
            span_ratio = (span_end - span_start) / max(chunk_dur, 1e-8)

            if span_ratio >= self.rule3_span_ratio:
                # 规则 3 触发：分散场景
                return self._process_rule3(
                    waveform=waveform,
                    sample_rate=sample_rate,
                    clean_intervals=clean_intervals,
                    independent_segs=independent_segs,
                    chunk_dur=chunk_dur,
                    local_speaker=local_speaker,
                    emb_dim=emb_dim,
                )

        # --- Step 5: 普通路径 ---
        return self._process_normal(
            waveform=waveform,
            sample_rate=sample_rate,
            clean_intervals=clean_intervals,
            raw_dur=raw_dur,
            segments=segments,
            emb_dim=emb_dim,
        )

    def _process_rule3(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        clean_intervals: list[tuple[float, float]],
        independent_segs: list[tuple[float, float]],
        chunk_dur: float,
        local_speaker: int | str,
        emb_dim: int | None,
    ) -> _GroupResult:
        """规则 3 处理：分散场景。

        - 分散场景：时间轴均匀取 3 段，每段独立提取 + 平均
        - 集中场景：取最长 1 段
        """
        embs: list[np.ndarray] = []
        quality = "low"

        # 判断是分散还是集中
        if len(independent_segs) >= self.rule3_min_independent:
            # 分散场景：从独立段中选取
            # 按长度排序，取最长的 N 段
            sorted_segs = sorted(independent_segs, key=lambda x: x[1] - x[0], reverse=True)
            select_count = min(self.rule3_min_independent, len(sorted_segs))
            selected = sorted_segs[:select_count]
        else:
            # 集中场景：取最长 1 段
            if independent_segs:
                longest = max(independent_segs, key=lambda x: x[1] - x[0])
                selected = [longest]
            else:
                selected = []

        for s, e in selected:
            seg_embs = self._extract_from_intervals(
                waveform=waveform,
                sample_rate=sample_rate,
                intervals=[(s, e)],
                emb_dim=emb_dim,
            )
            emb_dim = seg_embs.emb_dim
            embs.extend(seg_embs.embs)

        if embs:
            clean_dur = sum(e - s for s, e in selected)
            if len(embs) >= 3:
                quality = "high"
            elif len(embs) >= 2:
                quality = "medium"
            else:
                quality = "low"

        return _GroupResult(
            embs=embs,
            clean_duration=clean_dur if embs else 0.0,
            skip=False,
            quality=quality,
            tree_path=f"rule3_disperse({len(selected)} segs)",
            emb_dim=emb_dim,
        )

    def _process_normal(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        clean_intervals: list[tuple[float, float]],
        raw_dur: float,
        segments: list[dict],
        emb_dim: int | None,
    ) -> _GroupResult:
        """普通路径处理。

        - DIRECT_EXTRACT_MIN <= clean_total_dur <= DIRECT_EXTRACT_MAX：直接整段提取
        - clean_total_dur > DIRECT_EXTRACT_MAX：拼接 + silence_pad_ms + 切分
        - MIN_SEGMENT_DUR <= clean_total_dur < DIRECT_EXTRACT_MIN：直接提取，标记 short_medium
        """
        embs: list[np.ndarray] = []
        clean_total_dur = sum(e - s for s, e in clean_intervals)
        quality = "low"

        if clean_total_dur >= self.direct_extract_min and clean_total_dur <= self.direct_extract_max:
            # 直接整段提取
            result = self._extract_from_intervals(
                waveform=waveform,
                sample_rate=sample_rate,
                intervals=clean_intervals,
                emb_dim=emb_dim,
            )
            # 多个 clean 区间各自 < min_segment_duration 时，逐个提取会被跳过；
            # 用拼接路径兜底（总时长已满足 min）。
            if not result.embs and len(clean_intervals) > 1:
                result = self._extract_split_long(
                    waveform=waveform,
                    sample_rate=sample_rate,
                    clean_intervals=clean_intervals,
                    emb_dim=result.emb_dim,
                )
            emb_dim = result.emb_dim
            embs = result.embs

        elif clean_total_dur > self.direct_extract_max:
            # 拼接 + 切分
            result = self._extract_split_long(
                waveform=waveform,
                sample_rate=sample_rate,
                clean_intervals=clean_intervals,
                emb_dim=emb_dim,
            )
            emb_dim = result.emb_dim
            embs = result.embs

        else:
            # MIN_SEGMENT_DUR <= clean_total_dur < DIRECT_EXTRACT_MIN
            # 直接提取，标记 short_medium
            result = self._extract_from_intervals(
                waveform=waveform,
                sample_rate=sample_rate,
                intervals=clean_intervals,
                emb_dim=emb_dim,
            )
            if not result.embs and len(clean_intervals) > 1:
                result = self._extract_split_long(
                    waveform=waveform,
                    sample_rate=sample_rate,
                    clean_intervals=clean_intervals,
                    emb_dim=result.emb_dim,
                )
            emb_dim = result.emb_dim
            embs = result.embs
            quality = "short_medium"

        if embs:
            if clean_total_dur >= 10.0:
                quality = "high" if quality not in ("short_medium",) else "medium"
            elif clean_total_dur >= 3.0:
                quality = "medium" if quality not in ("short_medium",) else "short_medium"

        return _GroupResult(
            embs=embs,
            clean_duration=clean_total_dur,
            skip=False,
            quality=quality,
            tree_path=(
                "direct"
                if (clean_total_dur >= self.direct_extract_min and clean_total_dur <= self.direct_extract_max)
                else ("split_long" if clean_total_dur > self.direct_extract_max else "short_medium")
            ),
            emb_dim=emb_dim,
        )

    def _extract_from_intervals(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        intervals: list[tuple[float, float]],
        emb_dim: int | None,
    ) -> _ExtractResult:
        """从指定区间提取 embedding。

        Args:
            waveform: 完整音频波形
            sample_rate: 采样率
            intervals: [(t0, t1), ...] 绝对时间区间
            emb_dim: 当前已推断的嵌入维度

        Returns:
            _ExtractResult 包含提取的 embedding 列表
        """
        embs: list[np.ndarray] = []

        for s, e in intervals:
            dur = e - s
            if dur < 0.05:
                continue

            s_sample = int(s * sample_rate)
            e_sample = int(e * sample_rate)
            if e_sample <= s_sample:
                continue

            seg_audio = waveform[s_sample:e_sample]
            if len(seg_audio) == 0:
                continue

            # 判断是否需要 VAD 切分（单段 > max_segment_duration 等效检查）
            seg_dur_s = dur
            if seg_dur_s > 15.0:
                # 超长段：VAD 切分
                vad_result = self._vad_split(seg_audio, sample_rate, s)
                for vs, ve in vad_result.intervals:
                    sub_dur = ve - vs
                    if sub_dur < self.min_segment_duration:
                        continue
                    sub_s = int(vs * sample_rate)
                    sub_e = int(ve * sample_rate)
                    sub_audio = waveform[sub_s:sub_e]
                    if len(sub_audio) > 0:
                        emb = self._extract_single(seg_audio=sub_audio, dur=sub_dur)
                        if emb is not None:
                            embs.append(emb)
            else:
                emb = self._extract_single(seg_audio=seg_audio, dur=seg_dur_s)
                if emb is not None:
                    embs.append(emb)

        if emb_dim is None and embs:
            emb_dim = len(embs[0])

        return _ExtractResult(embs=embs, emb_dim=emb_dim)

    def _extract_split_long(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        clean_intervals: list[tuple[float, float]],
        emb_dim: int | None,
    ) -> _ExtractResult:
        """长片段处理：拼接 + silence_pad_ms + 切分。

        将所有 clean 区间拼接成一个连续音频（区间间插入静音），
        然后按 split_target_duration 切分。
        """
        # 1. 拼接所有区间，中间插入静音
        pad_samples = int(self.silence_pad_ms * sample_rate / 1000)
        total_clean = sum(e - s for s, e in clean_intervals)
        if total_clean < self.min_segment_duration:
            return _ExtractResult(embs=[], emb_dim=emb_dim)

        # 先提取所有子段（避免 float 舍入导致 pre-alloc 大小不匹配）
        slices: list[np.ndarray] = []
        for s, e in clean_intervals:
            raw = waveform[int(s * sample_rate) : int(e * sample_rate)]
            if len(raw) > 0:
                slices.append(raw)

        if not slices:
            return _ExtractResult(embs=[], emb_dim=emb_dim)

        # 计算拼接后总长度（基于实际 slice 长度）
        data_total = sum(len(sl) for sl in slices)
        pad_total = pad_samples * (len(slices) - 1)
        total_samples = data_total + pad_total
        if total_samples <= 0:
            return _ExtractResult(embs=[], emb_dim=emb_dim)

        joined = np.zeros(total_samples, dtype=waveform.dtype)
        offset = 0

        for i, sl in enumerate(slices):
            joined[offset : offset + len(sl)] = sl
            offset += len(sl)

            # 插入静音（最后一个区间后不插）
            if i < len(slices) - 1:
                joined[offset : offset + pad_samples] = 0.0
                offset += pad_samples

        # 2. 按 split_target_duration 切分
        target_samples = int(self.split_target_duration * sample_rate)
        step = target_samples  # 不重叠切分
        embs: list[np.ndarray] = []

        t = 0
        while t + target_samples < len(joined):
            chunk_audio = joined[t : t + target_samples]
            if len(chunk_audio) >= int(self.min_segment_duration * sample_rate):
                emb = self._extract_single(seg_audio=chunk_audio, dur=self.split_target_duration)
                if emb is not None:
                    embs.append(emb)
            t += step

        # 处理尾部（如果剩余 >= min_segment_duration）
        remaining = len(joined) - t
        if remaining >= int(self.min_segment_duration * sample_rate):
            chunk_audio = joined[t:]
            emb = self._extract_single(seg_audio=chunk_audio, dur=remaining / sample_rate)
            if emb is not None:
                embs.append(emb)

        if emb_dim is None and embs:
            emb_dim = len(embs[0])

        return _ExtractResult(embs=embs, emb_dim=emb_dim)

    def _vad_split(
        self,
        seg_audio: np.ndarray,
        sample_rate: int,
        t0_offset: float,
    ) -> _VadSplitResult:
        """使用 Silero VAD 将长片段切分为子段。

        Args:
            seg_audio: 长片段音频波形
            sample_rate: 采样率
            t0_offset: 片段起始绝对时间

        Returns:
            _VadSplitResult 包含子段区间列表
        """
        model = _get_silero_vad_model()
        if model is None:
            return _VadSplitResult(intervals=[])

        try:
            import torch  # type: ignore
            from silero_vad import get_speech_timestamps  # type: ignore

            wav_tensor = torch.from_numpy(seg_audio.astype(np.float32))

            min_speech_ms = int(self.min_segment_duration * 1000)
            timestamps = get_speech_timestamps(
                wav_tensor,
                model,
                sampling_rate=sample_rate,
                threshold=0.3,
                min_speech_duration_ms=min_speech_ms,
                min_silence_duration_ms=300,
                return_seconds=True,
            )

            if not timestamps:
                # VAD 未检测到语音，回退到固定长度切分
                return self._fixed_length_split(seg_audio, sample_rate, t0_offset)

            # 转换为绝对时间
            intervals: list[tuple[float, float]] = []
            for ts in timestamps:
                # Silero 在 return_seconds=True 时已返回秒，不可再除以 sample_rate
                sub_start = t0_offset + float(ts["start"])
                sub_end = t0_offset + float(ts["end"])
                sub_dur = sub_end - sub_start
                if sub_dur >= self.min_segment_duration:
                    intervals.append((sub_start, sub_end))

            return _VadSplitResult(intervals=intervals)

        except Exception:
            logger.warning("VAD split failed, returning empty", exc_info=True)
            return _VadSplitResult(intervals=[])

    def _fixed_length_split(
        self,
        seg_audio: np.ndarray,
        sample_rate: int,
        t0_offset: float,
    ) -> _VadSplitResult:
        """固定长度切分（VAD 不可用时的回退）。"""
        total_dur = len(seg_audio) / sample_rate
        overlap = max(1.0, self.split_target_duration * 0.2)
        step = self.split_target_duration - overlap

        intervals: list[tuple[float, float]] = []
        t = 0.0
        while t < total_dur:
            sub_start = t0_offset + t
            sub_end = min(t0_offset + t + self.split_target_duration, t0_offset + total_dur)
            if sub_end - sub_start >= self.min_segment_duration:
                intervals.append((sub_start, sub_end))
            t += step
            if t >= total_dur:
                break

        return _VadSplitResult(intervals=intervals)

    def _extract_single(
        self,
        seg_audio: np.ndarray,
        dur: float,
    ) -> np.ndarray | None:
        """从单个音频片段提取 embedding。

        Args:
            seg_audio: 音频波形（1D numpy array）
            dur: 时长（秒）

        Returns:
            L2 归一化后的 embedding，失败返回 None
        """
        if dur < self.min_segment_duration:
            return None

        try:
            emb = self.service.extract(seg_audio.astype(np.float32))
        except Exception:
            logger.warning("Embedding extract failed, skipping", exc_info=True)
            return None

        if emb is None or len(emb) == 0:
            return None

        return self.service.normalize(emb)

    # ================================================================
    # 辅助方法
    # ================================================================

    @staticmethod
    def _get_waveform(audio: Any) -> np.ndarray:
        """从 AudioInput 提取波形。"""
        raw = None
        if hasattr(audio, "waveform"):
            raw = audio.waveform
        elif isinstance(audio, dict) and "waveform" in audio:
            raw = audio["waveform"]
        else:
            raise ValueError("audio 中缺少 waveform")
        return np.asarray(raw, dtype=np.float32)

    @staticmethod
    def _get_sample_rate(audio: Any) -> int:
        """获取采样率。"""
        if hasattr(audio, "sample_rate"):
            return audio.sample_rate
        if isinstance(audio, dict) and "sample_rate" in audio:
            return audio["sample_rate"]
        return 16000

    @staticmethod
    def _compute_consistency(embs: list[np.ndarray]) -> float:
        """计算组内一致性：pairwise cosine similarity 均值。

        与 quality/proxy_metrics.py 的 confusion_proxy_inconsistency 内部逻辑一致。

        Args:
            embs: 归一化后的 embedding 列表

        Returns:
            平均 pairwise cosine 相似度 [0.0, 1.0]，单元素返回 1.0
        """
        n = len(embs)
        if n <= 1:
            return 1.0

        sims: list[float] = []
        for i in range(n):
            for j in range(i + 1, n):
                sims.append(float(np.dot(embs[i], embs[j])))
        return float(np.mean(sims))

    @staticmethod
    def _classify_quality(total_dur: float, consistency: float) -> str:
        """质量分层。

        Args:
            total_dur: 总语音时长（秒）
            consistency: 一致性（pairwise cosine 均值）

        Returns:
            "high" | "medium" | "low"
        """
        if total_dur >= QUALITY_HIGH_DUR and consistency >= QUALITY_HIGH_CONSISTENCY:
            return "high"
        elif total_dur >= QUALITY_MEDIUM_DUR or consistency >= QUALITY_MEDIUM_CONSISTENCY:
            return "medium"
        else:
            return "low"


# ============================================================
# 内部数据类
# ============================================================


@dataclass
class _GroupResult:
    """_process_group 返回值。"""

    embs: list[np.ndarray]
    clean_duration: float
    skip: bool = False
    skip_reason: str | None = None
    quality: str = "low"
    tree_path: str = ""
    emb_dim: int | None = None
    consistency: float = 0.0  # 组内 pairwise cosine 均值
    raw_duration: float = 0.0  # fallback 时的原始总时长
    fallback_intervals: list[tuple[float, float]] | None = None  # fallback 用的原始区间


# ============================================================
# 质量阈值常量
# ============================================================

QUALITY_HIGH_DUR: float = 10.0  # high quality 最短时长
QUALITY_HIGH_CONSISTENCY: float = 0.75  # high quality 最低一致性
QUALITY_MEDIUM_DUR: float = 3.0  # medium quality 最短时长
QUALITY_MEDIUM_CONSISTENCY: float = 0.60  # medium quality 最低一致性


@dataclass
class _ExtractResult:
    """_extract_from_intervals / _extract_split_long 返回值。"""

    embs: list[np.ndarray]
    emb_dim: int | None = None


@dataclass
class _VadSplitResult:
    """_vad_split / _fixed_length_split 返回值。"""

    intervals: list[tuple[float, float]]
