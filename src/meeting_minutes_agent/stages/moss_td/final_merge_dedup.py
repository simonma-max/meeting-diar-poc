"""Stage 10: 最终合并去重 — cluster_mapping 更新 + 编辑距离去重

输入：session.chunks（merged）+ session.cluster_mapping + session.bridge_conflicts
输出：session.final_segments（list[Sentence]）+ session.coverage + session.split_ratio

数据流：
  chunks + cluster_mapping + bridge_conflicts → final_merge_dedup() → session
    → 08_final/ + 09_audit/（materialize_to_disk 落盘）
"""

from __future__ import annotations

import json
import logging
from typing import Any, ClassVar

import numpy as np

from meeting_minutes_agent.orchestration.stage_io import StageIO
from meeting_minutes_agent.schemas import Sentence
from meeting_minutes_agent.schemas.session import SessionData
from meeting_minutes_agent.utils.segment_time import get_end, get_start

logger = logging.getLogger(__name__)

# 编辑距离去重阈值
EDIT_DISTANCE_THRESHOLD = 0.8
# split 动作在切分点右侧的时间窗口（秒）
SPLIT_APPLY_WINDOW_SEC = 30.0


class FinalMergeDedupStage:
    """最终合并去重：应用 cluster_mapping + 桥接冲突处理 + 去重。

    流程：
    1. 更新 segment global_speaker
    2. 处理 splits
    3. 硬切重叠区去重
    4. 合并同 speaker 连续片段
    5. 输出 final_transcript.json + id_mapping_trace.json + audit files
    """

    stage_name = "final_merge_dedup"
    config_section_name = "output"

    io: ClassVar[StageIO] = StageIO(
        depends_on=("bridge_validation",),
        output_fields=("final_segments", "coverage", "split_ratio"),
        required_output_fields=("final_segments",),
    )

    def __init__(self, cfg: Any = None):
        self.cfg = cfg
        logger.info("FinalMergeDedupStage init")

    def run(self, session: SessionData, config: Any) -> SessionData:
        """执行最终合并去重。

        Args:
            session: SessionData（读 chunks / merged_segments / cluster_mapping /
                bridge_conflicts / short_speakers / audio_duration；写 final_segments /
                coverage / split_ratio）
            config: AppConfig（读 output 段）

        Returns:
            session（final_segments 已写回为 list[Sentence]，stage 已标记完成）
        """
        section = getattr(config, self.config_section_name, None)

        # Phase 6: 兼容 merged_segments（merge_adjacent_segments 的输出）。
        # 迁移后 merge_adjacent_segments 原地修改 session.chunks（moss_segments 已合并），
        # 因此 session.chunks 本身即为合并后结果；merged_segments 为兼容字段（当前管线不填充）。
        if session.merged_segments:
            chunks = session.merged_segments
        else:
            chunks = session.chunks

        if not chunks:
            logger.warning("FinalMergeDedupStage: 无输入 chunks，跳过")
            session.mark_stage_completed(self.stage_name)
            return session

        # 2. 全局 speaker 映射（单一来源：session，不读跨 stage 磁盘产物）
        # Bug #3 已根治：直接读 session.cluster_mapping（bridge_validation 已原地更新），
        # 不再从磁盘读 bridge 的 18-key mapping 覆盖 layer2 完整 mapping。
        cluster_mapping: dict[str, str] = dict(session.cluster_mapping)
        if not cluster_mapping:
            logger.warning("FinalMergeDedupStage: cluster_mapping 为空（layer2_cluster 未产出）")

        # 3. 桥接冲突（单一来源：session.bridge_conflicts，不读跨 stage 磁盘产物）
        # H2：bridge.enabled=false 时只保留诊断，不得改变 final 说话人标签。
        bridge_section = getattr(config, "bridge", None)
        bridge_enabled = bool(getattr(bridge_section, "enabled", False)) if bridge_section is not None else False
        conflicts = session.bridge_conflicts or {}
        splits: list[dict] = list(conflicts.get("splits", [])) if bridge_enabled else []
        merges: list[dict] = (
            list(conflicts.get("merges", [])) if bridge_enabled else []
        )  # merge 记录（含 split_time，供时间窗口过滤）
        if not bridge_enabled and (conflicts.get("splits") or conflicts.get("merges")):
            logger.info(
                "FinalMergeDedupStage: bridge.enabled=false，忽略 %d splits / %d merges（仅诊断）",
                len(conflicts.get("splits", []) or []),
                len(conflicts.get("merges", []) or []),
            )

        # 4. 加载 short_speakers，构建 short_lookup（Phase 6 新增）
        short_speakers = session.short_speakers
        short_lookup: set[str] = set()
        for entry in short_speakers:
            chunk_id = entry.get("chunk_id", entry.get("chunk_idx", 0))
            local_spk = entry.get("local_speaker", "")
            short_lookup.add(f"{chunk_id}:{local_spk}")
        logger.info(
            "FinalMergeDedupStage: loaded %d short_speakers, short_lookup size=%d",
            len(short_speakers),
            len(short_lookup),
        )

        # 5. 收集所有 segments
        all_segments: list[dict[str, Any]] = []
        id_mapping_trace: list[dict[str, Any]] = []

        for chunk in chunks:
            chunk_idx = chunk["idx"]
            chunk_start = chunk.get("start", 0.0)
            segments = chunk.get("moss_segments", [])

            for seg_idx, seg in enumerate(segments):
                local_speaker = seg.get("speaker_id")
                if local_speaker is None:
                    continue

                # 构建 key 查找映射
                key = f"{chunk_idx}:{local_speaker}"
                global_speaker = cluster_mapping.get(key, f"S{local_speaker:02d}")

                # Phase 6: 标记 speaker_type（short / unassigned / global）
                if key in short_lookup:
                    speaker_type = "short"
                elif key not in cluster_mapping:
                    speaker_type = "unassigned"
                else:
                    speaker_type = "global"

                # 记录映射（per-segment 完整链路）
                segment_uid = f"c{chunk_idx}_s{seg_idx}"
                formatted_local = f"S{local_speaker:02d}"
                trace_entry = {
                    "segment_uid": segment_uid,
                    "original": {
                        "chunk": chunk_idx,
                        "local": formatted_local,
                        "start": round(chunk_start + get_start(seg), 3),
                        "end": round(chunk_start + get_end(seg), 3),
                    },
                    "stage_1_layer1": {"action": "none"},
                    "stage_2_layer2": {"action": "none"},
                    "stage_3_bridge": {"action": "none"},
                    "stage_4_final": {"action": "none"},
                    "final": {"global_speaker": global_speaker},
                }

                # 记录 cluster_mapping 变更
                if key != global_speaker:
                    trace_entry["stage_2_layer2"] = {
                        "action": "cluster_assign",
                        "from": key,
                        "to": global_speaker,
                    }
                    id_mapping_trace.append(
                        {
                            "type": "cluster_mapping",
                            "original": key,
                            "mapped": global_speaker,
                            "chunk_idx": chunk_idx,
                            "local_speaker": local_speaker,
                        }
                    )

                # 经 segment_time helper 读取（start/end 优先，fallback 旧字段 t0_ms/t1_ms）
                start_abs = chunk_start + get_start(seg)
                end_abs = chunk_start + get_end(seg)

                all_segments.append(
                    {
                        "idx": len(all_segments),
                        "start": round(start_abs, 3),
                        "end": round(end_abs, 3),
                        "text": seg.get("text", ""),
                        "global_speaker": global_speaker,
                        "source_chunk": chunk_idx,
                        "source_local": f"S{local_speaker:02d}",
                        "source_segment_idx": seg_idx,
                        "speaker_type": speaker_type,
                        "repair_history": [],
                        "confidence": seg.get("confidence", 1.0),
                    }
                )

        # chunk idx → 逻辑父 chunk idx（M2 子 chunk 存在时用于 split 左右侧判定）
        source_parent: dict[int, int] = {c["idx"]: int(c.get("parent_chunk_idx", c["idx"])) for c in chunks}

        # 5. 处理 splits（更新 global_speaker + trace）
        # M4：split 只作用于切分点右侧 chunk（parent >= split_idx+1）且 split_time+window 内，
        # 不再用 abs(start - split_time) 误改切分点左侧片段。
        for split in splits:
            original_cluster = split.get("original_cluster")
            new_cluster = split.get("new_cluster")
            split_time = split.get("split_time")
            split_idx = split.get("split_idx")

            if original_cluster is None or new_cluster is None:
                continue

            if split_time is None:
                logger.warning(
                    "FinalMergeDedupStage: split action missing split_time (split_idx=%s), skipping",
                    split_idx,
                )
                continue

            try:
                right_parent = int(split_idx) + 1 if split_idx is not None else None
            except (TypeError, ValueError):
                right_parent = None

            affected_count = 0
            for seg in all_segments:
                if seg["global_speaker"] != original_cluster:
                    continue
                source_chunk = seg.get("source_chunk")
                seg_parent = source_parent.get(int(source_chunk)) if source_chunk is not None else None
                if right_parent is not None:
                    if seg_parent is None or int(seg_parent) < right_parent:
                        continue
                else:
                    # 旧 artifact 无 split_idx：退化为时间右半区
                    if seg["start"] < split_time:
                        continue
                if seg["start"] >= split_time + SPLIT_APPLY_WINDOW_SEC:
                    continue
                seg["global_speaker"] = new_cluster
                seg["repair_history"].append(
                    {
                        "stage": "bridge_split",
                        "from": original_cluster,
                        "to": new_cluster,
                        "split_time": split_time,
                        "seg_start": seg["start"],
                    }
                )
                affected_count += 1

            logger.info(
                "FinalMergeDedupStage: split applied at split_idx=%s, "
                "split_time=%.1f, window=[%.1f, %.1f], affected=%d segments",
                split_idx,
                split_time,
                split_time,
                split_time + SPLIT_APPLY_WINDOW_SEC,
                affected_count,
            )

        # 5.5 处理 merges（M4：merge 为全局簇合并，作用于整个 target_cluster）
        for merge_record in merges:
            target_cluster = merge_record.get("target_cluster")
            merged_into = merge_record.get("merged_into")

            if target_cluster is None or merged_into is None:
                continue

            affected_count = 0
            for seg in all_segments:
                if seg["global_speaker"] != target_cluster:
                    continue
                seg["global_speaker"] = merged_into
                seg["repair_history"].append(
                    {
                        "stage": "bridge_merge",
                        "from": target_cluster,
                        "to": merged_into,
                        "split_time": merge_record.get("split_time"),
                        "bridge_sim": merge_record.get("bridge_sim"),
                        "cluster_sim": merge_record.get("cluster_sim"),
                    }
                )
                affected_count += 1

            logger.info(
                "FinalMergeDedupStage: merge applied globally at split_idx=%s, "
                "target=%s → merged_into=%s, affected=%d segments",
                merge_record.get("split_idx", 0),
                target_cluster,
                merged_into,
                affected_count,
            )

        # 6. 按时间排序
        all_segments.sort(key=lambda s: s["start"])

        # 7. 分离 short speaker segments（不参与去重/合并，Phase 6 新增）
        short_segments: list[dict[str, Any]] = []
        non_short_segments: list[dict[str, Any]] = []
        for seg in all_segments:
            if seg.get("speaker_type") == "short":
                short_segments.append(seg)
            else:
                non_short_segments.append(seg)

        def _dur(segs: list[dict]) -> float:
            return sum(s["end"] - s["start"] for s in segs)

        logger.info(
            "FinalMergeDedupStage [STEP 7] before short separation: %d segs, %.1f s total duration",
            len(all_segments),
            _dur(all_segments),
        )
        logger.info(
            "FinalMergeDedupStage [STEP 7] short=%d segs, %.1f s | non_short=%d segs, %.1f s",
            len(short_segments),
            _dur(short_segments),
            len(non_short_segments),
            _dur(non_short_segments),
        )

        if short_segments:
            logger.info(
                "FinalMergeDedupStage: separated %d short segments from %d total",
                len(short_segments),
                len(all_segments),
            )

        # 8. 硬切重叠区去重（仅 non-short）
        deduped_segments = self._dedup_overlapping(non_short_segments, chunks)

        logger.info(
            "FinalMergeDedupStage [STEP 8] after _dedup_overlapping: %d segs, %.1f s total duration",
            len(deduped_segments),
            _dur(deduped_segments),
        )

        # 9. 合并同 speaker 连续片段（仅 non-short）
        # 与 merge_adjacent_segments.max_gap 同源，避免两个阶段各维护一个 gap 阈值。
        merge_section = getattr(config, "merge_adjacent_segments", None)
        merge_gap = getattr(merge_section, "max_gap", 1.0) if merge_section is not None else 1.0
        if not isinstance(merge_gap, (int, float)):
            merge_gap = 1.0
        merged_segments = self._merge_same_speaker_adjacent(
            deduped_segments,
            max_gap=float(merge_gap),
        )

        logger.info(
            "FinalMergeDedupStage [STEP 9] after _merge_same_speaker_adjacent: %d segs, %.1f s total duration",
            len(merged_segments),
            _dur(merged_segments),
        )

        # 8.5 碎片簇合并（后处理）
        # 将总时长 < fragment_duration_threshold 的碎片簇合并到时间最近的主簇。
        frag_threshold = 10.0  # 碎片阈值（秒），可被 config 覆盖
        if section:
            frag_threshold = getattr(section, "fragment_duration_threshold", frag_threshold)
        layer2_section = getattr(config, "layer2_cahc", None)
        frag_similarity_threshold = (
            getattr(layer2_section, "fragment_merge_similarity_threshold", 0.80) if layer2_section is not None else 0.80
        )
        cluster_centers = self._build_global_cluster_centers(session)

        merged_segments = self._merge_fragment_clusters(
            merged_segments,
            fragment_duration_threshold=frag_threshold,
            cluster_centers=cluster_centers,
            similarity_threshold=float(frag_similarity_threshold),
        )

        logger.info(
            "FinalMergeDedupStage [STEP 8.5] after _merge_fragment_clusters: %d segs, %.1f s total duration",
            len(merged_segments),
            _dur(merged_segments),
        )

        # 8.6 短片段时间邻近平滑（已移除）
        # _smooth_short_segments 会主动创建大量同 speaker 重叠对（486 对），
        # 其 reassignment 的收益不足以抵消重叠带来的质量损失。
        # 见 Phase 6 诊断报告：979 changes → 486 overlaps created.

        # 9. 合并 short segments（按时间排序后合并，Phase 6 新增）
        # short segments 不参与去重/合并，但需要与 processed segments 合并后统一排序
        final_segments = sorted(short_segments + merged_segments, key=lambda s: s["start"])

        logger.info(
            "FinalMergeDedupStage [FINAL] after short merge back: %d segs, %.1f s total duration",
            len(final_segments),
            _dur(final_segments),
        )

        # 10. 日志诊断（anomalies / review_list / 磁盘产物在 materialize_to_disk 中计算与落盘）
        logger.info(
            "FinalMergeDedupStage: %d segments → %d after dedup+merge (%d short preserved, %d mappings)",
            len(all_segments),
            len(final_segments),
            len(short_segments),
            len(id_mapping_trace),
        )

        # 11. N5：将 final_segments 转为 Sentence 对象（带全部 D-N5a 字段），供下游 correction / minutes 使用
        sentences: list[Sentence] = []
        for seg in final_segments:
            sentences.append(
                Sentence(
                    speaker_id=seg.get("global_speaker"),
                    start=seg.get("start"),
                    end=seg.get("end"),
                    text=seg.get("text", ""),
                    segment_ids=[],
                    chunk_idx=seg.get("source_chunk"),
                    confidence=seg.get("confidence"),
                    source_local=seg.get("source_local"),
                    source_segment_idx=seg.get("source_segment_idx"),
                    speaker_type=seg.get("speaker_type"),
                    repair_history=list(seg.get("repair_history", [])),
                )
            )
        session.final_segments = sentences

        # 12. 计算 coverage / split_ratio（QualityReporter 在 main.py 中落盘 quality_report.json）
        # audio 时长取自 session.audio_duration（SessionData 无 AudioInput 对象）
        session.coverage = self._compute_coverage(final_segments, {"duration": session.audio_duration})
        session.split_ratio = self._compute_split_ratio(final_segments)

        session.mark_stage_completed(self.stage_name)
        return session

    def materialize_to_disk(self, session: SessionData) -> None:
        """落盘 08_final/ + 09_audit/ 产物（全部从 session 派生）。

        7 个文件：final_transcript.json / final_transcript.txt / final_manifest.json /
        global_speaker_map.json / id_mapping_trace.json / anomalies.json /
        human_review_checklist.json。

        早退场景（无 chunks → final_segments 为空）：不写任何文件（保持旧行为）。

        注：final_transcript.json 中 segment 的 ``idx`` 为排序后位置（materialize 时
        enumerate），与旧实现"构建顺序（pre-sort）"存在语义偏差（已文档化）。
        """
        final_sentences = session.final_segments
        if not final_sentences:
            return

        # Sentence → 11-key dict（to_dict 输出 10 key + idx，idx = 排序后位置）
        seg_dicts: list[dict[str, Any]] = [{**s.to_dict(), "idx": i} for i, s in enumerate(final_sentences)]

        meeting_dir = session.meeting_dir
        if meeting_dir is None:
            return  # 纯内存 session（N4）：无目录，跳过磁盘物化
        final_dir = meeting_dir / "08_final"
        audit_dir = meeting_dir / "09_audit"
        final_dir.mkdir(parents=True, exist_ok=True)
        audit_dir.mkdir(parents=True, exist_ok=True)

        # 11.1 final_transcript.json（含完整结构，对齐 spec）
        total_duration = 0.0
        if seg_dicts:
            total_duration = round(seg_dicts[-1]["end"] - seg_dicts[0]["start"], 3)
        unique_speakers = sorted(set(s["global_speaker"] for s in seg_dicts))
        speakers_summary: dict[str, Any] = {}
        for spk in unique_speakers:
            spk_segs = [s for s in seg_dicts if s["global_speaker"] == spk]
            speakers_summary[spk] = {
                "total_dur": round(sum(s["end"] - s["start"] for s in spk_segs), 3),
                "segment_count": len(spk_segs),
                "first_appear": round(min(s["start"] for s in spk_segs), 3),
                "last_appear": round(max(s["end"] for s in spk_segs), 3),
            }

        transcript_path = final_dir / "final_transcript.json"
        # meeting_id: 使用会议名称而非 job hash
        meeting_id = session.meeting_name or session.job_key
        with open(transcript_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "meeting_id": meeting_id,
                    "duration": total_duration,
                    "total_speakers": len(unique_speakers),
                    "speakers": speakers_summary,
                    "segments": seg_dicts,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        # 11.2 final_transcript.txt（纯文字时间线）
        transcript_txt_path = final_dir / "final_transcript.txt"
        with open(transcript_txt_path, "w", encoding="utf-8") as f:
            f.write("=== MOSS-TD Final Transcript ===\n\n")
            current_speaker = None
            for seg in seg_dicts:
                if seg["global_speaker"] != current_speaker:
                    f.write(f"\n--- {seg['global_speaker']} ---\n")
                    current_speaker = seg["global_speaker"]
                f.write(f"[{seg['start']:.1f}s - {seg['end']:.1f}s] {seg['text']}\n")

        # 11.3 final_manifest.json（产物清单）
        manifest_path = final_dir / "final_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "stage": "final_merge_dedup",
                    "outputs": [
                        "final_transcript.json",
                        "final_transcript.txt",
                        "final_manifest.json",
                    ],
                    "stats": {
                        "total_segments": len(seg_dicts),
                        "total_speakers": len(unique_speakers),
                        "total_duration": total_duration,
                    },
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        logger.info("Final manifest written: %s", manifest_path)

        # 11.4 global_speaker_map.json（全局 speaker 映射，对齐 spec 格式）
        # 构建 {G01: {chunks, local_ids, total_dur, center_consistency}}
        global_speaker_map: dict[str, dict[str, Any]] = {}
        for spk in unique_speakers:
            spk_segs = [s for s in seg_dicts if s["global_speaker"] == spk]
            chunks_set = sorted(set(s["source_chunk"] for s in spk_segs))
            local_ids = sorted(set(f"{s['source_chunk']}.{s['source_local']}" for s in spk_segs))
            total_dur = round(sum(s["end"] - s["start"] for s in spk_segs), 3)
            # center_consistency 占位值（后续 layer2 可更新）
            center_consistency = 0.85 if len(chunks_set) > 1 else 0.70

            entry: dict[str, Any] = {
                "chunks": chunks_set,
                "local_ids": local_ids,
                "total_dur": total_dur,
                "center_consistency": center_consistency,
            }
            if len(chunks_set) == 1:
                entry["notes"] = "仅出现在单个chunk，需确认是否为真实说话人"

            global_speaker_map[spk] = entry

        map_path = final_dir / "global_speaker_map.json"
        with open(map_path, "w", encoding="utf-8") as f:
            json.dump(
                {"global_speaker_map": global_speaker_map},
                f,
                ensure_ascii=False,
                indent=2,
            )
        logger.info("Global speaker map written: %s", map_path)

        # 11.5 id_mapping_trace.json（per-segment 完整链，对齐 spec）
        trace_entries: list[dict[str, Any]] = []
        for seg in seg_dicts:
            repair_hist = seg.get("repair_history", [])
            # repair_history 是 list，提取各阶段信息
            # 当前管线可能写入的 stage 类型：
            #   "bridge_split" → Stage 9 bridge validation（stage_2_layer2）
            #   "fragment_merge" → 碎片簇合并（stage_3_bridge）
            #   "short_segment_smooth" → 短片段时间邻近平滑（stage_3_bridge）
            #   "layer1_repair" → 已废弃，但保留兼容
            stage_1 = ""
            stage_2 = ""
            stage_3 = ""
            for entry in repair_hist:
                if isinstance(entry, dict):
                    stg = entry.get("stage", "")
                    if stg == "layer1_repair":
                        stage_1 = f"{entry.get('from', '')} → {entry.get('to', '')}"
                    elif stg == "bridge_split":
                        stage_2 = f"{entry.get('from', '')} → {entry.get('to', '')}"
                    elif stg in ("fragment_merge", "short_segment_smooth"):
                        stage_3 = f"{entry.get('from', '')} → {entry.get('to', '')}"
            # Format original as S01 and final as G01
            orig_local = seg.get("source_local", "")
            try:
                orig_formatted = (
                    f"S{int(orig_local):02d}"
                    if isinstance(orig_local, (int, str)) and str(orig_local).isdigit()
                    else str(orig_local)
                )
            except (ValueError, TypeError):
                orig_formatted = str(orig_local)

            # Reconstruct segment_uid from source_chunk + source_segment_idx
            # （等价于 trace_entry 构造时的 f"c{chunk_idx}_s{seg_idx}"）
            try:
                src_chunk = seg.get("source_chunk", "")
                src_seg_idx = seg.get("source_segment_idx", "")
                segment_uid = f"c{src_chunk}_s{src_seg_idx}"
            except (ValueError, TypeError):
                segment_uid = ""
            if not segment_uid:
                # Fallback: 尝试旧版 "uid" 字段
                segment_uid = seg.get("uid", "")

            trace_entry: dict[str, Any] = {
                "segment_uid": segment_uid,
                "start": seg["start"],
                "end": seg["end"],
                "original": orig_formatted,
                "stage_1_layer1": stage_1 or "none",
                "stage_2_layer2": stage_2 or "none",
                "stage_3_bridge": stage_3 or "none",
                "final": seg["global_speaker"],
            }
            trace_entries.append(trace_entry)

        trace_path = audit_dir / "id_mapping_trace.json"
        # Spec format: top-level "trace" array only
        trace_data = {
            "trace": trace_entries,
        }
        with open(trace_path, "w", encoding="utf-8") as f:
            json.dump(trace_data, f, ensure_ascii=False, indent=2)
        logger.info("ID mapping trace written: %s (%d entries)", trace_path, len(trace_entries))

        # 审计文件（anomalies / review_list 从 seg_dicts 派生）
        anomalies = self._detect_anomalies(seg_dicts)
        review_list = self._generate_review_list(seg_dicts)

        # anomalies.json（对齐 spec：severity, message, action, summary）
        high_count = sum(1 for a in anomalies if a.get("severity") == "high")
        medium_count = sum(1 for a in anomalies if a.get("severity") == "medium")
        low_count = sum(1 for a in anomalies if a.get("severity") == "low")
        anomalies_path = audit_dir / "anomalies.json"
        with open(anomalies_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "anomalies": anomalies,
                    "count": len(anomalies),
                    "summary": {"high": high_count, "medium": medium_count, "low": low_count},
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        # human_review_checklist.json（对齐 spec：priority, target, audio_clip, review_items）
        checklist_path = audit_dir / "human_review_checklist.json"
        with open(checklist_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "review_items": review_list,
                    "count": len(review_list),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    @staticmethod
    def _dedup_overlapping(
        segments: list[dict],
        chunks: list[dict],
    ) -> list[dict]:
        """硬切重叠区去重。

        逻辑：
        1. 找出硬切点（来自 three_level_split）
        2. 对每个硬切点：prev 保留所有，next 去重
        3. 编辑距离 > 0.8 → 丢弃（重复）
        """
        if not segments:
            return segments

        # 按 chunk 分组（segment 携带 source_chunk，见 run() L177；chunk_idx 为旧字段兼容）
        chunk_groups: dict[int, list[dict]] = {}
        for seg in segments:
            chunk_idx = seg.get("source_chunk", seg.get("chunk_idx", 0))
            chunk_groups.setdefault(chunk_idx, []).append(seg)

        # M2：按 chunk 时间顺序排序（子 chunk 的唯一 idx 不等于时间顺序）
        chunk_start = {c["idx"]: c.get("start", 0.0) for c in chunks}
        sorted_chunk_indices = sorted(
            chunk_groups.keys(),
            key=lambda idx: (chunk_start.get(idx, 0.0), idx),
        )

        # 找出与前一 chunk 存在音频重叠的 chunk（硬切后下一 chunk 回退 3s，与前一 chunk 重叠）。
        # moss_raw 重建 chunk 字典时丢弃了 overlap_with_prev，故用 start/end 直接判定；
        # 需要去重的是"重叠方"（硬切后的下一 chunk），而非硬切点所在 chunk 本身。
        hard_split_points: set[int] = set()
        sorted_chunks = sorted(chunks, key=lambda c: (c.get("start", 0.0), c.get("idx", 0)))
        for i in range(1, len(sorted_chunks)):
            if sorted_chunks[i]["start"] < sorted_chunks[i - 1]["end"]:
                hard_split_points.add(sorted_chunks[i]["idx"])

        # 逐 chunk 去重
        result: list[dict] = []
        for i, chunk_idx in enumerate(sorted_chunk_indices):
            chunk_segs = chunk_groups[chunk_idx]

            # 如果是硬切点，需要与上一个 chunk 去重
            if i > 0 and chunk_idx in hard_split_points:
                prev_idx = sorted_chunk_indices[i - 1]
                prev_segs = chunk_groups[prev_idx]
                chunk_segs = FinalMergeDedupStage._dedup_against_prev(chunk_segs, prev_segs)

            result.extend(chunk_segs)

        return result

    @staticmethod
    def _dedup_against_prev(
        next_segs: list[dict],
        prev_segs: list[dict],
    ) -> list[dict]:
        """对 next_segs 与 prev_segs 进行去重。

        保留 next_segs 中 start >= overlap_end 的片段，
        重叠区的片段计算编辑距离，> 0.8 保留，<= 0.8 丢弃。
        """
        if not prev_segs:
            return next_segs

        # prev 的最后一个 segment 的 end 时间作为 overlap_end
        overlap_end = prev_segs[-1]["end"]

        kept: list[dict] = []
        in_overlap = 0
        dropped = 0
        for seg in next_segs:
            if seg["start"] >= overlap_end:
                # 不在重叠区，直接保留
                kept.append(seg)
            else:
                # 在重叠区，计算与 prev 的编辑距离
                in_overlap += 1
                best_sim = 0.0
                for prev_seg in prev_segs:
                    if prev_seg["end"] <= seg["start"]:
                        continue
                    sim = text_similarity(seg["text"], prev_seg["text"])
                    best_sim = max(best_sim, sim)

                if best_sim <= EDIT_DISTANCE_THRESHOLD:
                    kept.append(seg)  # 文本不同，保留
                else:
                    dropped += 1  # 文本相似，丢弃（重复）

        logger.info(
            "_dedup_against_prev: overlap_end=%.1f, next_segs=%d, in_overlap=%d, kept=%d, dropped=%d",
            overlap_end,
            len(next_segs),
            in_overlap,
            len(kept),
            dropped,
        )

        return kept

    @staticmethod
    def _count_same_speaker_overlaps(segments: list[dict]) -> int:
        """统计同 speaker 重叠对数量（相邻段且同一 speaker，end > 下一段 start）。

        用于诊断 _merge_same_speaker_adjacent 对重叠对的影响。
        """
        if len(segments) < 2:
            return 0
        count = 0
        for i in range(len(segments) - 1):
            if (
                segments[i]["global_speaker"] == segments[i + 1]["global_speaker"]
                and segments[i]["end"] > segments[i + 1]["start"]
            ):
                count += 1
        return count

    @staticmethod
    def _merge_same_speaker_adjacent(segments: list[dict], max_gap: float = 1.0) -> list[dict]:
        """合并同 speaker 连续片段。

        相邻 segment 如果 speaker 相同且时间连续（gap <= max_gap），
        合并文本。gap <= 0 表示重叠段，同样合并。
        max_gap 由 merge_adjacent_segments.max_gap 传入，两个阶段共用同一阈值。

        Phase 6 新增：short speaker segment 不参与合并（保持隔离）。
        """
        if not segments:
            return segments

        # Diagnostic: count overlap pairs BEFORE merge
        overlaps_before = FinalMergeDedupStage._count_same_speaker_overlaps(segments)
        logger.info(
            "_merge_same_speaker_adjacent: %d segs, %d same-speaker overlap pairs BEFORE merge",
            len(segments),
            overlaps_before,
        )

        merged: list[dict] = [dict(segments[0])]

        for seg in segments[1:]:
            prev = merged[-1]

            # 检查是否可以合并：同 speaker 且 gap <= max_gap（含重叠段 gap <= 0）
            if prev["global_speaker"] == seg["global_speaker"] and seg["start"] - prev["end"] <= max_gap:
                # 合并文本
                prev["text"] = prev["text"].rstrip() + " " + seg["text"].lstrip()
                # 重叠段合并时保留最大 end，避免缩小覆盖范围
                prev["end"] = max(prev["end"], seg["end"])
                prev["segment_count"] = prev.get("segment_count", 1) + 1
            else:
                merged.append(dict(seg))

        # Diagnostic: count overlap pairs AFTER merge
        overlaps_after = FinalMergeDedupStage._count_same_speaker_overlaps(merged)
        logger.info(
            "_merge_same_speaker_adjacent: %d segs, %d same-speaker overlap pairs AFTER merge",
            len(merged),
            overlaps_after,
        )

        return merged

    @staticmethod
    def _build_global_cluster_centers(session: SessionData) -> dict[str, np.ndarray]:
        """构建 global speaker id → 归一化簇中心的映射。

        用于碎片簇合并的相似度门槛。cluster_mapping 是 item_key → Gxx 的映射，
        session.clusters 中的 cluster.center 来自 layer2 聚类结果。
        """
        centers: dict[str, np.ndarray] = {}
        for cluster in getattr(session, "clusters", []) or []:
            items = getattr(cluster, "items", None) or []
            if not items:
                continue
            first_key = getattr(items[0], "key", None)
            global_id = session.cluster_mapping.get(first_key) if first_key is not None else None
            if not global_id or not str(global_id).startswith("G"):
                continue
            center = getattr(cluster, "center", None)
            if center is None:
                continue
            arr = np.asarray(center, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(arr))
            if norm > 1e-8:
                centers[str(global_id)] = arr / norm
        return centers

    @staticmethod
    def _merge_fragment_clusters(
        segments: list[dict],
        fragment_duration_threshold: float = 10.0,
        cluster_centers: dict[str, np.ndarray] | None = None,
        similarity_threshold: float = 0.8,
    ) -> list[dict]:
        """合并碎片簇到时间最近的主簇。

        碎片簇定义：总时长 < fragment_duration_threshold 的 speaker 簇。
        主簇定义：总时长 >= fragment_duration_threshold 的 speaker 簇。

        合并策略：对每个碎片簇，找到时间上最近的主簇，将碎片 segment 重新分配。

        Args:
            segments: 按时间排序的 segment 列表
            fragment_duration_threshold: 碎片簇时长阈值（秒）

        Returns:
            合并后的 segment 列表（原地修改）
        """
        if not segments:
            return segments

        # 1. 统计每个 speaker 的总时长和 segment 列表
        speaker_segments: dict[str, list[dict]] = {}
        for seg in segments:
            spk = seg["global_speaker"]
            speaker_segments.setdefault(spk, []).append(seg)

        # 2. 计算每个 speaker 的总时长
        speaker_dur: dict[str, float] = {}
        for spk, segs in speaker_segments.items():
            speaker_dur[spk] = sum(s["end"] - s["start"] for s in segs)

        # 3. 区分碎片簇和主簇
        # 仅 G 前缀簇可以参与碎片合并；split_/unassigned_/unknown_/Sxx fallback
        # 等非 G 标签必须保护，不能被时间邻近启发式改写。
        protected_speakers = {spk for spk in speaker_segments if not str(spk).startswith("G")}
        all_fragments = {
            spk for spk, dur in speaker_dur.items() if str(spk).startswith("G") and dur < fragment_duration_threshold
        }
        fragment_clusters = all_fragments

        if protected_speakers:
            logger.info(
                "Fragment merge: %d non-G speakers protected from merge: %s",
                len(protected_speakers),
                sorted(protected_speakers)[:10],
            )

        main_clusters = {
            spk for spk, dur in speaker_dur.items() if str(spk).startswith("G") and dur >= fragment_duration_threshold
        }

        if not fragment_clusters:
            logger.info("Fragment merge: no fragment clusters to merge")
            return segments

        def _segments_overlap(segs_a: list[dict], segs_b: list[dict]) -> bool:
            for a in segs_a:
                for b in segs_b:
                    if min(a["end"], b["end"]) > max(a["start"], b["start"]):
                        return True
            return False

        def _center_similarity(spk_a: str, spk_b: str) -> float | None:
            if cluster_centers is None:
                return None  # 老调用路径未提供 centers，保持兼容
            ca = cluster_centers.get(spk_a)
            cb = cluster_centers.get(spk_b)
            if ca is None or cb is None:
                return None
            norm = float(np.linalg.norm(ca) * np.linalg.norm(cb))
            if norm < 1e-8:
                return None
            return float(np.dot(ca, cb) / norm)

        # 4. 对每个碎片簇，找到时间最近且不重叠、相似度达标的主簇
        changes_made = 0
        for frag_spk in sorted(
            fragment_clusters,
            key=lambda spk: min(s["start"] for s in speaker_segments[spk]),
        ):
            # 找碎片簇中时间中点的 segment
            frag_segs = speaker_segments[frag_spk]
            frag_mid = sum((s["start"] + s["end"]) / 2 for s in frag_segs) / len(frag_segs)

            # 找主簇中时间最近的
            best_main_spk = None
            best_main_dist = float("inf")

            for main_spk in sorted(main_clusters):
                main_segs = speaker_segments.get(main_spk, [])
                if not main_segs:
                    continue
                # 时间重叠保护：不同说话人同时说话时不允许据此合并
                if _segments_overlap(frag_segs, main_segs):
                    continue
                # 相似度门槛：有 centers 时必须达标且两边都有 center
                if cluster_centers is not None:
                    sim = _center_similarity(frag_spk, main_spk)
                    if sim is None or sim < similarity_threshold:
                        continue
                # 计算碎片簇中点与主簇各 segment 的最近距离
                for main_seg in main_segs:
                    dist = abs(frag_mid - (main_seg["start"] + main_seg["end"]) / 2)
                    if dist < best_main_dist:
                        best_main_dist = dist
                        best_main_spk = main_spk

            if best_main_spk is None:
                continue

            # 5. 重新分配碎片 segment
            for seg in frag_segs:
                orig = seg["global_speaker"]
                seg["global_speaker"] = best_main_spk
                seg["repair_history"].append(
                    {
                        "stage": "fragment_merge",
                        "from": orig,
                        "to": best_main_spk,
                        "reason": f"fragment ({speaker_dur[frag_spk]:.1f}s < {fragment_duration_threshold}s), dist={best_main_dist:.1f}s",
                    }
                )
                changes_made += 1

            # 后续 fragment 的重叠检查需要看到已并入主簇的段
            speaker_segments.setdefault(best_main_spk, []).extend(frag_segs)
            speaker_dur[best_main_spk] = speaker_dur.get(best_main_spk, 0.0) + speaker_dur[frag_spk]

        if changes_made > 0:
            logger.info(
                "Fragment merge: %d segments merged from %d fragment clusters → main clusters",
                changes_made,
                len(fragment_clusters),
            )
        else:
            logger.info("Fragment merge: no fragment clusters to merge")

        return segments

    @staticmethod
    def _detect_anomalies(segments: list[dict]) -> list[dict]:
        """检测异常。

        异常类型：
        - 单个 segment 时长 > 30s（可能是漏分）
        - speaker 切换过于频繁（< 2s 切换）
        - 文本为空
        """
        anomalies: list[dict] = []

        for i, seg in enumerate(segments):
            dur = seg["end"] - seg["start"]

            # 长片段
            if dur > 30:
                anomalies.append(
                    {
                        "type": "long_segment",
                        "severity": "medium",
                        "message": f"Segment duration {dur:.1f}s exceeds 30s threshold",
                        "action": "Review segment for potential split",
                        "start": seg["start"],
                        "end": seg["end"],
                        "duration": round(dur, 3),
                        "speaker": seg["global_speaker"],
                        "text_preview": seg["text"][:100],
                    }
                )

            # 空文本
            if not seg.get("text", "").strip():
                anomalies.append(
                    {
                        "type": "empty_text",
                        "severity": "low",
                        "message": "Empty text in segment",
                        "action": "Check ASR output for this segment",
                        "start": seg["start"],
                        "end": seg["end"],
                        "speaker": seg["global_speaker"],
                    }
                )

            # speaker 频繁切换
            if i > 0:
                prev = segments[i - 1]
                gap = seg["start"] - prev["end"]
                if prev["global_speaker"] != seg["global_speaker"] and gap < 2.0:
                    anomalies.append(
                        {
                            "type": "rapid_speaker_switch",
                            "severity": "low",
                            "message": f"Rapid speaker switch: {prev['global_speaker']} → {seg['global_speaker']} in {gap:.1f}s",
                            "action": "Verify speaker assignment at switch point",
                            "start": prev["end"],
                            "end": seg["start"],
                            "gap": round(gap, 3),
                            "speaker_from": prev["global_speaker"],
                            "speaker_to": seg["global_speaker"],
                        }
                    )

        return anomalies

    @staticmethod
    def _generate_review_list(segments: list[dict]) -> list[dict]:
        """生成人工审核清单。

        需要人工审核的情况：
        - 异常 segment
        - 低置信 speaker 分配
        """
        checklist: list[dict] = []

        for seg in segments:
            dur = seg["end"] - seg["start"]
            # 生成描述性 target：chunk.local 格式（source_local 已含 S 前缀）
            target = f"c{seg.get('source_chunk', '?')}.{seg.get('source_local', '?')}"

            # 长片段需要审核
            if dur > 30:
                checklist.append(
                    {
                        "type": "review_long_segment",
                        "priority": "P1",
                        "target": target,
                        "audio_clip": f"[{seg['start']:.1f}s - {seg['end']:.1f}s]",
                        "start": seg["start"],
                        "end": seg["end"],
                        "speaker": seg["global_speaker"],
                        "reason": f"Duration {dur:.1f}s > 30s",
                    }
                )

            # 短片段需要审核
            if dur < 1.0:
                checklist.append(
                    {
                        "type": "review_short_segment",
                        "priority": "P2",
                        "target": target,
                        "audio_clip": f"[{seg['start']:.1f}s - {seg['end']:.1f}s]",
                        "start": seg["start"],
                        "end": seg["end"],
                        "speaker": seg["global_speaker"],
                        "reason": f"Duration {dur:.1f}s < 1s",
                    }
                )

        return checklist

    @staticmethod
    def _compute_coverage(
        segments: list[dict],
        audio: Any | None = None,
    ) -> dict[str, Any]:
        """计算转录覆盖率。

        Args:
            segments: 最终合并后的 segment 列表
            audio: 音频输入（AudioInput / dict / 含 duration 属性的对象）

        Returns:
            {
                "transcript_duration_sum": float,  # 各 segment 时长之和
                "transcript_duration_span": float,  # 首尾跨度
                "audio_duration": float | None,
                "sum_coverage_ratio": float,       # sum / audio_duration
                "span_coverage_ratio": float,      # span / audio_duration
                "per_speaker_coverage": dict[str, float],
                "warnings": list[str],
            }
        """
        if not segments:
            return {
                "transcript_duration_sum": 0.0,
                "transcript_duration_span": 0.0,
                "audio_duration": None,
                "sum_coverage_ratio": 0.0,
                "span_coverage_ratio": 0.0,
                "per_speaker_coverage": {},
                "warnings": ["No segments to compute coverage"],
            }

        # 转录总时长（sum of individual segment durations）
        transcript_sum_dur = round(sum(s["end"] - s["start"] for s in segments), 3)
        # 首尾跨度（span）
        transcript_span_dur = round(segments[-1]["end"] - segments[0]["start"], 3)
        warnings: list[str] = []

        # 音频总时长
        audio_dur = None
        if audio is not None:
            # 尝试从 audio 对象获取 duration
            if isinstance(audio, dict):
                audio_dur = audio.get("duration")
                if audio_dur is None:
                    # 尝试从 waveform + sample_rate 计算
                    waveform = audio.get("waveform")
                    sr = audio.get("sample_rate")
                    if waveform is not None and sr is not None:
                        audio_dur = round(len(waveform) / sr, 3)
            else:
                audio_dur = getattr(audio, "duration", None)
                if audio_dur is None:
                    waveform = getattr(audio, "waveform", None)
                    sr = getattr(audio, "sample_rate", None)
                    if waveform is not None and sr is not None:
                        audio_dur = round(len(waveform) / sr, 3)

        sum_coverage_ratio = round(transcript_sum_dur / audio_dur, 4) if audio_dur and audio_dur > 0 else 0.0
        span_coverage_ratio = round(transcript_span_dur / audio_dur, 4) if audio_dur and audio_dur > 0 else 0.0

        # per-speaker coverage
        per_speaker: dict[str, float] = {}
        speaker_durs: dict[str, float] = {}
        for seg in segments:
            spk = seg["global_speaker"]
            seg_dur = seg["end"] - seg["start"]
            speaker_durs.setdefault(spk, 0.0)
            speaker_durs[spk] += seg_dur

        for spk, dur in speaker_durs.items():
            per_speaker[spk] = round(dur / audio_dur, 4) if audio_dur and audio_dur > 0 else 0.0

        # 覆盖率警告
        if audio_dur and sum_coverage_ratio < 0.5:
            warnings.append(
                f"Low sum_coverage: {sum_coverage_ratio:.1%} ({transcript_sum_dur:.0f}s / {audio_dur:.0f}s)"
            )
        if transcript_span_dur == 0:
            warnings.append("Transcript duration is 0")

        return {
            "transcript_duration_sum": transcript_sum_dur,
            "transcript_duration_span": transcript_span_dur,
            "audio_duration": audio_dur,
            "sum_coverage_ratio": sum_coverage_ratio,
            "span_coverage_ratio": span_coverage_ratio,
            "per_speaker_coverage": per_speaker,
            "warnings": warnings,
        }

    @staticmethod
    def _compute_split_ratio(segments: list[dict]) -> dict[str, Any]:
        """计算 split_* speaker 占比。

        用于评估 bridge split 是否产生了异常多的碎片化 speaker。

        Args:
            segments: 最终合并后的 segment 列表

        Returns:
            {
                "split_ratio": float,
                "split_segments": int,
                "total_segments": int,
                "split_speakers": list[str],
                "warnings": list[str],
            }
        """
        total = len(segments)
        if total == 0:
            return {
                "split_ratio": 0.0,
                "split_segments": 0,
                "total_segments": 0,
                "split_speakers": [],
                "warnings": [],
            }

        split_segs = 0
        split_speakers: set[str] = set()
        for seg in segments:
            spk = seg["global_speaker"]
            if spk.startswith("split_"):
                split_segs += 1
                split_speakers.add(spk)

        ratio = round(split_segs / total, 4) if total > 0 else 0.0
        warnings: list[str] = []
        if ratio > 0.1:
            warnings.append(f"High split ratio: {ratio:.1%} ({split_segs}/{total} segments belong to split_* speakers)")

        return {
            "split_ratio": ratio,
            "split_segments": split_segs,
            "total_segments": total,
            "split_speakers": sorted(split_speakers),
            "warnings": warnings,
        }

    @staticmethod
    def _speaker_summary(segments: list[dict]) -> dict[str, Any]:
        """生成 speaker 汇总。

        Returns:
            {speaker_id: {"total_duration": float, "segment_count": int}}
        """
        summary: dict[str, dict[str, Any]] = {}

        for seg in segments:
            spk = seg["global_speaker"]
            dur = seg["end"] - seg["start"]

            if spk not in summary:
                summary[spk] = {"total_duration": 0.0, "segment_count": 0}

            summary[spk]["total_duration"] += dur
            summary[spk]["segment_count"] += 1

        # 四舍五入
        for spk, value in summary.items():
            value["total_duration"] = round(value["total_duration"], 3)

        return summary


def text_similarity(text_a: str, text_b: str) -> float:
    """计算两个文本的相似度（基于字符级编辑距离）。

    Args:
        text_a: 文本 A
        text_b: 文本 B

    Returns:
        相似度 [0, 1]，1 表示完全相同
    """
    if not text_a or not text_b:
        return 0.0

    # 简化版：使用序列匹配 ratio
    from difflib import SequenceMatcher

    return SequenceMatcher(None, text_a, text_b).ratio()
