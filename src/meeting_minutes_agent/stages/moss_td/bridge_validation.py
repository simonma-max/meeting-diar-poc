"""Stage 9: 桥接校验 — 桥接 vs 聚类冲突检测

输入：session.cluster_mapping + session.bridge_caches
输出：session.cluster_mapping 更新（仅 enabled 时）+ session.bridge_conflicts

数据流：
  cluster_mapping + bridge_caches → bridge_validation() → session
    → 07_bridge_validation/bridge_conflicts.json（materialize_to_disk 落盘）
"""

from __future__ import annotations

import json
import logging
from typing import Any, ClassVar

import numpy as np

from meeting_minutes_agent.orchestration.stage_io import StageIO
from meeting_minutes_agent.schemas.session import SessionData
from meeting_minutes_agent.utils.segment_time import get_duration

logger = logging.getLogger(__name__)

# 默认桥接校验阈值（config 未提供时使用）
_DEFAULT_BRIDGE_SIM_MERGE_THRESHOLD = 0.75
_DEFAULT_BRIDGE_SIM_SPLIT_THRESHOLD = 0.60
_DEFAULT_CLUSTER_SIM_MERGE_THRESHOLD = 0.60
_DEFAULT_CLUSTER_SIM_SPLIT_THRESHOLD = 0.75


class BridgeValidationStage:
    """桥接校验：桥接相似度 vs 聚类相似度冲突检测。

    流程：
    1. 遍历每个切分点
    2. 计算 bridge_sim 和 cluster_sim
    3. 信号一致（bridge_sim ≥ 0.75 且 cluster_sim ≥ 0.60）→ merge（可信）
    4. 信号矛盾（bridge_sim ≥ 0.75 且 cluster_sim < 0.60）→ skip（bridge 不可靠）
    5. 冲突 2：bridge_sim < 0.60 且 cluster_sim ≥ 0.75 + bridge_quality == "high" → split
    6. 输出 cluster_mapping 更新 + splits + merges 列表
    """

    stage_name = "bridge_validation"
    config_section_name = "bridge"

    io: ClassVar[StageIO] = StageIO(
        depends_on=("layer2_cluster", "bridge_cache_builder"),
        output_fields=("cluster_mapping", "bridge_conflicts"),
        required_output_fields=("bridge_conflicts",),
    )

    def __init__(self, cfg: Any = None):
        self.cfg = cfg
        logger.info("BridgeValidationStage init")

    # ── 阈值解析 ──────────────────────────────────────────────

    @staticmethod
    def _resolve_thresholds(config_section: Any) -> dict:
        """从 config_section 解析桥接校验阈值。

        旧字段 sim_threshold_merge / sim_threshold_split 已移除，只读取新字段。

        Returns:
            {bridge_sim_merge_threshold, bridge_sim_split_threshold,
             cluster_sim_merge_threshold, cluster_sim_split_threshold,
             enabled, reliability_guard_enabled, min_voice_ratio}
        """
        if config_section is None:
            return {
                "bridge_sim_merge_threshold": _DEFAULT_BRIDGE_SIM_MERGE_THRESHOLD,
                "bridge_sim_split_threshold": _DEFAULT_BRIDGE_SIM_SPLIT_THRESHOLD,
                "cluster_sim_merge_threshold": _DEFAULT_CLUSTER_SIM_MERGE_THRESHOLD,
                "cluster_sim_split_threshold": _DEFAULT_CLUSTER_SIM_SPLIT_THRESHOLD,
                "enabled": False,
                "reliability_guard_enabled": True,
                "min_voice_ratio": 0.3,
            }

        b_merge = float(getattr(config_section, "bridge_sim_merge_threshold", _DEFAULT_BRIDGE_SIM_MERGE_THRESHOLD))
        b_split = float(getattr(config_section, "bridge_sim_split_threshold", _DEFAULT_BRIDGE_SIM_SPLIT_THRESHOLD))

        c_merge = getattr(config_section, "cluster_sim_merge_threshold", None)
        if c_merge is None:
            c_merge = _DEFAULT_CLUSTER_SIM_MERGE_THRESHOLD
        else:
            c_merge = float(c_merge)

        c_split = getattr(config_section, "cluster_sim_split_threshold", None)
        if c_split is None:
            c_split = _DEFAULT_CLUSTER_SIM_SPLIT_THRESHOLD
        else:
            c_split = float(c_split)

        enabled = getattr(config_section, "enabled", False)
        if not isinstance(enabled, bool):
            enabled = bool(enabled)

        reliability_guard_enabled = getattr(config_section, "reliability_guard_enabled", True)
        if not isinstance(reliability_guard_enabled, bool):
            reliability_guard_enabled = bool(reliability_guard_enabled)

        min_voice_ratio = getattr(config_section, "min_voice_ratio", 0.3)
        try:
            min_voice_ratio = float(min_voice_ratio)
        except (TypeError, ValueError):
            min_voice_ratio = 0.3

        return {
            "bridge_sim_merge_threshold": b_merge,
            "bridge_sim_split_threshold": b_split,
            "cluster_sim_merge_threshold": c_merge,
            "cluster_sim_split_threshold": c_split,
            "enabled": enabled,
            "reliability_guard_enabled": reliability_guard_enabled,
            "min_voice_ratio": min_voice_ratio,
        }

    @staticmethod
    def _is_skippable(global_spk: str | None) -> bool:
        """检查 speaker 是否可跳过（unknown_*、unassigned_* 或空字符串）。

        Args:
            global_spk: 全局 speaker ID

        Returns:
            True 如果 speaker 是 short / unassigned / 空（不参与冲突检测）
        """
        if not global_spk:  # None, "", or falsy
            return True
        return global_spk.startswith("unknown_") or global_spk.startswith("unassigned_")

    def run(self, session: SessionData, config: Any) -> SessionData:
        """执行桥接校验。

        Args:
            session: SessionData（读 chunks / cluster_mapping / bridge_caches /
                local_speaker_aggregated；写 cluster_mapping（仅 enabled 时）/ bridge_conflicts）
            config: AppConfig（读 bridge 段）

        Returns:
            session（bridge_conflicts 已写回，stage 已标记完成）
        """
        # 1. 解析配置
        section = getattr(config, self.config_section_name, None)
        th = self._resolve_thresholds(section)
        enabled: bool = th["enabled"]
        reliability_guard: bool = th["reliability_guard_enabled"]
        min_voice_ratio: float = th["min_voice_ratio"]

        if enabled:
            logger.info(
                "BridgeValidationStage: enabled=true, thresholds=b_merge=%.2f b_split=%.2f c_merge=%.2f c_split=%.2f",
                th["bridge_sim_merge_threshold"],
                th["bridge_sim_split_threshold"],
                th["cluster_sim_merge_threshold"],
                th["cluster_sim_split_threshold"],
            )
        else:
            logger.info("BridgeValidationStage: enabled=false，仅生成诊断输出，不修改 cluster_mapping")
        chunks = session.chunks

        if not chunks:
            logger.warning("BridgeValidationStage: 无输入 chunks，跳过")
            session.mark_stage_completed(self.stage_name)
            return session

        # 2. 全局 speaker 映射（单一来源：session，不读跨 stage 磁盘产物）
        cluster_mapping: dict[str, str] = dict(session.cluster_mapping)
        if not cluster_mapping:
            logger.error("BridgeValidationStage: cluster_mapping 为空（layer2_cluster 未产出），跳过")
            session.mark_stage_completed(self.stage_name)
            return session

        # 2.5 预计算每个 global cluster 的中心（H1：与 aggregated key 约定对齐）
        cluster_centers = self._compute_cluster_centers(session, cluster_mapping)

        # 3. 桥接缓存（单一来源：session.bridge_caches，不读跨 stage 磁盘产物）
        # M2：chunks 可能包含截断子 chunk（唯一 idx + parent_chunk_idx）。
        # 桥接 split_idx 对应逻辑父 chunk 边界：左侧取 parent n 的最后一个子 chunk，
        # 右侧取 parent n+1 的第一个子 chunk；普通 chunk（parent==idx）行为不变。
        chunks_by_parent: dict[int, list[dict]] = {}
        for c in chunks:
            parent_idx = int(c.get("parent_chunk_idx", c["idx"]))
            chunks_by_parent.setdefault(parent_idx, []).append(c)
        for group in chunks_by_parent.values():
            group.sort(key=lambda c: (c.get("start", 0.0), c.get("idx", 0)))
        chunk_by_idx: dict[int, dict] = {c["idx"]: c for c in chunks}

        bridges: list[dict[str, Any]] = []
        for b in session.bridge_caches:
            left_group = chunks_by_parent.get(b.split_idx, [])
            right_group = chunks_by_parent.get(b.split_idx + 1, [])
            left_chunk = left_group[-1] if left_group else None
            right_chunk = right_group[0] if right_group else None
            bridges.append(
                {
                    "split_idx": b.split_idx,
                    "split_time": round(b.split_time, 3),
                    "sim": round(b.sim, 4),
                    "quality": b.quality,
                    "left_speech_dur": round(b.left_speech_dur, 3),
                    "right_speech_dur": round(b.right_speech_dur, 3),
                    "left_voice_ratio": round(b.left_voice_ratio, 4),
                    "right_voice_ratio": round(b.right_voice_ratio, 4),
                    "left_chunk_idx": left_chunk["idx"] if left_chunk is not None else None,
                    "right_chunk_idx": right_chunk["idx"] if right_chunk is not None else None,
                }
            )

        # 5. 遍历每个切分点
        bridge_conflicts: list[dict[str, Any]] = []
        splits: list[dict[str, Any]] = []
        merges: list[dict[str, Any]] = []  # merge 记录（含 split_time，供 final_merge_dedup 时间窗口过滤）

        for bridge in bridges:
            split_idx = bridge.get("split_idx")
            if split_idx is None:
                continue

            left_chunk_idx = bridge.get("left_chunk_idx")
            right_chunk_idx = bridge.get("right_chunk_idx")

            if left_chunk_idx is None or right_chunk_idx is None:
                continue

            left_chunk = chunk_by_idx.get(left_chunk_idx)
            right_chunk = chunk_by_idx.get(right_chunk_idx)

            if left_chunk is None or right_chunk is None:
                continue

            # 6. 获取左右 chunk 的 last/first speaker
            left_segments = left_chunk.get("moss_segments", [])
            right_segments = right_chunk.get("moss_segments", [])

            if not left_segments or not right_segments:
                continue

            # 按 global_speaker 分组
            left_global_spk = self._get_last_global_speaker(left_segments, cluster_mapping, left_chunk_idx)
            right_global_spk = self._get_first_global_speaker(right_segments, cluster_mapping, right_chunk_idx)

            if left_global_spk is None or right_global_spk is None:
                continue

            # Phase 5: 跳过 unknown_* 和 unassigned_* speaker（short 或碎片）
            if self._is_skippable(left_global_spk) or self._is_skippable(right_global_spk):
                bridge_conflicts.append(
                    {
                        "split_idx": split_idx,
                        "action": "skip_unknown",
                        "bridge_sim": round(bridge.get("sim", 0.0), 4),
                        "cluster_left": left_global_spk,
                        "cluster_right": right_global_spk,
                        "reason": "speaker is unknown_* or unassigned_*",
                    }
                )
                continue

            # 7. 计算 bridge_sim
            bridge_sim = bridge.get("sim", 0.0)
            bridge_quality = bridge.get("quality", "low")
            left_speech_dur = bridge.get("left_speech_dur", 0.0)
            right_speech_dur = bridge.get("right_speech_dur", 0.0)

            # 可靠性检查（config-driven）
            # 使用 config 中的 min_speech_dur（BridgeConfig 字段）
            try:
                _min_speech = getattr(section, "min_speech_dur", 2.0) if section else 2.0
            except (AttributeError, TypeError):
                _min_speech = 2.0
            try:
                _min_speech = float(_min_speech)
            except (TypeError, ValueError):
                _min_speech = 2.0

            # 桥接质量低时不参与决策
            skip_low_quality = False
            if reliability_guard:
                if left_speech_dur < _min_speech or right_speech_dur < _min_speech:
                    skip_low_quality = True
                elif min_voice_ratio > 0:
                    # 检查 voice_ratio（如果有该字段）
                    left_voice = bridge.get("left_voice_ratio", 1.0)
                    right_voice = bridge.get("right_voice_ratio", 1.0)
                    if left_voice < min_voice_ratio or right_voice < min_voice_ratio:
                        skip_low_quality = True
            else:
                # reliability_guard=false: 仅检查 min_speech_dur
                if left_speech_dur < _min_speech or right_speech_dur < _min_speech:
                    skip_low_quality = True

            if skip_low_quality:
                bridge_conflicts.append(
                    {
                        "split_idx": split_idx,
                        "action": "skip_low_quality",
                        "bridge_sim": round(bridge_sim, 4),
                        "quality": bridge_quality,
                        "left_speech_dur": round(left_speech_dur, 3),
                        "right_speech_dur": round(right_speech_dur, 3),
                    }
                )
                continue

            # 8. 计算 cluster_sim
            cluster_sim = self._cosine_similarity_between_clusters(
                left_global_spk, right_global_spk, cluster_mapping, session, cluster_centers
            )

            # 极端值告警：cluster_sim ≈ 0.0 表示两个簇中心正交，
            # 可能是 cluster center 计算异常（空向量、未归一化）或键格式不匹配。
            # 即使当前 merge 条件已改为 skip，仍需要日志记录以便诊断。
            if cluster_sim < 0.1:
                left_dur = sum(get_duration(seg) for seg in left_segments)
                right_dur = sum(get_duration(seg) for seg in right_segments)
                logger.warning(
                    "BridgeValidationStage: cluster_sim=%.4f (extreme low) for "
                    "%s (%.1fs, %d segs) vs %s (%.1fs, %d segs) at split %d — "
                    "signals contradict; preserving current clustering. "
                    "Check: cluster center computation, key format, or audio at split_time=%.1fs",
                    cluster_sim,
                    left_global_spk,
                    left_dur,
                    len(left_segments),
                    right_global_spk,
                    right_dur,
                    len(right_segments),
                    split_idx,
                    bridge.get("split_time", 0.0),
                )

            # 9. 冲突检测（对齐 spec：split_time, bridge_sim, bridge_quality, cluster_sim, cluster_left, cluster_right, conflict_type, resolution）
            conflict = {
                "split_idx": split_idx,
                "split_time": round(bridge.get("split_time", 0.0), 3),
                "bridge_sim": round(bridge_sim, 4),
                "bridge_quality": bridge_quality,
                "cluster_sim": round(cluster_sim, 4),
                "cluster_left": left_global_spk,
                "cluster_right": right_global_spk,
            }

            # Same-cluster skip：左右已经是同一 cluster，无需 merge/split
            if left_global_spk == right_global_spk:
                conflict["conflict_type"] = "same_cluster"
                conflict["resolution"] = "no_action"
                conflict["action"] = "skip_same_cluster"
                conflict["action_detail"] = f"Both sides already in {left_global_spk}"
                bridge_conflicts.append(conflict)
                continue

            # Signal consensus: both bridge and cluster agree speakers are similar → merge
            if bridge_sim >= th["bridge_sim_merge_threshold"] and cluster_sim >= th["cluster_sim_merge_threshold"]:
                conflict["conflict_type"] = "signal_consensus"
                conflict["resolution"] = "merge"
                conflict["action"] = "merge"
                conflict["reason"] = (
                    f"Bridge sim {bridge_sim:.3f} >= {th['bridge_sim_merge_threshold']:.2f} AND "
                    f"cluster sim {cluster_sim:.3f} >= {th['cluster_sim_merge_threshold']:.2f} "
                    f"→ merge (signals agree)"
                )
                conflict["cluster_left"] = left_global_spk
                conflict["cluster_right"] = right_global_spk
                conflict["action_detail"] = f"{right_global_spk} merged into {left_global_spk}"

                # Record merge for downstream processing (with time-window protection)
                merge_record = {
                    "split_idx": split_idx,
                    "split_time": round(bridge.get("split_time", 0.0), 3),
                    "target_cluster": right_global_spk,
                    "merged_into": left_global_spk,
                    "bridge_sim": round(bridge_sim, 4),
                    "cluster_sim": round(cluster_sim, 4),
                    "reason": conflict["reason"],
                }
                merges.append(merge_record)
                conflict["merge_record"] = merge_record
                bridge_conflicts.append(conflict)

                logger.info(
                    f"Bridge {split_idx}: MERGE — "
                    f"bridge_sim={bridge_sim:.3f}, cluster_sim={cluster_sim:.3f} "
                    f"(>= {th['bridge_sim_merge_threshold']:.2f}/{th['cluster_sim_merge_threshold']:.2f}, signals agree)"
                )

            # Signal contradiction: bridge says same speaker but clusters are very different
            # → bridge signal is unreliable at this split point (noise, overlap, artifact)
            # Conservative: skip, preserve current clustering
            elif bridge_sim >= th["bridge_sim_merge_threshold"] and cluster_sim < th["cluster_sim_merge_threshold"]:
                conflict["conflict_type"] = "signal_contradiction"
                conflict["resolution"] = "skip_unreliable_bridge"
                conflict["action"] = "skip_unreliable_bridge"
                conflict["reason"] = (
                    f"Bridge sim {bridge_sim:.3f} >= {th['bridge_sim_merge_threshold']:.2f} BUT "
                    f"cluster sim {cluster_sim:.3f} < {th['cluster_sim_merge_threshold']:.2f} "
                    f"→ skip (signal contradiction, bridge unreliable)"
                )
                conflict["cluster_left"] = left_global_spk
                conflict["cluster_right"] = right_global_spk
                conflict["action_detail"] = "Preserve current clustering"

                bridge_conflicts.append(conflict)

                logger.warning(
                    f"Bridge {split_idx}: SKIP (unreliable bridge) — "
                    f"bridge_sim={bridge_sim:.3f} (high) but cluster_sim={cluster_sim:.3f} (low) "
                    f"→ signals contradict, preserving current clustering "
                    f"(thresholds: b_merge={th['bridge_sim_merge_threshold']:.2f}, c_merge={th['cluster_sim_merge_threshold']:.2f})"
                )

            # Conflict 2: bridge says different speakers, clusters say same → split
            elif (
                bridge_sim < th["bridge_sim_split_threshold"]
                and cluster_sim >= th["cluster_sim_split_threshold"]
                and bridge_quality == "high"
            ):
                conflict["conflict_type"] = "bridge_split_cluster_merge"
                conflict["resolution"] = "keep_cluster"
                conflict["action"] = "split"
                conflict["reason"] = (
                    f"Bridge sim {bridge_sim:.3f} < {th['bridge_sim_split_threshold']:.2f} "
                    f"but cluster sim {cluster_sim:.3f} >= {th['cluster_sim_split_threshold']:.2f}"
                )
                conflict["cluster_left"] = left_global_spk
                conflict["cluster_right"] = right_global_spk
                conflict["action_detail"] = "Keep cluster result"
                # 创建新的 split 记录（含 split_time，供 final_merge_dedup 精准定位）
                new_cluster_id = f"split_{split_idx}"
                splits.append(
                    {
                        "split_idx": split_idx,
                        "split_time": bridge.get("split_time", 0.0),
                        "original_cluster": right_global_spk,
                        "new_cluster": new_cluster_id,
                        "bridge_sim": round(bridge_sim, 4),
                        "reason": conflict["reason"],
                    }
                )
                bridge_conflicts.append(conflict)

            else:
                conflict["conflict_type"] = "none"
                conflict["resolution"] = "no_action"
                conflict["action"] = "no_conflict"
                bridge_conflicts.append(conflict)

        # 10. 落盘（对齐 spec 格式：total_bridges, cluster_mapping, splits, merges, conflicts, no_conflict_count）
        no_conflict_count = sum(1 for c in bridge_conflicts if c["action"] == "no_conflict")
        merge_count = sum(1 for c in bridge_conflicts if c["action"] == "merge")
        split_count = sum(1 for c in bridge_conflicts if c["action"] == "split")
        skip_count = sum(1 for c in bridge_conflicts if c["action"] == "skip_low_quality")
        skip_unknown_count = sum(1 for c in bridge_conflicts if c["action"] == "skip_unknown")
        skip_same_count = sum(1 for c in bridge_conflicts if c["action"] == "skip_same_cluster")
        skip_unreliable_count = sum(1 for c in bridge_conflicts if c["action"] == "skip_unreliable_bridge")

        output = {
            "total_bridges": len(bridges),
            "cluster_mapping": cluster_mapping,
            "splits": splits,
            "merges": merges,  # merge 记录（含 split_time，供 final_merge_dedup 时间窗口过滤）
            "conflicts": bridge_conflicts,
            "no_conflict_count": no_conflict_count,
            "conflict_stats": {
                "total_splits": len(bridges),
                "total_conflicts": merge_count + split_count,
                "total_merges": merge_count,
                "total_split_actions": split_count,
                "total_no_conflict": no_conflict_count,
                "total_skip_low_quality": skip_count,
                "total_skip_unknown": skip_unknown_count,
                "total_skip_same_cluster": skip_same_count,
                "total_skip_unreliable_bridge": skip_unreliable_count,
            },
        }

        logger.info(
            "BridgeValidationStage: %d conflicts (%d merges, %d splits) across %d bridges",
            len([c for c in bridge_conflicts if c["action"] in ("merge", "split")]),
            len([c for c in bridge_conflicts if c["action"] == "merge"]),
            len([c for c in bridge_conflicts if c["action"] == "split"]),
            len(bridges),
        )

        # 完整输出 dict 写回 session（materialize 落盘 07_bridge_validation/bridge_conflicts.json）
        session.bridge_conflicts = output

        # 回写更新后的 cluster_mapping 到 session（仅 enabled=true 时）
        if enabled:
            session.cluster_mapping = cluster_mapping
        else:
            logger.info("BridgeValidationStage: enabled=false，跳过 cluster_mapping 回写（仅诊断输出）")

        session.mark_stage_completed(self.stage_name)
        return session

    def materialize_to_disk(self, session: SessionData) -> None:
        """落盘桥接校验产物到 07_bridge_validation/（全部从 session 派生）。

        Args:
            session: SessionData（读 meeting_dir / bridge_conflicts）
        """
        if session.meeting_dir is None:
            return  # 纯内存 session（N4）：无目录，跳过磁盘物化
        if not session.bridge_conflicts:
            # early-return 场景（无 chunks / 无 cluster_mapping）：旧行为不写 bridge_conflicts.json
            return

        validation_dir = session.meeting_dir / "07_bridge_validation"
        validation_dir.mkdir(parents=True, exist_ok=True)
        conflicts_path = validation_dir / "bridge_conflicts.json"
        conflicts_path.write_text(
            json.dumps(session.bridge_conflicts, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _get_last_global_speaker(
        segments: list[dict],
        cluster_mapping: dict[str, str],
        chunk_idx: int | None = None,
    ) -> str | None:
        """获取最后一个 segment 的 global_speaker。

        Args:
            segments: chunk 内的 moss segments 列表
            cluster_mapping: 全局 speaker 映射 (item_key -> global_spk)
            chunk_idx: chunk 序号（从 run() 传入，因为 segment 自身不含 _chunk_idx）

        Returns:
            global_speaker ID（如 "G01"），或 fallback 为裸 local_speaker
        """
        if not segments:
            return None
        last_seg = segments[-1]
        local_spk = last_seg.get("speaker_id")
        if chunk_idx is not None and local_spk is not None:
            key = f"{chunk_idx}:{local_spk}"
            return cluster_mapping.get(key)
        return str(local_spk) if local_spk is not None else None

    @staticmethod
    def _get_first_global_speaker(
        segments: list[dict],
        cluster_mapping: dict[str, str],
        chunk_idx: int | None = None,
    ) -> str | None:
        """获取第一个 segment 的 global_speaker。

        Args:
            segments: chunk 内的 moss segments 列表
            cluster_mapping: 全局 speaker 映射 (item_key -> global_spk)
            chunk_idx: chunk 序号（从 run() 传入，因为 segment 自身不含 _chunk_idx）

        Returns:
            global_speaker ID（如 "G01"），或 fallback 为裸 local_speaker
        """
        if not segments:
            return None
        first_seg = segments[0]
        local_spk = first_seg.get("speaker_id")
        if chunk_idx is not None and local_spk is not None:
            key = f"{chunk_idx}:{local_spk}"
            return cluster_mapping.get(key)
        return str(local_spk) if local_spk is not None else None

    @staticmethod
    def _aggregated_key(item_key: str) -> str:
        """把 cluster_mapping key（"1:2"）转为 aggregated key（"1_2"）。"""
        return item_key.replace(":", "_", 1)

    @classmethod
    def _compute_cluster_centers(
        cls,
        session: SessionData,
        cluster_mapping: dict[str, str],
    ) -> dict[str, np.ndarray]:
        """按 cluster_mapping 预算每个 global cluster 的中心（L2 归一化）。"""
        aggregated: dict[str, dict] = session.local_speaker_aggregated
        centers: dict[str, np.ndarray] = {}
        if not aggregated:
            return centers
        grouped: dict[str, list[np.ndarray]] = {}
        for item_key, global_spk in cluster_mapping.items():
            agg_key = cls._aggregated_key(item_key)
            if agg_key not in aggregated:
                continue
            emb_list = aggregated[agg_key].get("embedding")
            if emb_list is None:
                continue
            grouped.setdefault(global_spk, []).append(np.array(emb_list, dtype=np.float64))
        for global_spk, embs in grouped.items():
            if not embs:
                continue
            center = np.mean(embs, axis=0)
            norm = float(np.linalg.norm(center))
            if norm >= 1e-8:
                centers[global_spk] = center / norm
        return centers

    @classmethod
    def _cosine_similarity_between_clusters(
        cls,
        cluster_a_id: str,
        cluster_b_id: str,
        cluster_mapping: dict[str, str],
        session: SessionData,
        cluster_centers: dict[str, np.ndarray] | None = None,
    ) -> float:
        """计算两个簇之间的相似度（簇中心余弦相似度）。

        从 session.local_speaker_aggregated 加载嵌入，
        按 cluster_mapping 分组后计算簇中心，再求余弦相似度。
        """
        if cluster_a_id == cluster_b_id:
            return 1.0

        if cluster_centers is not None:
            center_a = cluster_centers.get(cluster_a_id)
            center_b = cluster_centers.get(cluster_b_id)
            if center_a is None or center_b is None:
                return 0.0
            norm_a = float(np.linalg.norm(center_a))
            norm_b = float(np.linalg.norm(center_b))
            if norm_a < 1e-8 or norm_b < 1e-8:
                return 0.0
            return float(np.dot(center_a, center_b) / (norm_a * norm_b))

        centers = cls._compute_cluster_centers(session, cluster_mapping)
        center_a = centers.get(cluster_a_id)
        center_b = centers.get(cluster_b_id)
        if center_a is None or center_b is None:
            return 0.0
        return float(np.dot(center_a, center_b))
