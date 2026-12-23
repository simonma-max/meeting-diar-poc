"""Stage 8: 第2层聚类 — 受限凝聚层次聚类 (cAHC)

输入：session.local_speaker_aggregated + session.chunks（moss_segments 时间映射）
输出：session.clusters / session.cluster_mapping / session.global_speaker_count / session.short_speakers

数据流：
  local_speaker_aggregated + chunks → constrained_ahc() → session（cluster_mapping 等）
    → 06_layer2_cluster/（5 文件，materialize_to_disk 落盘）
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from meeting_minutes_agent.orchestration.stage_io import StageIO
from meeting_minutes_agent.schemas.moss_td_types import Cluster, ClusterItem  # noqa: F401  (re-export 兼容)
from meeting_minutes_agent.schemas.session import SessionData
from meeting_minutes_agent.utils.segment_time import get_end, get_start

logger = logging.getLogger(__name__)


class Layer2ClusterStage:
    """第2层聚类：受限凝聚层次聚类 (constrained AHC)。

    流程：
    1. 加载局部 speaker 聚合嵌入
    2. 构建 ClusterItem 列表
    3. cAHC 聚类（同 chunk 不可合并）
    4. 低置信项分配
    5. 输出 global_speaker_mapping
    """

    stage_name = "layer2_cluster"
    config_section_name = "layer2_cahc"

    io: ClassVar[StageIO] = StageIO(
        depends_on=("segment_embedding_extractor",),
        output_fields=("cluster_mapping", "clusters", "global_speaker_count", "short_speakers"),
        required_output_fields=("cluster_mapping",),
    )

    def __init__(self, cfg: Any = None):
        self.cfg = cfg
        # 非配置状态
        self._blacklisted_pairs: set[tuple[str, str]] = set()
        self._total_items_count: int = 0
        # 时间兼容容忍度由 run() 从 split.hard_overlap 派生；构造阶段先置 0（严格模式）
        self.overlap_tolerance: float = 0.0
        # 从 cfg（layer2_cahc 配置节）加载 cAHC 参数
        self._load_config(cfg)
        # 由 run() 从 session.chunks 构建的 item 时间映射（key -> list of (start, end)）
        self._item_time_map: dict[str, list[tuple[float, float]]] = {}
        logger.info(
            "Layer2ClusterStage init: threshold=%.2f, low_conf=%.2f, cannot_link=%s, "
            "linkage=%s, min_merge_consistency=%.2f, max_cluster_size_frac=%.2f, "
            "merge_low_consistency=%s, low_consistency_threshold=%.2f, merge_sim=%.2f, "
            "expected_speaker_count=%s, fragment_dur=%.1fs, "
            "frag_merge_dur=%.1fs, frag_same_chunk=%.2f, frag_merge_sim=%.2f, "
            "global_post_merge_sim=%.2f, same_chunk_center_override=%.2f, "
            "overlap_tolerance=%.2f, min_low_conf_assign_sim=%.2f",
            self.threshold,
            self.low_conf_threshold,
            self.cannot_link,
            self.linkage,
            self.min_merge_consistency,
            self.max_cluster_size_frac,
            self.merge_low_consistency,
            self.low_consistency_threshold,
            self.low_consistency_merge_sim,
            self.expected_speaker_count,
            self.fragment_duration_threshold,
            self.fragment_merge_duration_threshold,
            self.fragment_same_chunk_threshold,
            self.fragment_merge_similarity_threshold,
            self.global_post_merge_sim,
            self.global_same_chunk_center_override,
            self.overlap_tolerance,
            self.min_low_conf_assignment_sim,
        )

    def _load_config(self, config_section: Any) -> None:
        """从配置节加载 cAHC 参数（__init__ 与 run() 共用）。

        Args:
            config_section: 配置节对象（layer2_cahc 段）；None 时全部取默认值
        """
        # cAHC 参数
        self.threshold: float = getattr(config_section, "threshold", 0.62)
        self.low_conf_threshold: float = getattr(config_section, "low_conf_threshold", 0.55)
        self.cannot_link: str = getattr(config_section, "cannot_link", "same_chunk")
        # 聚类 linkage 方式（Phase 1 新增）
        self.linkage: str = getattr(config_section, "linkage", "average")
        # Merge 一致性检查（Phase 1 新增）
        self.min_merge_consistency: float = getattr(config_section, "min_merge_consistency", 0.55)
        self.max_cluster_size_frac: float = getattr(config_section, "max_cluster_size_frac", 0.5)
        # 黑名单机制（Phase 1 新增）
        self.blacklist_threshold: float = getattr(config_section, "blacklist_threshold", 1.0)
        # 低一致性同 chunk 后合并（解决 MOSS 同一 speaker 被拆成多个 local speaker 的问题）
        self.merge_low_consistency: bool = getattr(config_section, "merge_low_consistency_same_chunk", True)
        self.low_consistency_threshold: float = getattr(config_section, "low_consistency_threshold", 0.55)
        self.low_consistency_merge_sim: float = getattr(config_section, "low_consistency_merge_similarity", 0.50)
        # 全局跨 chunk 后合并阈值
        self.global_post_merge_sim: float = getattr(config_section, "global_post_merge_similarity", 0.75)
        # 中心相似度同 chunk 覆盖阈值（解决 ReDimNet2 等高方差嵌入的 same_chunk 过度阻塞问题）
        self.global_same_chunk_center_override: float = getattr(
            config_section, "global_same_chunk_center_override", 0.85
        )
        # 预期参会人数（后处理软约束）
        expected_k = getattr(config_section, "expected_speaker_count", None)
        self.expected_speaker_count: int | None = int(expected_k) if expected_k is not None else None
        # 碎片簇阈值（低于此时长视为碎片，可被合并）
        frag_dur = getattr(config_section, "fragment_duration_threshold", 10.0)
        self.fragment_duration_threshold: float = float(frag_dur) if frag_dur is not None else 10.0
        # === 碎片合并配置（Phase 0.5 新增） ===
        frag_merge_dur = getattr(config_section, "fragment_merge_duration_threshold", 3.0)
        self.fragment_merge_duration_threshold: float = float(frag_merge_dur) if frag_merge_dur is not None else 3.0
        frag_same_chunk = getattr(config_section, "fragment_same_chunk_threshold", 0.85)
        self.fragment_same_chunk_threshold: float = float(frag_same_chunk) if frag_same_chunk is not None else 0.85
        frag_merge_sim = getattr(config_section, "fragment_merge_similarity_threshold", 0.80)
        self.fragment_merge_similarity_threshold: float = float(frag_merge_sim) if frag_merge_sim is not None else 0.80
        # 时间冲突检测容忍度不在此加载：统一由 split.hard_overlap 在 run() 中派生。
        self.min_low_conf_assignment_sim: float = float(
            getattr(config_section, "min_low_conf_assignment_similarity", 0.30)
        )

    def _resolve_section_for_service(self, config: Any, section: Any) -> Any:
        """按 embedding.service 解析 per_model 覆盖，返回可用于 _load_config 的配置节。

        run() 收到完整 AppConfig 时，原始 config.layer2_cahc 不含 per_model 解析结果，
        直接用会覆盖 __init__ 已解析的阈值。此处复用 config.resolve_layer2_config。
        """
        embedding = getattr(config, "embedding", None)
        service = getattr(embedding, "service", None)
        if service is None or not hasattr(section, "per_model"):
            return section
        try:
            from types import SimpleNamespace

            from meeting_minutes_agent.config import resolve_layer2_config

            return SimpleNamespace(**resolve_layer2_config(config))
        except Exception:
            logger.warning("Layer2ClusterStage: per_model 解析失败，回退原始配置节", exc_info=True)
            return section

    # ------------------------------------------------------------------
    # Average Linkage 相似度（已替换为 _cluster_similarity，Phase 3 清理）
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 碎片判定 + 时间兼容 + 最大 linkage 相似度（Phase 0.5 新增）
    # ------------------------------------------------------------------

    def _is_fragment(self, cluster: Cluster) -> bool:
        """碎片判定：总时长 < fragment_merge_duration_threshold。

        碎片通常是 MOSS 内漂移的产物（同一人被拆成多个 local speaker），
        与主簇合并时不需要 same_chunk 约束。

        注意：不使用"单成员"作为碎片判定条件。一个 15s 的单成员簇是
        合法说话人，不是碎片。只有总时长较短的簇才可能是漂移产物。

        Args:
            cluster: 待检查的簇

        Returns:
            True 如果簇是碎片（总时长 < 3s）
        """
        return cluster.total_weight < self.fragment_merge_duration_threshold

    def _item_intervals(self, item: ClusterItem) -> list[tuple[float, float]]:
        """获取 item 的时间区间列表。

        优先从 self._item_time_map 获取（多区间），
        回退到 ClusterItem.start_time/end_time（单区间）。

        Args:
            item: 聚类项

        Returns:
            [(start, end), ...] 区间列表
        """
        if item.key in self._item_time_map:
            return self._item_time_map[item.key]
        return [(item.start_time, item.end_time)]

    def _clusters_time_compatible(
        self,
        cluster_a: Cluster,
        cluster_b: Cluster,
    ) -> bool:
        """检查两个簇的所有 item 时间区间是否无重叠。

        返回 True 表示可以合并（无时间冲突）。

        容差机制：
        - overlap_tolerance = 0：严格模式，任何重叠都拒绝
        - overlap_tolerance > 0：允许 <= tolerance 秒的重叠（应对 chunk 边界重叠）

        对称性保证：min(t1a, t1b) - max(t0a, t0b) 对 (a,b) 和 (b,a) 结果相同。

        Args:
            cluster_a: 簇 A
            cluster_b: 簇 B

        Returns:
            True 表示时间兼容（可合并）
        """
        for item_a in cluster_a.items:
            intervals_a = self._item_intervals(item_a)
            for item_b in cluster_b.items:
                intervals_b = self._item_intervals(item_b)
                for t0a, t1a in intervals_a:
                    for t0b, t1b in intervals_b:
                        overlap = min(t1a, t1b) - max(t0a, t0b)
                        if overlap > self.overlap_tolerance:
                            return False
        return True

    def _item_cluster_time_compatible(
        self,
        item: ClusterItem,
        cluster: Cluster,
    ) -> bool:
        """检查单个 item 与簇的所有 item 时间区间是否无重叠。

        Args:
            item: 待检查的聚类项
            cluster: 目标簇

        Returns:
            True 表示时间兼容（无重叠）
        """
        item_intervals = self._item_intervals(item)
        for other in cluster.items:
            other_intervals = self._item_intervals(other)
            for t0a, t1a in item_intervals:
                for t0b, t1b in other_intervals:
                    overlap = min(t1a, t1b) - max(t0a, t0b)
                    if overlap > self.overlap_tolerance:
                        return False
        return True

    def _cluster_similarity(
        self,
        cluster_a: Cluster,
        cluster_b: Cluster,
    ) -> float:
        """计算簇间相似度（average linkage，用于 cAHC 主循环）。

        计算两个簇之间所有 item 对的余弦相似度，返回平均值。

        Args:
            cluster_a: 簇 A
            cluster_b: 簇 B

        Returns:
            簇间平均相似度
        """
        pairwise_sims: list[float] = []
        for item_a in cluster_a.items:
            for item_b in cluster_b.items:
                pairwise_sims.append(self._cosine_similarity(item_a.embedding, item_b.embedding))

        if not pairwise_sims:
            return 0.0

        return float(np.mean(pairwise_sims))

    def _cluster_similarity_max_linkage(
        self,
        cluster_a: Cluster,
        cluster_b: Cluster,
    ) -> float:
        """计算簇间相似度，对碎片使用 max linkage（用于 post_merge）。

        如果 cluster_a 或 cluster_b 是碎片（单成员或 < 3s），
        则使用成对相似度的最大值（而不是质心相似度）。

        理由：
        - 碎片只有 1 个成员，质心 = 该成员 embedding
        - 使用 max 而不是 average，可以捕捉"碎片与主簇中某几个成员高度相似"的模式
        - 这符合"碎片是主簇被拆开的一部分"的假设

        Args:
            cluster_a: 簇 A
            cluster_b: 簇 B

        Returns:
            簇间相似度
        """
        pairwise_sims: list[float] = []
        for item_a in cluster_a.items:
            for item_b in cluster_b.items:
                pairwise_sims.append(self._cosine_similarity(item_a.embedding, item_b.embedding))

        if not pairwise_sims:
            return 0.0

        # 碎片用 max，主簇用 mean（与 _cluster_similarity 一致）
        ci_is_fragment = self._is_fragment(cluster_a)
        cj_is_fragment = self._is_fragment(cluster_b)

        if ci_is_fragment or cj_is_fragment:
            return float(np.max(pairwise_sims))
        else:
            return float(np.mean(pairwise_sims))

    def _post_merge_similarity(
        self,
        cluster_a: Cluster,
        cluster_b: Cluster,
    ) -> float:
        """计算 post_merge 阶段的簇间相似度。

        碎片（fragments）使用 max linkage，主簇使用质心相似度。

        与 _cluster_similarity（average linkage）不同：
        - post_merge 是 cAHC 主循环后的兜底合并，需要更保守的相似度估计
        - 碎片使用 max linkage 可以捕捉"碎片与主簇中某几个成员高度相似"
        - 主簇使用质心相似度对簇内分散不敏感，避免 average linkage 被低相似度 pair 拉低

        Args:
            cluster_a: 簇 A
            cluster_b: 簇 B

        Returns:
            簇间相似度
        """
        ci_is_fragment = self._is_fragment(cluster_a)
        cj_is_fragment = self._is_fragment(cluster_b)

        if ci_is_fragment or cj_is_fragment:
            return self._cluster_similarity_max_linkage(cluster_a, cluster_b)
        else:
            return self._cosine_similarity(cluster_a.center, cluster_b.center)

    # ------------------------------------------------------------------
    # Merge 一致性检查 + 黑名单（Phase 1 新增）
    # ------------------------------------------------------------------

    @staticmethod
    def merge_clusters(cluster_a: Cluster, cluster_b: Cluster) -> Cluster:
        """合并 cluster_b 到 cluster_a，返回新 Cluster（而非 in-place 修改）。

        Args:
            cluster_a: 目标簇（被保留）
            cluster_b: 源簇（被合并后丢弃）

        Returns:
            合并后的新 Cluster
        """
        total_weight_a = cluster_a.total_weight
        total_weight_b = cluster_b.total_weight
        total_weight = total_weight_a + total_weight_b

        if total_weight < 1e-8:
            return Cluster(
                cluster_id=cluster_a.cluster_id,
                items=list(cluster_a.items),
                center=cluster_a.center.copy(),
            )

        new_center = (cluster_a.center * total_weight_a + cluster_b.center * total_weight_b) / total_weight
        new_items = list(cluster_a.items) + list(cluster_b.items)

        return Cluster(
            cluster_id=min(cluster_a.cluster_id, cluster_b.cluster_id),
            items=new_items,
            center=new_center,
        )

    def _blacklist_pair(self, pair_key: tuple[str, str]) -> None:
        """将一对 cluster key 加入黑名单。

        Args:
            pair_key: 两个 cluster_id 的有序对
        """
        self._blacklisted_pairs.add(pair_key)

    def _is_blacklisted(self, pair_key: tuple[str, str]) -> bool:
        """检查一对 cluster key 是否在黑名单中。

        Args:
            pair_key: 两个 cluster_id 的有序对

        Returns:
            是否在黑名单中
        """
        return pair_key in self._blacklisted_pairs

    def _compute_merge_consistency(self, merged: Cluster) -> float:
        """计算合并后簇的 pairwise 一致性。

        一致性 = 合并后簇内所有 member pairwise 余弦相似度均值。

        Args:
            merged: 合并后的簇

        Returns:
            pairwise 一致性均值
        """
        items = merged.items
        if len(items) < 2:
            return 1.0  # 单 item 或空簇，一致性为 1.0

        pairwise_sims: list[float] = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                pairwise_sims.append(self._cosine_similarity(items[i].embedding, items[j].embedding))

        if not pairwise_sims:
            return 1.0

        return float(np.mean(pairwise_sims))

    def _try_merge(
        self,
        cluster_a: Cluster,
        cluster_b: Cluster,
    ) -> Cluster | None:
        """尝试合并两个簇，检查一致性和大小限制。

        Args:
            cluster_a: 簇 A
            cluster_b: 簇 B

        Returns:
            合并后的 Cluster，或 None（被拒绝）
        """
        # 1. 计算合并后 pairwise 一致性
        merged = self.merge_clusters(cluster_a, cluster_b)
        consistency = self._compute_merge_consistency(merged)

        if consistency < self.min_merge_consistency:
            logger.debug(
                "_try_merge rejected: %s + %s, consistency=%.4f < %.2f",
                cluster_a.cluster_id,
                cluster_b.cluster_id,
                consistency,
                self.min_merge_consistency,
            )
            return None

        # 2. 检查簇大小限制
        max_size = self.max_cluster_size_frac * self._total_items_count
        if len(merged.items) > max_size:
            logger.debug(
                "_try_merge rejected: %s + %s, size=%d > max=%d",
                cluster_a.cluster_id,
                cluster_b.cluster_id,
                len(merged.items),
                max_size,
            )
            return None

        return merged

    # ------------------------------------------------------------------
    # Metrics 落盘
    # ------------------------------------------------------------------

    def _write_metrics(
        self,
        *,
        cluster_dir: Path,
        total_items: int,
        high_conf_count: int,
        low_conf_count: int,
        clusters: list[Cluster],
        global_speaker_count: int,
        unassigned_count: int,
        low_conf_assigned_count: int,
        short_speaker_count: int = 0,
    ) -> None:
        """将本阶段关键指标写入 layer2_metrics.json。

        Args:
            cluster_dir: 输出目录（06_layer2_cluster）
            total_items: 输入聚类项总数
            high_conf_count: 高/中置信项数量
            low_conf_count: 低置信项数量
            clusters: 聚类结果列表
            global_speaker_count: 全局说话人数量
            unassigned_count: 未分配的低置信项数量
            low_conf_assigned_count: 低置信项分配到簇的数量
        """
        # 计算簇统计指标
        cluster_sizes = [len(c.items) for c in clusters]
        cross_chunk_clusters = sum(1 for c in clusters if len(c.chunks) > 1)

        # 计算平均一致性（仅考虑有 consistency 值的项）
        all_consistency: list[float] = []
        for c in clusters:
            for item in c.items:
                if item.consistency > 0:
                    all_consistency.append(item.consistency)
        avg_consistency = float(np.mean(all_consistency)) if all_consistency else 0.0

        metrics = {
            "stage": "layer2_cluster",
            "total_items": total_items,
            "high_conf_count": high_conf_count,
            "low_conf_count": low_conf_count,
            "total_clusters": len(clusters),
            "global_speaker_count": global_speaker_count,
            "unassigned_count": unassigned_count,
            "low_conf_assigned_count": low_conf_assigned_count,
            "short_speaker_count": short_speaker_count,
            "avg_cluster_size": round(float(np.mean(cluster_sizes)), 2) if cluster_sizes else 0.0,
            "cross_chunk_clusters": cross_chunk_clusters,
            "max_cluster_size": max(cluster_sizes) if cluster_sizes else 0,
            "min_cluster_size": min(cluster_sizes) if cluster_sizes else 0,
            "avg_consistency": round(avg_consistency, 4),
        }

        metrics_path = cluster_dir / "layer2_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        logger.info("Layer2ClusterStage: saved metrics to %s", metrics_path)

    def run(self, session: SessionData, config: Any) -> SessionData:
        """执行第2层聚类（cAHC 全局说话人聚类）。

        Args:
            session: SessionData（读 chunks / local_speaker_aggregated）
            config: AppConfig（读 layer2_cahc 段）

        Returns:
            session（cluster_mapping / clusters / global_speaker_count /
            short_speakers / low_conf_assignments 已写回，stage 已标记完成）
        """
        section = getattr(config, self.config_section_name, None)
        if section is not None:
            self._load_config(self._resolve_section_for_service(config, section))

        # 公共参数：layer2 时间兼容容忍度与 split.hard_overlap 同源（0=严格，>0 同步开启）。
        split_section = getattr(config, "split", None)
        hard_overlap = getattr(split_section, "hard_overlap", None) if split_section is not None else None
        if isinstance(hard_overlap, (int, float)):
            self.overlap_tolerance = float(hard_overlap)

        # M7：每次 run 重置非配置状态，避免跨 session/批次污染
        self._blacklisted_pairs = set()
        self._total_items_count = 0

        chunks = session.chunks
        if not chunks:
            logger.warning("Layer2ClusterStage: 无输入 chunks，跳过")
            session.mark_stage_completed(self.stage_name)
            return session

        # 1. 加载局部 speaker 聚合嵌入（单一来源：session，不读跨 stage 磁盘产物）
        agg_data = session.local_speaker_aggregated
        if not agg_data:
            logger.error("Layer2ClusterStage: aggregated embeddings not found in session.local_speaker_aggregated")
            session.mark_stage_completed(self.stage_name)
            return session

        # 3.5 构建 item 时间映射（从 chunks 中的 moss_segments 提取）
        # key: "chunk_idx:speaker_id" -> [(start_abs, end_abs), ...] 多区间列表
        # 单位：全部统一为秒（seg 的 start/end 即秒，经 segment_time helper 读取）
        item_time_map: dict[str, list[tuple[float, float]]] = {}
        for chunk in chunks:
            chunk_start_sec = float(chunk.get("start", 0.0))  # 明确为秒
            chunk_segs = chunk.get("moss_segments", [])
            if not chunk_segs:
                continue
            for seg in chunk_segs:
                speaker_id = seg["speaker_id"]
                t0_abs = chunk_start_sec + get_start(seg)
                t1_abs = chunk_start_sec + get_end(seg)
                item_key = f"{chunk['idx']}:{speaker_id}"
                # 多区间 append（不压缩，避免 min/max 导致的假阳性重叠）
                item_time_map.setdefault(item_key, []).append((t0_abs, t1_abs))

        # 单位断言（确认 t0_abs 量级合理，排除 <100000 秒 ≈ 27 小时）
        for key, intervals in list(item_time_map.items())[:10]:
            for t0, t1 in intervals:
                assert 0 <= t0 < t1 < 100000, f"unexpected time value: {key} -> ({t0}, {t1})"

        # Step 0 诊断：输出时间映射样本和相邻 chunk 重叠统计
        sample = dict(list(item_time_map.items())[:5])
        logger.info("Layer2ClusterStage: item_time_map sample (first 5): %s", sample)

        # 诊断：相邻 chunk 间同一 speaker 的时间重叠
        from collections import defaultdict as _defaultdict

        by_speaker: dict[int, list[tuple[int, float, float]]] = _defaultdict(list)
        for key, intervals in item_time_map.items():
            parts = key.split(":", 1)
            if len(parts) == 2:
                try:
                    chunk_idx = int(parts[0])
                    spk_id = int(parts[1])
                    for t0, t1 in intervals:
                        by_speaker[spk_id].append((chunk_idx, t0, t1))
                except ValueError:
                    pass

        overlap_count = 0
        max_overlap_dur = 0.0
        for spk, entries in by_speaker.items():
            entries_sorted = sorted(entries)
            for i in range(len(entries_sorted) - 1):
                c1, t0a, t1a = entries_sorted[i]
                c2, t0b, t1b = entries_sorted[i + 1]
                if c2 - c1 == 1:  # 相邻 chunk
                    ovl = min(t1a, t1b) - max(t0a, t0b)
                    if ovl > 0:
                        overlap_count += 1
                        max_overlap_dur = max(max_overlap_dur, ovl)
                        logger.warning(
                            "Layer2ClusterStage: adjacent chunk overlap: spk=%d, "
                            "chunk %d [%.2f,%.2f] vs chunk %d [%.2f,%.2f], overlap=%.3fs",
                            spk,
                            c1,
                            t0a,
                            t1a,
                            c2,
                            t0b,
                            t1b,
                            ovl,
                        )
        logger.info(
            "Layer2ClusterStage: adjacent chunk overlap count=%d, max_overlap=%.3fs",
            overlap_count,
            max_overlap_dur,
        )

        # 3. 解析 speakers_list（支持 flat dict / list / standard list 格式）
        speakers_list: list[dict[str, Any]] = []
        if isinstance(agg_data, dict):
            first_val = next(iter(agg_data.values()), None)
            if isinstance(first_val, dict) and "chunk_idx" in first_val:
                # flat dict 格式：{"chunk_X_spk_Y": {"chunk_idx": X, ...}, ...}
                for entry in agg_data.values():
                    speakers_list.append(entry)
            elif "speakers" in agg_data:
                # 标准 list 格式：{"speakers": [...]}
                speakers_list = agg_data["speakers"]
        elif isinstance(agg_data, list):
            speakers_list = agg_data

        # 3.5 分离 normal / short speaker（Phase 4 重写）
        normal_entries: list[dict[str, Any]] = []
        short_entries: list[dict[str, Any]] = []
        for entry in speakers_list:
            stype = entry.get("speaker_type", "normal")
            if stype == "short":
                short_entries.append(entry)
            else:
                normal_entries.append(entry)

        # 3.5b 合并 stage5 short_speakers（session.short_speakers）与 aggregated 中的 short 条目
        # H3：stage5 的 short 组不在 aggregated 中，必须从 session.short_speakers 读取。
        merged_short_entries: list[dict[str, Any]] = []
        seen_short_keys: set[str] = set()

        def _add_short_entry(entry: dict[str, Any]) -> None:
            chunk_id = entry.get("chunk_id", entry.get("chunk_idx"))
            local_speaker = entry.get("local_speaker")
            if chunk_id is None or local_speaker is None:
                return
            item_key = f"{chunk_id}:{local_speaker}"
            if item_key in seen_short_keys:
                return
            seen_short_keys.add(item_key)
            normalized = dict(entry)
            normalized["chunk_id"] = chunk_id
            normalized["local_speaker"] = local_speaker
            normalized.setdefault(
                "duration_s",
                entry.get(
                    "total_duration",
                    entry.get("clean_duration", entry.get("raw_duration", 0.0)),
                ),
            )
            normalized.setdefault("quality", "low")
            merged_short_entries.append(normalized)

        for entry in short_entries:
            _add_short_entry(entry)
        for entry in session.short_speakers:
            _add_short_entry(entry)
        short_entries = merged_short_entries

        logger.info(
            "Layer2ClusterStage: %d normal, %d short speakers (from %d total)",
            len(normal_entries),
            len(short_entries),
            len(speakers_list),
        )

        # 3.6 构建 short speaker 的 unknown_* 映射
        # key: "chunk_id:local_speaker" → "unknown_{chunk_id}_{local_speaker}"
        short_mapping: dict[str, str] = {}
        for entry in short_entries:
            chunk_id = entry.get("chunk_id", entry.get("chunk_idx"))
            local_speaker = entry["local_speaker"]
            item_key = f"{chunk_id}:{local_speaker}"
            unknown_key = f"unknown_{chunk_id}_{local_speaker}"
            short_mapping[item_key] = unknown_key

        logger.info(
            "Layer2ClusterStage: %d short speakers mapped to unknown_*: %s",
            len(short_mapping),
            list(short_mapping.items())[:5],
        )

        # 3.7 构建 ClusterItem 列表（仅 normal speakers）
        items: list[ClusterItem] = []
        for entry in normal_entries:
            chunk_idx = entry["chunk_idx"]
            local_speaker = entry["local_speaker"]
            emb = np.array(entry["embedding"], dtype=np.float32)
            # 兼容新旧格式：duration_s / total_duration
            total_dur = entry.get("duration_s", entry.get("total_duration", 0.0))
            quality = entry.get("quality", "low")
            # 兼容新旧格式：consistency 可能不存在（旧版 Stage 5 未输出）
            if "consistency" not in entry:
                logger.warning(
                    "Stage 5 output missing 'consistency' for %s:%s — "
                    "Stage 5 must write consistency field. Defaulting to 0.0",
                    chunk_idx,
                    local_speaker,
                )
                consistency = 0.0
            else:
                consistency = entry["consistency"]
            item_key = f"{chunk_idx}:{local_speaker}"

            # 从时间映射中获取时间范围（多区间格式 → 取 min start / max end）
            _intervals = item_time_map.get(item_key, [(0.0, 0.0)])
            start_time = min(t0 for t0, _ in _intervals)
            end_time = max(t1 for _, t1 in _intervals)

            items.append(
                ClusterItem(
                    key=item_key,
                    chunk_idx=chunk_idx,
                    local_speaker=local_speaker,
                    embedding=emb,
                    total_dur=total_dur,
                    quality=quality,
                    consistency=consistency,
                    start_time=start_time,
                    end_time=end_time,
                )
            )

        if not items and not short_entries:
            logger.warning("Layer2ClusterStage: 无聚类项，跳过")
            session.mark_stage_completed(self.stage_name)
            return session

        if not items:
            logger.info("Layer2ClusterStage: 无 normal 聚类项（%d short speakers 已跳过）", len(short_entries))

        logger.info(
            "Layer2ClusterStage: %d normal items (%d high, %d medium, %d low), %d short speakers skipped",
            len(items),
            sum(1 for i in items if i.quality == "high"),
            sum(1 for i in items if i.quality == "medium"),
            sum(1 for i in items if i.quality == "low"),
            len(short_entries),
        )

        # 4. 分离高置信和低置信项
        high_conf = [i for i in items if i.quality in ("high", "medium")]
        low_conf = [i for i in items if i.quality == "low"]

        # 4.5 设置时间映射（Phase 1 bugfix：用于时间冲突检测，list of intervals）
        self._item_time_map = item_time_map

        # 5. cAHC 聚类（高置信项）
        # 收集低一致性项的 key，防止 cAHC 将其错误合并
        low_cons_keys = {i.key for i in high_conf if i.consistency < self.low_consistency_threshold}
        clusters = self._constrained_ahc(high_conf, low_cons_keys=low_cons_keys)

        # 5.5 低一致性同 chunk 后合并（解决 MOSS 同一 speaker 被拆成多个 local speaker 的问题）
        if self.merge_low_consistency and len(clusters) > 1:
            clusters = self._post_merge_low_consistency(clusters)

        # 5.6 全局跨 chunk 高相似后合并（兜底：确保高相似度簇最终合并）
        clusters = self._post_merge_global(clusters)

        # 5.7 预期参会人数后处理验证（只合并碎片簇）
        if self.expected_speaker_count is not None:
            clusters = self._validate_with_expected_k(clusters)

        # 5.8 按 cluster_id 排序（Phase 3.3：保证输出顺序确定性）
        clusters = sorted(clusters, key=lambda c: int(c.cluster_id) if c.cluster_id.isdigit() else -1)

        # 6. 低置信项分配
        low_conf_assignments = self._assign_low_conf(low_conf, clusters)

        # 7. 构建 cluster_mapping（内部使用原始整数 ID）
        cluster_mapping: dict[str, str] = {}
        for cluster in clusters:
            for item in cluster.items:
                cluster_mapping[item.key] = str(cluster.cluster_id)

        for assignment in low_conf_assignments:
            cluster_mapping[assignment["item_key"]] = str(assignment["cluster_id"])

        # 8. 为低置信项创建单独簇（如果未分配）
        unassigned = [i for i in low_conf if not any(a["item_key"] == i.key for a in low_conf_assignments)]
        for item in unassigned:
            cluster_id = f"unassigned_{item.key}"
            cluster_mapping[item.key] = cluster_id

        # 9. 添加 short speaker 的 unknown_* 映射（Phase 4 新增）
        cluster_mapping.update(short_mapping)

        # 9.5 global_speaker_count 只计算 G-prefixed ID 的数量
        # （排除 unassigned_* 和 unknown_*）
        #
        # G-prefix 按簇大小降序分配：最大簇 → G01，次大 → G02，...
        # 大小相同时按原始 ID 升序排列以保证确定性
        def _cluster_size(raw_id: str) -> int:
            try:
                return len(next(c.items for c in clusters if str(c.cluster_id) == raw_id))
            except StopIteration:
                return 0

        raw_global_ids = sorted(
            set(v for v in cluster_mapping.values() if not v.startswith("unassigned") and not v.startswith("unknown")),
            key=lambda x: (-_cluster_size(x), int(x) if x.isdigit() else -1),
        )
        global_speaker_count = len(raw_global_ids)

        # 9. 构建格式化映射（raw → G-prefixed）
        raw_to_formatted: dict[str, str] = {raw: f"G{i + 1:02d}" for i, raw in enumerate(raw_global_ids)}
        # 未分配项和 unknown 项保持原样
        for key, val in cluster_mapping.items():
            if val not in raw_to_formatted:
                raw_to_formatted[val] = val

        # 9.4 formatted mapping（G01/S01）
        formatted_mapping: dict[str, str] = {}
        for item_key, raw_gid in cluster_mapping.items():
            formatted_gid = raw_to_formatted.get(raw_gid, raw_gid)
            formatted_mapping[item_key] = formatted_gid

        # 9.1 构建 short speakers 列表（Phase 4 新增）
        short_speakers_json: list[dict[str, Any]] = []
        for entry in short_entries:
            chunk_id = entry.get("chunk_id", entry.get("chunk_idx"))
            local_speaker = entry["local_speaker"]
            item_key = f"{chunk_id}:{local_speaker}"
            short_speakers_json.append(
                {
                    "chunk_id": chunk_id,
                    "local_speaker": local_speaker,
                    "unknown_id": short_mapping[item_key],
                    "duration_s": round(float(entry.get("duration_s", entry.get("total_duration", 0.0))), 3),
                    "quality": entry.get("quality", "low"),
                    "reason": entry.get("reason"),
                    "n_segments": entry.get("n_segments"),
                }
            )

        logger.info(
            "Layer2ClusterStage: %d clusters, %d low_conf assignments, %d unassigned",
            len(clusters),
            len(low_conf_assignments),
            len(unassigned),
        )

        # 回写 session（磁盘写入全部移至 materialize_to_disk）
        session.clusters = clusters
        session.cluster_mapping = formatted_mapping
        session.global_speaker_count = global_speaker_count
        session.short_speakers = short_speakers_json
        session.low_conf_assignments = low_conf_assignments

        session.mark_stage_completed(self.stage_name)
        return session

    def materialize_to_disk(self, session: SessionData) -> None:
        """落盘 06_layer2_cluster/（全部从 session 派生）。

        Args:
            session: SessionData（读 meeting_dir / clusters / cluster_mapping /
                global_speaker_count / short_speakers / low_conf_assignments）
        """
        if session.meeting_dir is None:
            return  # 纯内存 session（N4）：无目录，跳过磁盘物化
        if not session.cluster_mapping and not session.clusters and not session.short_speakers:
            return

        cluster_dir = session.meeting_dir / "06_layer2_cluster"
        cluster_dir.mkdir(parents=True, exist_ok=True)

        clusters = session.clusters
        low_conf_assignments = session.low_conf_assignments

        # 派生未分配项（cluster_mapping 值以 "unassigned_" 开头）
        unassigned_list: list[dict[str, Any]] = []
        for key, val in session.cluster_mapping.items():
            if val.startswith("unassigned_"):
                parts = key.split(":", 1)
                if len(parts) == 2:
                    chunk_idx, local_speaker = int(parts[0]), int(parts[1])
                    unassigned_list.append(
                        {
                            "chunk_id": chunk_idx,
                            "local_speaker": f"S{local_speaker:02d}",
                            "reason": "no_cluster_above_threshold",
                            "max_sim": 0.0,
                            "action": "new_cluster",
                        }
                    )
        unassigned_count = len(unassigned_list)

        # 派生 raw → formatted 映射（每簇首个 item；cluster_mapping 已是格式化 G-ID）
        raw_to_formatted: dict[str, str] = {}
        for cluster in clusters:
            if cluster.items:
                raw_to_formatted[str(cluster.cluster_id)] = session.cluster_mapping[cluster.items[0].key]

        # 派生计数（不变量：每个 normal item 恰好在一个簇中或未分配）
        total_in_clusters = sum(len(c.items) for c in clusters)
        total_items = total_in_clusters + unassigned_count
        low_conf_assigned_count = len(low_conf_assignments)
        low_conf_count = low_conf_assigned_count + unassigned_count
        high_conf_count = total_items - low_conf_count

        short_speakers_json = session.short_speakers

        # 9.1 global_clusters.json（完整聚类结果，ID 格式化为 G01/S01）
        clusters_json: list[dict[str, Any]] = []
        for ci, cluster in enumerate(clusters):
            members = []
            for item in cluster.items:
                members.append(
                    {
                        "chunk_id": item.chunk_idx,
                        "local_speaker": f"S{item.local_speaker:02d}",
                        "quality": item.quality,
                    }
                )
            # 计算内部一致性（不再过滤 0 值 — 0 是有效值，不代表"无效数据"）
            if not cluster.items:
                internal_consistency = 0.0
            else:
                consistency_vals = [item.consistency for item in cluster.items]
                internal_consistency = float(np.mean(consistency_vals))

            formatted_gid = raw_to_formatted.get(str(cluster.cluster_id), f"G{ci + 1:02d}")
            assigned_low_conf_formatted = []
            for a in low_conf_assignments:
                if str(a["cluster_id"]) == str(cluster.cluster_id):
                    assigned_low_conf_formatted.append(
                        {
                            "chunk_id": a["chunk_id"],
                            "local_speaker": f"S{a['local_speaker']:02d}",
                            "sim_to_center": a["similarity"],
                        }
                    )

            clusters_json.append(
                {
                    "global_id": formatted_gid,
                    "center_idx": ci,
                    "members": members,
                    "total_dur": round(cluster.total_weight, 3),
                    "internal_consistency": round(internal_consistency, 4),
                    "assigned_low_conf": assigned_low_conf_formatted,
                }
            )

        global_clusters_path = cluster_dir / "global_clusters.json"
        with open(global_clusters_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "total_global_speakers": session.global_speaker_count,
                    "cluster_method": "constrained_ahc",
                    "threshold": self.threshold,
                    "low_conf_threshold": self.low_conf_threshold,
                    "cannot_link": self.cannot_link,
                    "clusters": clusters_json,
                    "unassigned": unassigned_list,
                    "short_speakers": short_speakers_json,
                    "short_speaker_count": len(short_speakers_json),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        logger.info("Layer2ClusterStage: saved global_clusters to %s", global_clusters_path)

        # 9.2 cluster_centers.npz
        if clusters:
            centers = np.stack([c.center for c in clusters], axis=0)
            center_keys = np.array([str(c.cluster_id) for c in clusters], dtype=object)
            np.savez(
                str(cluster_dir / "cluster_centers.npz"),
                centers=centers,
                keys=center_keys,
            )
            logger.info("Layer2ClusterStage: saved %d cluster centers to npz", len(clusters))

        # 9.3 layer2_manifest.json
        manifest_path = cluster_dir / "layer2_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "stage": "layer2_cluster",
                    "method": "constrained_ahc",
                    "threshold": self.threshold,
                    "low_conf_threshold": self.low_conf_threshold,
                    "total_items": total_items,
                    "high_conf_items": high_conf_count,
                    "low_conf_items": low_conf_count,
                    "total_clusters": len(clusters),
                    "total_global_speakers": session.global_speaker_count,
                    "low_conf_assigned": low_conf_assigned_count,
                    "unassigned": unassigned_count,
                    "short_speaker_count": len(short_speakers_json),
                    "outputs": [
                        "global_speaker_mapping.json",
                        "global_clusters.json",
                        "cluster_centers.npz",
                        "layer2_manifest.json",
                    ],
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        logger.info("Layer2ClusterStage: saved manifest to %s", manifest_path)

        # 9.4 global_speaker_mapping.json（格式化 ID：G01/S01）
        mapping_path = cluster_dir / "global_speaker_mapping.json"
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "cluster_mapping": session.cluster_mapping,
                    "global_speaker_count": session.global_speaker_count,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        # 落盘 metrics
        self._write_metrics(
            cluster_dir=cluster_dir,
            total_items=total_items,
            high_conf_count=high_conf_count,
            low_conf_count=low_conf_count,
            clusters=clusters,
            global_speaker_count=session.global_speaker_count,
            unassigned_count=unassigned_count,
            low_conf_assigned_count=low_conf_assigned_count,
            short_speaker_count=len(short_speakers_json),
        )

    def _constrained_ahc(
        self,
        items: list[ClusterItem],
        low_cons_keys: set[str] | None = None,
    ) -> list[Cluster]:
        """受限凝聚层次聚类（迭代式，Phase 1：average linkage + merge consistency）。

        与一次性贪心合并不同，本实现在每次合并后重新计算所有簇对的相似度，
        确保新簇能参与后续合并候选，避免"0.99 相似度都没合并"的漏合并问题。

        Phase 1 变更：
        - 相似度计算：average linkage（pairwise 均值）替代质心相似度
        - Merge 检查：通过 _try_merge() 验证一致性和大小限制
        - 黑名单：合并被拒时记录 pair，避免重复尝试

        Args:
            items: 高置信聚类项
            low_cons_keys: 低一致性项的 key 集合（会被保护，不参与 cAHC 合并）

        Returns:
            聚类列表
        """
        if not items:
            return []

        low_cons_keys = low_cons_keys or set()

        # Phase 1：设置总 item 数（用于簇大小限制检查）
        self._total_items_count = len(items)

        # 1. 初始化：每个 item 独立簇
        clusters: list[Cluster] = [
            Cluster(
                cluster_id=i.key,
                items=[i],
                center=i.embedding.copy(),
            )
            for i in items
        ]

        logger.info(
            "Layer2ClusterStage: cAHC start: %d items, threshold=%.2f, linkage=%s",
            len(clusters),
            self.threshold,
            self.linkage,
        )

        # 2. 迭代合并：每轮重新计算所有簇对相似度
        iteration = 0
        while True:
            iteration += 1
            if iteration > 200:
                logger.warning("cAHC: iteration limit reached (%d), stopping", iteration)
                break

            # 2a. 找最相似的一对合法簇
            best_sim = -1.0
            best_pair: tuple[int, int] | None = None

            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    ci, cj = clusters[i], clusters[j]

                    # 1. cannot_link: 同 chunk 禁止合并
                    same_chunk = self._clusters_same_chunk(ci, cj)
                    ci_frag = self._is_fragment(ci)
                    cj_frag = self._is_fragment(cj)

                    if same_chunk:
                        # Phase 0.5 例外：同 chunk 的两个碎片如果高相似也允许合并
                        if ci_frag and cj_frag:
                            sim_frag = self._cluster_similarity(ci, cj)
                            if sim_frag >= self.fragment_same_chunk_threshold:
                                pass  # 允许合并，跳过 same_chunk 检查
                            else:
                                continue
                        else:
                            continue

                    # 2. ★ 时间冲突检测（Phase 1 bugfix：覆盖所有跨 chunk pair）
                    if not self._clusters_time_compatible(ci, cj):
                        continue

                    # 3. low_cons 保护
                    if low_cons_keys:
                        ci_protected = any(item.key in low_cons_keys for item in clusters[i].items)
                        cj_protected = any(item.key in low_cons_keys for item in clusters[j].items)
                        if ci_protected or cj_protected:
                            continue

                    # 4. 黑名单
                    _ids = sorted([ci.cluster_id, cj.cluster_id])
                    pair_key: tuple[str, str] = (_ids[0], _ids[1])
                    if self._is_blacklisted(pair_key):
                        continue

                    # 5. 相似度计算（碎片用 max linkage，主簇用 average linkage）
                    sim = self._cluster_similarity(ci, cj)

                    if sim > best_sim:
                        best_sim = sim
                        best_pair = (i, j)

            # 2b. 终止条件：最相似簇对也低于阈值
            if best_sim < self.threshold or best_pair is None:
                logger.info(
                    "Layer2ClusterStage: cAHC end after %d iters: %d clusters (best_sim=%.4f < threshold=%.2f)",
                    iteration,
                    len(clusters),
                    best_sim if best_sim >= 0 else 0,
                    self.threshold,
                )
                break

            # 2c. Phase 1：通过 _try_merge 检查合并合法性
            i, j = best_pair
            merged = self._try_merge(clusters[i], clusters[j])

            if merged is None:
                # 合并被拒绝，加入黑名单，后续跳过这对
                sorted_ids = sorted([clusters[i].cluster_id, clusters[j].cluster_id])
                pair_key: tuple[str, str] = (sorted_ids[0], sorted_ids[1])
                self._blacklist_pair(pair_key)
                logger.debug(
                    "cAHC merge rejected (blacklisted): %s + %s",
                    clusters[i].cluster_id,
                    clusters[j].cluster_id,
                )
                continue

            logger.debug(
                "cAHC merge: %s + %s -> %s, sim=%.4f, remaining=%d",
                clusters[i].cluster_id,
                clusters[j].cluster_id,
                merged.cluster_id,
                best_sim,
                len(clusters) - 1,
            )

            # 从列表中移除旧簇，加入新簇
            new_clusters: list[Cluster] = []
            for k in range(len(clusters)):
                if k != i and k != j:
                    new_clusters.append(clusters[k])
            new_clusters.append(merged)
            clusters = new_clusters

        return clusters

    def _post_merge_low_consistency(self, clusters: list[Cluster]) -> list[Cluster]:
        """后处理：合并低一致性同 chunk 簇。

        动机：MOSS 对同一 speaker 可能在单个 chunk 内拆成多个 local speaker，
        导致 cAHC 无法合并（cannot_link=same_chunk）。这些簇通常内部一致性很低。

        策略（两阶段）：
        阶段 1：遍历 by_chunk，收集 merge 操作（不修改 clusters）
        阶段 2：批量执行 merge，更新 clusters，用 merged_indices 防止重复合并

        Args:
            clusters: cAHC 输出的簇列表

        Returns:
            合并后的簇列表
        """
        iteration = 0
        while True:
            iteration += 1
            if iteration > 100:
                logger.error("post_merge: iteration limit reached, aborting")
                break

            # 1. 找出低一致性同 chunk 簇
            low_cons_clusters: list[Cluster] = [
                c for c in clusters if c.total_consistency < self.low_consistency_threshold
            ]
            if len(low_cons_clusters) < 2:
                break

            # 2. 按 chunk 分组（只保留单 chunk 簇）
            by_chunk: dict[int, list[Cluster]] = {}
            for c in low_cons_clusters:
                chs = c.chunks
                if len(chs) == 1:
                    chunk_id = next(iter(chs))
                    by_chunk.setdefault(chunk_id, []).append(c)

            # 3. 对每个 chunk 内的低一致性簇贪心合并（两阶段）
            any_merge = False
            for chunk_id, chunk_clusters in by_chunk.items():
                if len(chunk_clusters) < 2:
                    continue

                # --- 阶段 1：收集 merge 操作（不修改 clusters）---
                pairs: list[tuple[float, int, int]] = [
                    (self._cosine_similarity(chunk_clusters[i].center, chunk_clusters[j].center), i, j)
                    for i in range(len(chunk_clusters))
                    for j in range(i + 1, len(chunk_clusters))
                ]
                pairs.sort(reverse=True)

                used: set[int] = set()
                merge_ops: list[tuple[int, int, float]] = []  # (keep_idx, discard_idx, sim)
                for sim, i, j in pairs:
                    if i in used or j in used:
                        continue
                    if sim < self.low_consistency_merge_sim:
                        break
                    merge_ops.append((i, j, sim))
                    used.add(i)
                    used.add(j)

                # --- 阶段 2：批量执行 merge ---
                merged_indices: set[int] = set()
                for keep_i, discard_j, sim in merge_ops:
                    if keep_i in merged_indices or discard_j in merged_indices:
                        continue  # 已被处理，跳过

                    merged = self.merge_clusters(chunk_clusters[keep_i], chunk_clusters[discard_j])

                    # 在 clusters 中查找并替换/移除（通过对象引用）
                    new_clusters: list[Cluster] = []
                    for k, c in enumerate(clusters):
                        if c is chunk_clusters[discard_j]:
                            continue  # 跳过被吞并的
                        if c is chunk_clusters[keep_i]:
                            new_clusters.append(merged)  # 替换为 merged
                        else:
                            new_clusters.append(c)
                    clusters = new_clusters
                    merged_indices.add(keep_i)
                    merged_indices.add(discard_j)
                    any_merge = True
                    logger.info(
                        "Layer2ClusterStage: post-merged low-consistency clusters in chunk %d "
                        "(sim=%.4f, threshold=%.2f)",
                        chunk_id,
                        sim,
                        self.low_consistency_merge_sim,
                    )

            if not any_merge:
                break

        return clusters

    def _post_merge_global(self, clusters: list[Cluster]) -> list[Cluster]:
        """全局后合并：跨 chunk + 高相似度就合并。

        与 _post_merge_low_consistency 互补：
        - low_consistency: 处理同 chunk 低一致性（<0.55）
        - global: 处理跨 chunk 高相似度（>0.75）

        变更（Phase 0.5）：对碎片放宽 same_chunk 约束。
        - 双方都是主簇 → 执行 same_chunk 约束（MOSS 在 chunk 内区分不同 speaker 是可靠的）
        - 至少一方是碎片 → 放宽 same_chunk，改用时间冲突检查（碎片通常是 MOSS 内漂移产物）

        动机：cAHC 的 cannot_link 约束可能导致同 chunk 内的高相似簇无法合并，
        或者 cAHC 迭代过程中因为阈值边界漏掉某些跨 chunk 的高相似簇。
        这层 post-merge 作为兜底，确保高相似度簇最终能合并。

        Args:
            clusters: cAHC + low_cons post-merge 后的簇列表

        Returns:
            合并后的簇列表
        """
        high_sim_threshold = self.global_post_merge_sim
        iteration = 0
        while True:
            iteration += 1
            if iteration > 200:
                logger.error("post_merge_global: iteration limit reached (%d), aborting", iteration)
                break

            # 找最相似的一对（跨 chunk 或涉及碎片）
            best_sim = -1.0
            best_pair: tuple[int, int] | None = None

            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    ci, cj = clusters[i], clusters[j]

                    # 碎片判定
                    ci_is_fragment = self._is_fragment(ci)
                    cj_is_fragment = self._is_fragment(cj)

                    # 同 chunk 约束：至少一方是碎片时放宽
                    if self._clusters_same_chunk(ci, cj):
                        if not (ci_is_fragment or cj_is_fragment):
                            # 双方都是主簇，执行 same_chunk 约束
                            # 例外：中心相似度极高时允许合并（解决 ReDimNet2 等高方差嵌入的
                            # same_chunk 过度阻塞问题，如 G01/G03 center_sim=0.85）
                            center_sim = self._cosine_similarity(ci.center, cj.center)
                            if center_sim >= self.global_same_chunk_center_override:
                                logger.info(
                                    "Layer2ClusterStage: global_same_chunk_center_override triggered: "
                                    "%s + %s, center_sim=%.4f >= threshold=%.2f",
                                    ci.cluster_id,
                                    cj.cluster_id,
                                    center_sim,
                                    self.global_same_chunk_center_override,
                                )
                                pass  # 允许合并，跳过 same_chunk 检查
                            else:
                                logger.debug(
                                    "Layer2ClusterStage: global_same_chunk_center_override rejected: "
                                    "%s + %s, center_sim=%.4f < threshold=%.2f",
                                    ci.cluster_id,
                                    cj.cluster_id,
                                    center_sim,
                                    self.global_same_chunk_center_override,
                                )
                                continue
                        # 至少一方是碎片，放宽 same_chunk
                        # ★ Phase 1 bugfix：用 _clusters_time_compatible 替代 _time_compatible
                        if not self._clusters_time_compatible(ci, cj):
                            continue
                    else:
                        # 跨 chunk 对：★ Phase 1 bugfix：新增时间冲突检查
                        # 之前此分支无条件合并（仅检查相似度），导致 G06 垃圾回收站
                        if not self._clusters_time_compatible(ci, cj):
                            continue

                    # 相似度：碎片用 max linkage，主簇用质心（统一为 _post_merge_similarity）
                    sim = self._post_merge_similarity(ci, cj)

                    if sim > best_sim:
                        best_sim = sim
                        best_pair = (i, j)

            if best_sim < high_sim_threshold or best_pair is None:
                logger.info(
                    "Layer2ClusterStage: post_merge_global end: %d clusters (best_sim=%.4f < threshold=%.2f)",
                    len(clusters),
                    best_sim if best_sim >= 0 else 0,
                    high_sim_threshold,
                )
                break

            i, j = best_pair
            logger.info(
                "Layer2ClusterStage: post_merge_global: %s + %s -> sim=%.4f, remaining=%d",
                clusters[i].cluster_id,
                clusters[j].cluster_id,
                best_sim,
                len(clusters) - 1,
            )
            merged = self.merge_clusters(clusters[i], clusters[j])

            # 从列表中移除旧簇，加入新簇
            new_clusters: list[Cluster] = []
            for k in range(len(clusters)):
                if k != i and k != j:
                    new_clusters.append(clusters[k])
            new_clusters.append(merged)
            clusters = new_clusters

        return clusters

    def _validate_with_expected_k(self, clusters: list[Cluster]) -> list[Cluster]:
        """后处理验证：用预期参会人数做软约束，只合并碎片簇。

        策略：
        - 如果簇数 == expected_k：不做任何改动
        - 如果簇数 > expected_k：按 total_weight 从小到大排序，
          优先合并碎片簇（< fragment_duration_threshold），直到簇数 == expected_k
        - 如果簇数 < expected_k：记录 WARNING（无法安全拆分簇）
        - 如果 expected_k 未设置：直接返回原簇列表

        关键约束：**只合并碎片簇，不合并主簇**。
        主簇（total_weight >= threshold）即使导致簇数 > expected_k 也不合并。

        Args:
            clusters: 聚类完成后的簇列表

        Returns:
            合并后的簇列表
        """
        if self.expected_speaker_count is None:
            return clusters

        expected_k = self.expected_speaker_count
        n = len(clusters)

        if n == expected_k:
            logger.info(
                "Layer2ClusterStage: validate_with_expected_k — %d clusters == expected %d, skip",
                n,
                expected_k,
            )
            return clusters

        if n < expected_k:
            logger.warning(
                "Layer2ClusterStage: validate_with_expected_k — %d clusters < expected %d, "
                "cannot safely split clusters",
                n,
                expected_k,
            )
            return clusters

        # n > expected_k: 需要合并 (n - expected_k) 个簇
        # 按 total_weight 升序排列，优先合并碎片
        sorted_clusters = sorted(clusters, key=lambda c: c.total_weight)

        merges_needed = n - expected_k
        merged_indices: set[str] = set()  # 已被合并掉的簇 ID
        actions: list[str] = []

        for idx in range(len(sorted_clusters)):
            if merges_needed <= 0:
                break
            cluster = sorted_clusters[idx]
            if cluster.cluster_id in merged_indices:
                continue

            is_fragment = cluster.total_weight < self.fragment_duration_threshold

            # ★ Phase 1 bugfix：只合并碎片簇，不合并主簇
            # 主簇即使导致簇数 > expected_k 也不合并
            if not is_fragment:
                continue

            # 碎片簇：两轮查找 target
            # 第一轮：找同样碎片的簇（fragment-fragment 优先）
            # 第二轮：找最大的主簇（fragment 合并到主簇）
            best_sim = -1.0
            best_target = -1
            # 第一轮：碎片目标
            for j, other in enumerate(sorted_clusters):
                if j == idx or other.cluster_id in merged_indices:
                    continue
                if other.total_weight >= self.fragment_duration_threshold:
                    continue  # 跳过主簇
                if not self._clusters_time_compatible(cluster, other):
                    continue
                sim = self._cosine_similarity(cluster.center, other.center)
                if sim > best_sim:
                    best_sim = sim
                    best_target = j
            # 第二轮：主簇目标（仅第一轮未找到时）
            if best_target < 0:
                # 按 total_weight 降序，优先合并到最大的主簇
                for j, other in enumerate(sorted_clusters):
                    if j == idx or other.cluster_id in merged_indices:
                        continue
                    if other.total_weight < self.fragment_duration_threshold:
                        continue  # 跳过碎片
                    if not self._clusters_time_compatible(cluster, other):
                        continue
                    sim = self._cosine_similarity(cluster.center, other.center)
                    if sim > best_sim:
                        best_sim = sim
                        best_target = j
            if best_target >= 0 and best_sim >= 0.5:  # 至少要有 0.5 相似度才合并
                target = sorted_clusters[best_target]
                logger.info(
                    "Layer2ClusterStage: merge fragment %s (%.1fs) → %s (%.1fs), sim=%.4f",
                    cluster.cluster_id,
                    cluster.total_weight,
                    target.cluster_id,
                    target.total_weight,
                    best_sim,
                )
                merged = self.merge_clusters(target, cluster)
                # M5：保留 target cluster_id，避免 fragment id 字典序更小时被最终过滤误丢
                merged.cluster_id = target.cluster_id
                # 替换 target 为 merged
                sorted_clusters[best_target] = merged
                merged_indices.add(cluster.cluster_id)
                merges_needed -= 1
                actions.append(
                    f"fragment {cluster.cluster_id}({cluster.total_weight:.1f}s) → "
                    f"{target.cluster_id}({target.total_weight:.1f}s, sim={best_sim:.3f})"
                )
            else:
                # 找不到足够相似的簇，跳过（保留碎片）
                logger.info(
                    "Layer2ClusterStage: fragment %s (%.1fs) has no similar partner, keeping",
                    cluster.cluster_id,
                    cluster.total_weight,
                )

        if actions:
            logger.info(
                "Layer2ClusterStage: validate_with_expected_k — %d merges applied: %s",
                len(actions),
                "; ".join(actions),
            )
        else:
            logger.info(
                "Layer2ClusterStage: validate_with_expected_k — %d → %d clusters, "
                "no merges applied (fragments lacked similar partners)",
                n,
                len(sorted_clusters) - len(merged_indices),
            )

        # 过滤掉已合并的簇
        final_clusters = [c for c in sorted_clusters if c.cluster_id not in merged_indices]
        return final_clusters

    @staticmethod
    def _can_merge(item_a: ClusterItem, item_b: ClusterItem) -> bool:
        """检查两个 item 是否可以合并。

        硬规则：同 chunk 内任意两个局部 speaker 绝对不能合并。
        """
        return item_a.chunk_idx != item_b.chunk_idx

    @staticmethod
    def _clusters_same_chunk(cluster_a: Cluster, cluster_b: Cluster) -> bool:
        """检查两个簇是否共享同一个 chunk。

        如果共享任意 chunk，则不能合并（cannot_link=same_chunk 约束）。
        """
        return bool(cluster_a.chunks & cluster_b.chunks)

    def _assign_low_conf(
        self,
        low_conf: list[ClusterItem],
        clusters: list[Cluster],
    ) -> list[dict[str, Any]]:
        """分配低置信项到最近簇。

        修复：
        1. ★ Phase 1 bugfix：分配前增加时间冲突检查，防止跨 chunk 时间重叠的
           不同说话人被错误合并
        2. ★ Phase 1 bugfix：force assignment 增加相似度下限
           (min_low_conf_assignment_sim)，低于此值的 low_conf item 不再分配，
           改为记录为 unassigned

        低置信项如果找不到相似度 >= threshold 的簇，不新建簇，
        而是强制分配给全局最近的簇（即使相似度低），避免簇数膨胀。

        Args:
            low_conf: 低置信聚类项
            clusters: 已有簇

        Returns:
            分配结果列表
        """
        assignments: list[dict[str, Any]] = []

        for item in low_conf:
            if not clusters:
                continue  # 无簇可分配

            # 找到最近的簇（同 chunk 不分配 + 时间冲突不分配）
            best_cluster = None
            best_sim = -1.0

            for cluster in clusters:
                # 同 chunk 不分配（与 cAHC 保持一致）
                if any(m.chunk_idx == item.chunk_idx for m in cluster.items):
                    continue
                # ★ Phase 1 bugfix：时间冲突检查
                if not self._item_cluster_time_compatible(item, cluster):
                    continue
                sim = self._cosine_similarity(item.embedding, cluster.center)
                if sim > best_sim:
                    best_sim = sim
                    best_cluster = cluster

            if best_cluster is not None:
                # ★ Phase 1 bugfix：相似度低于下限时放弃分配
                if best_sim < self.min_low_conf_assignment_sim:
                    logger.warning(
                        "Layer2ClusterStage: low_conf item %s best_sim=%.4f < "
                        "min_assignment_sim=%.2f, leaving unassigned",
                        item.key,
                        best_sim,
                        self.min_low_conf_assignment_sim,
                    )
                    continue

                # 正常分配（无论相似度高低，都分配给最近的簇）
                if best_sim < self.low_conf_threshold:
                    logger.warning(
                        "Layer2ClusterStage: low_conf item %s best_sim=%.4f < "
                        "threshold=%.2f, force-assign to cluster %s",
                        item.key,
                        best_sim,
                        self.low_conf_threshold,
                        best_cluster.cluster_id,
                    )
                best_cluster.items.append(item)
                # 更新簇中心
                total_weight = best_cluster.total_weight
                item_weight = item.total_dur
                if total_weight + item_weight > 0:
                    new_center = (best_cluster.center * total_weight + item.embedding * item_weight) / (
                        total_weight + item_weight
                    )
                    best_cluster.center = new_center

                # Parse item_key (format: "chunk_idx:local_speaker")
                _parts = item.key.split(":", 1)
                assignments.append(
                    {
                        "item_key": item.key,
                        "chunk_id": int(_parts[0]) if len(_parts) > 0 else 0,
                        "local_speaker": int(_parts[1]) if len(_parts) > 1 else -1,
                        "cluster_id": best_cluster.cluster_id,
                        "similarity": round(best_sim, 4),
                        "force_assigned": best_sim < self.low_conf_threshold,
                    }
                )

        return assignments

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """计算余弦相似度。

        Args:
            a: 向量 A
            b: 向量 B

        Returns:
            余弦相似度 [-1, 1]
        """
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < 1e-8 or norm_b < 1e-8:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
