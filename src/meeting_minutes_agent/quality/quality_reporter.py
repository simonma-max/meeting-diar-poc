"""质量报告编排层 + sklearn 可选依赖。

QualityReporter 是"消费者"，跨目录读取 08_final/、05_embeddings/、06_layer2_cluster/
产物是正常行为。文件缺失时对应指标返回 None，其他指标照常计算（降级策略）。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from meeting_minutes_agent.config import QualityConfig, load_config
from meeting_minutes_agent.quality.proxy_metrics import (
    confusion_proxy_inconsistency,
    confusion_proxy_silhouette,
    max_cluster_ratio,
    max_cluster_ratio_by_members,
    same_speaker_overlap_count,
    span_coverage,
    sum_coverage,
)
from meeting_minutes_agent.storage.db import PipelineStore

logger = logging.getLogger(__name__)


class QualityReporter:
    """质量指标计算与报告生成器。

    Args:
        meeting_dir: pipeline 输出目录（含 08_final/, 05_embeddings/, 06_layer2_cluster/）
        cfg: QualityConfig 配置
        job_key: job 标识（用于 DB metrics 写入）
        dataset: 数据集名称（用于阈值覆盖）
        verbose: 是否 stdout 输出告警
    """

    def __init__(
        self,
        meeting_dir: Path,
        cfg: QualityConfig,
        job_key: str | None = None,
        dataset: str | None = None,
        verbose: bool = False,
        store: PipelineStore | None = None,
    ) -> None:
        self.meeting_dir = meeting_dir
        self.cfg = cfg
        self.job_key = job_key
        self.dataset = dataset
        self.verbose = verbose
        self.store = store

    @classmethod
    def from_meeting_dir(
        cls,
        meeting_dir: Path | str,
        cfg: QualityConfig,
        job_key: str | None = None,
        dataset: str | None = None,
        verbose: bool = False,
        store: PipelineStore | None = None,
    ) -> "QualityReporter":
        """从 meeting_dir 路径构造。

        Args:
            meeting_dir: pipeline 输出目录路径
            cfg: QualityConfig 配置
            job_key: job 标识
            dataset: 数据集名称
            verbose: 是否 stdout 输出
            store: PipelineStore（可选，用于 DB metrics 写入）

        Returns:
            QualityReporter 实例
        """
        return cls(
            meeting_dir=Path(meeting_dir),
            cfg=cfg,
            job_key=job_key,
            dataset=dataset,
            verbose=verbose,
            store=store,
        )

    @classmethod
    def from_config_path(
        cls,
        config_path: str,
        meeting_dir: Path | str,
        job_key: str | None = None,
        dataset: str | None = None,
        verbose: bool = False,
        store: PipelineStore | None = None,
    ) -> "QualityReporter":
        """从 config.yaml 路径构造（自动加载 QualityConfig）。

        Args:
            config_path: config.yaml 路径
            meeting_dir: pipeline 输出目录
            job_key: job 标识
            dataset: 数据集名称
            verbose: 是否 stdout 输出
            store: PipelineStore

        Returns:
            QualityReporter 实例
        """
        cfg = load_config(config_path)
        return cls.from_meeting_dir(
            meeting_dir=meeting_dir,
            cfg=cfg.quality,
            job_key=job_key,
            dataset=dataset,
            verbose=verbose,
            store=store,
        )

    # ------------------------------------------------------------------
    # 核心计算
    # ------------------------------------------------------------------

    def compute_all(self) -> dict[str, Any]:
        """计算所有质量指标。

        Returns:
            质量报告 dict（可 JSON 序列化）
        """
        report: dict[str, Any] = {
            "audio_duration_s": 0.0,
            "coverage": {},
            "cluster_quality": {},
            "speaker_structure": {},
            "anomalies": [],
            "regressions": [],
        }

        # 1. 加载 segments
        segments = self._load_segments()
        if segments is None:
            logger.warning("final_transcript.json 缺失或格式错误，coverage 指标将返回 0.0")
            report["coverage"]["span_coverage"] = 0.0
            report["coverage"]["sum_coverage"] = 0.0
            report["coverage"]["n_segments"] = 0
            report["anomalies"].append("final_transcript.json missing or invalid")
        else:
            # 2. 计算 coverage
            audio_duration = self._infer_audio_duration(segments)
            report["audio_duration_s"] = audio_duration

            sc = span_coverage(segments, audio_duration)
            report["coverage"]["span_coverage"] = round(sc, 4)

            suc = sum_coverage(segments, audio_duration)
            report["coverage"]["sum_coverage"] = round(suc, 4)

            report["coverage"]["n_segments"] = len(segments)

            # 同 speaker 重叠对数量（structural invariant: 应为 0）
            oss = same_speaker_overlap_count(segments)
            report["coverage"]["same_speaker_overlap_count"] = oss

        # 3. 加载 clusters
        clusters = self._load_clusters()
        if clusters is not None:
            total_dur = sum(c.get("total_dur", 0.0) for c in clusters)
            n_clusters = len(clusters)
            report["cluster_quality"]["n_clusters"] = n_clusters
            report["cluster_quality"]["max_cluster_ratio"] = round(max_cluster_ratio(clusters, total_dur), 4)
            # Fix B: 按成员数计算的最大 cluster 占比（Spec 定义口径）
            report["cluster_quality"]["max_cluster_ratio_by_members"] = round(max_cluster_ratio_by_members(clusters), 4)

            # speaker structure — 从 cluster members 提取 local_speaker 统计
            # 注意: 这里的 "speakers" 指聚类前的 local speaker 数量，可能与 final_transcript 中的 global_speaker 数量不同
            speakers = set()
            durations = []
            for c in clusters:
                dur = c.get("total_dur", 0.0)
                durations.append(dur)
                for member in c.get("members", []):
                    speakers.add(member.get("local_speaker", ""))
            report["speaker_structure"] = {
                # Fix A: dual-dimension speaker count
                "n_local_speaker_id_types": len(speakers),  # ID 类型数（如 S01-S05 = 5）
                "cluster_duration_min_s": round(min(durations), 2) if durations else 0.0,
                "cluster_duration_max_s": round(max(durations), 2) if durations else 0.0,
                "cluster_total_duration_s": round(total_dur, 2),
            }
        else:
            report["cluster_quality"]["n_clusters"] = 0
            report["cluster_quality"]["max_cluster_ratio"] = 0.0
            report["cluster_quality"]["max_cluster_ratio_by_members"] = 0.0
            report["anomalies"].append("global_clusters.json missing")

        # 3b. 从 final_transcript 顶层 speakers 补充 speaker_structure（与 sum_coverage 同源）
        if segments is not None:
            transcript_speakers = self._load_transcript_speaker_summary()
            if transcript_speakers:
                report["speaker_structure"]["transcript_speakers"] = {
                    "n_speakers": len(transcript_speakers),
                    "total_duration_s": round(sum(v.get("total_dur", 0.0) for v in transcript_speakers.values()), 2),
                    "per_speaker": {
                        k: {"total_dur": v.get("total_dur"), "segment_count": v.get("segment_count")}
                        for k, v in transcript_speakers.items()
                    },
                }
                # Fix A: 补充 n_local_speaker_instances（来自 cluster mapping）
                mapping = self._load_mapping()
                if mapping:
                    report["speaker_structure"]["n_local_speaker_instances"] = len(mapping)

                # Fix C + D: cluster → transcript 一致性检查
                self._check_cluster_transcript_consistency(report, clusters, transcript_speakers, mapping)

        # 4. 加载 embeddings + aggregated
        self._compute_confusion_proxies(report, segments, clusters)

        # 5. 检查异常
        self._check_anomalies(report)

        # 6. 检查基线退化
        self._check_baseline(report)

        return report

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    def write(self, report: dict[str, Any]) -> Path:
        """写入质量报告。

        写入顺序：
        1. JSON（始终写入）→ meeting_dir / "09_audit/quality_report.json"
        2. 日志（WARNING/INFO）→ logger
        3. DB metrics（如果 job_key 存在）→ PipelineStore
        4. stdout（仅 verbose 且 anomalies 非空）→ print("QUALITY_WARN=...")

        Args:
            report: 质量报告 dict

        Returns:
            输出文件路径
        """
        out_path = self.meeting_dir / "09_audit" / "quality_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        # 日志
        self._log_report(report)

        # DB metrics
        if self.job_key is not None and self.store is not None:
            self._write_db_metrics(report)

        # stdout
        if self.verbose and report.get("anomalies"):
            print(f"QUALITY_WARN=anomalies: {report['anomalies']}", flush=True)

        return out_path

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _load_segments(self) -> list[dict] | None:
        """加载 final_transcript.json。"""
        path = self.meeting_dir / "08_final" / "final_transcript.json"
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # 兼容：可能是 {"segments": [...]} 或直接是 [...]
            if isinstance(data, dict) and "segments" in data:
                return data["segments"]
            if isinstance(data, list):
                return data
            return None
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("读取 final_transcript.json 失败: %s", e)
            return None

    def _load_clusters(self) -> list[dict] | None:
        """加载 global_clusters.json。

        支持两种格式：
        - 新版 dict: {"clusters": [...], "total_global_speakers": ...}
        - 旧版 list: [...]（直接返回）
        """
        path = self.meeting_dir / "06_layer2_cluster" / "global_clusters.json"
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data.get("clusters", [])
            return data  # type: ignore[return-value]
        except (json.JSONDecodeError,) as e:
            logger.warning("读取 global_clusters.json 失败: %s", e)
            return None

    def _load_aggregated(self) -> dict[str, Any] | None:
        """加载 local_speaker_aggregated.json。"""
        path = self.meeting_dir / "05_embeddings" / "local_speaker_aggregated.json"
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError,) as e:
            logger.warning("读取 local_speaker_aggregated.json 失败: %s", e)
            return None

    def _load_mapping(self) -> dict[str, str] | None:
        """加载 global_speaker_mapping.json。

        文件结构: {"cluster_mapping": {...}, "global_speaker_count": int}
        返回 cluster_mapping 子 dict。
        """
        path = self.meeting_dir / "06_layer2_cluster" / "global_speaker_mapping.json"
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data.get("cluster_mapping", {})
            return data  # type: ignore[return-value]
        except (json.JSONDecodeError,) as e:
            logger.warning("读取 global_speaker_mapping.json 失败: %s", e)
            return None

    def _load_transcript_speaker_summary(self) -> dict[str, Any] | None:
        """加载 final_transcript.json 顶层 speakers 汇总。

        返回 {speaker_id: {"total_dur": float, "segment_count": int}} 格式，
        与 sum_coverage 计算同源，避免与 cluster members 数据口径不一致。
        """
        path = self.meeting_dir / "08_final" / "final_transcript.json"
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # final_transcript.json 顶层 speakers 字段（dict 格式）
            if not isinstance(data, dict):
                return None
            speakers = data.get("speakers", {})
            if speakers:
                return speakers
            return None
        except (json.JSONDecodeError, TypeError) as e:
            logger.warning("读取 final_transcript.json speakers 失败: %s", e)
            return None

    def _check_cluster_transcript_consistency(
        self,
        report: dict[str, Any],
        clusters: list[dict] | None,
        transcript_speakers: dict[str, Any] | None,
        mapping: dict[str, str] | None,
    ) -> None:
        """Fix C + D: 检查 cluster → transcript 一致性。

        检测：
        - Cluster 消失（cluster 中有但 transcript 中没有的 speaker）
        - Cluster 膨胀（transcript 中某 speaker 时长 >> cluster 总时长）
        - 修正 data_gap 语义（不是"未覆盖"，而是"cluster 分配不一致"）
        """
        if clusters is None or transcript_speakers is None or mapping is None:
            return

        # 1. 构建 cluster 级别统计
        cluster_stats: dict[str, dict] = {}
        for c in clusters:
            # cluster 没有显式 ID，按 total_dur 排序后分配 G01..Gn
            pass  # 用 index 代替，后面按 duration 排序

        # 按 total_dur 降序排列，模拟 G01, G02, ...（零填充格式与 transcript 一致）
        sorted_clusters = sorted(clusters, key=lambda x: x.get("total_dur", 0), reverse=True)
        for idx, c in enumerate(sorted_clusters):
            cid = f"G{idx + 1:02d}"
            members = c.get("members", [])
            cluster_stats[cid] = {
                "total_dur": c.get("total_dur", 0.0),
                "n_members": len(members),
                "local_speakers": {m.get("local_speaker", "") for m in members},
            }

        # 2. transcript 中的 speaker 集合
        transcript_speaker_ids = set(transcript_speakers.keys())

        # 3. 检测 cluster 消失：cluster 中的 global_speaker 不在 transcript 中
        # 注意：cluster mapping 中的值是 G01..Gn 或 S01..Sn
        # 需要加载 global_speaker_mapping.json 来检查
        cluster_ids_in_transcript = set()
        cluster_ids_disappeared = []  # list of (seg_key, cluster_id)

        for seg_key, cluster_id in mapping.items():
            if cluster_id in transcript_speaker_ids:
                cluster_ids_in_transcript.add(cluster_id)
            else:
                cluster_ids_disappeared.append((seg_key, cluster_id))

        if cluster_ids_disappeared:
            unique_disappeared = sorted(set(cid for _, cid in cluster_ids_disappeared))
            # 计算消失的时长（从 mapping + aggregated）
            agg = self._load_aggregated()
            disappeared_dur = 0.0
            if agg:
                for seg_key, _ in cluster_ids_disappeared:
                    # mapping key 格式: "chunk_idx:local_num"
                    # agg key 格式: "chunk_idx_local_num"
                    agg_key = seg_key.replace(":", "_", 1)
                    if agg_key in agg:
                        disappeared_dur += agg[agg_key].get("total_duration", 0.0)

            report["anomalies"].append(
                f"cluster_disappearance: {len(unique_disappeared)} unique cluster IDs "
                f"({', '.join(unique_disappeared[:5])}{'...' if len(unique_disappeared) > 5 else ''}) "
                f"not found in final_transcript speakers. "
                f"Estimated lost duration: {disappeared_dur:.0f}s. "
                f"(likely reassigned by final_merge_dedup post-processing)"
            )

        # 4. 检测 cluster 膨胀：transcript 中某 speaker 时长 >> cluster 总时长
        # 从 cluster_stats 取最大的 cluster（G01）与 transcript 对比
        if sorted_clusters:
            largest_cluster_dur = sorted_clusters[0].get("total_dur", 0.0)
            largest_cluster_name = f"G{1:02d}"  # 最大 cluster 名称

            # 检查 transcript 中是否有同名 speaker
            if largest_cluster_name in transcript_speakers:
                transcript_dur = transcript_speakers[largest_cluster_name].get("total_dur", 0.0)
                if largest_cluster_dur > 0 and transcript_dur > largest_cluster_dur * 2.0:
                    ratio = transcript_dur / largest_cluster_dur
                    report["anomalies"].append(
                        f"cluster_expansion: {largest_cluster_name} duration in transcript "
                        f"({transcript_dur:.0f}s) is {ratio:.1f}x larger than cluster duration "
                        f"({largest_cluster_dur:.0f}s). "
                        f"Segments from other clusters were likely reassigned to {largest_cluster_name} "
                        f"by final_merge_dedup post-processing (e.g., short_segment_smooth)"
                    )

    def _load_embeddings(self) -> tuple[np.ndarray, list[str]] | None:
        """加载嵌入数据用于 silhouette 计算。

        优先使用 local_speaker_aggregated.json（flat embedding arrays），
        回退到 local_speaker_embeddings.npz（chunk-based 格式，需拼接）。
        """
        # --- 优先路径：aggregated 有 flat embedding arrays ---
        agg = self._load_aggregated()
        if agg is not None:
            embs = []
            labels = []
            for key, entry in agg.items():
                emb = entry.get("embedding")
                if emb is not None:
                    embs.append(emb)
                    # local_speaker 可能是 int 或 str
                    ls = entry.get("local_speaker", key)
                    labels.append(str(ls))
            if embs:
                return np.array(embs), labels

        # --- 回退路径：chunk-based npz ---
        path = self.meeting_dir / "05_embeddings" / "local_speaker_embeddings.npz"
        if not path.exists():
            return None
        try:
            data = np.load(path, allow_pickle=True)
            embeddings = data["embeddings"]
            idx_path = self.meeting_dir / "05_embeddings" / "local_speaker_index.json"
            if idx_path.exists():
                with open(idx_path, "r", encoding="utf-8") as f:
                    index = json.load(f)
                labels = [item.get("speaker", "") for item in index]
            else:
                labels = [f"S{i}" for i in range(len(embeddings))]
            return embeddings, labels
        except Exception as e:
            logger.warning("读取 local_speaker_embeddings.npz 失败: %s", e)
            return None

    def _infer_audio_duration(self, segments: list[dict]) -> float:
        """从 segments 推断音频时长。

        优先使用 max(end) 作为音频时长估计。
        如果 segments 为空，返回 0.0。
        """
        if not segments:
            return 0.0
        return max(s["end"] for s in segments)

    def _compute_confusion_proxies(
        self,
        report: dict[str, Any],
        segments: list[dict] | None,
        clusters: list[dict] | None,
    ) -> None:
        """计算 confusion proxy 指标（silhouette + inconsistency）。"""
        # --- silhouette ---
        emb_data = self._load_embeddings()
        aggregated = self._load_aggregated()
        mapping = self._load_mapping()
        silhouette_value: float | None = None
        if emb_data is not None:
            embeddings, labels = emb_data
            # ★ 优先使用 cAHC cluster labels（global_speaker_mapping.json）
            # 这样计算的是跨 chunk 一致性，而非 chunk 内局部一致性
            cluster_labels = None
            if mapping is not None and aggregated is not None:
                cluster_labels = []
                for key, emb_label in zip(aggregated.keys(), labels):
                    # aggregated key 格式: "chunk_idx_local_num"
                    # mapping key 格式: "chunk_idx:local_num"
                    mapping_key = key.replace("_", ":", 1)
                    cluster_id = mapping.get(mapping_key, "UNMAPPED")
                    cluster_labels.append(cluster_id)
            silhouette_value = confusion_proxy_silhouette(embeddings, labels, cluster_labels=cluster_labels)

        # --- inconsistency ---
        inconsistency_value: float | None = None
        if aggregated is not None and mapping is not None:
            inconsistency_value = confusion_proxy_inconsistency(aggregated, mapping)

        # 决定 source 和最终值
        if silhouette_value is not None:
            # ★ silhouette 可用：两个 proxy 都写入
            report["cluster_quality"]["confusion_proxy_silhouette"] = round(silhouette_value, 4)
            report["cluster_quality"]["confusion_proxy_inconsistency"] = (
                round(inconsistency_value, 4) if inconsistency_value is not None else None
            )
            report["cluster_quality"]["confusion_proxy_source"] = "silhouette"
        elif inconsistency_value is not None:
            report["cluster_quality"]["confusion_proxy_silhouette"] = None
            report["cluster_quality"]["confusion_proxy_inconsistency"] = round(inconsistency_value, 4)
            report["cluster_quality"]["confusion_proxy_source"] = "inconsistency_only"
        else:
            report["cluster_quality"]["confusion_proxy_silhouette"] = None
            report["cluster_quality"]["confusion_proxy_inconsistency"] = None
            report["cluster_quality"]["confusion_proxy_source"] = "no_data"
            report["anomalies"].append("embedding/mapping data missing for confusion proxy")

    def _check_anomalies(self, report: dict[str, Any]) -> None:
        """检查质量异常，追加到 anomalies 列表。"""
        thresholds = self.cfg.thresholds.resolve(self.dataset)
        coverage = report.get("coverage", {})
        cluster_quality = report.get("cluster_quality", {})

        # span_coverage
        sc = coverage.get("span_coverage")
        if sc is not None and sc < thresholds.span_coverage_min:
            report["anomalies"].append(f"span_coverage {sc:.4f} < threshold {thresholds.span_coverage_min}")

        # sum_coverage
        suc = coverage.get("sum_coverage")
        if suc is not None:
            if suc < thresholds.sum_coverage_min:
                report["anomalies"].append(f"sum_coverage {suc:.4f} < threshold {thresholds.sum_coverage_min}")
            elif suc > thresholds.sum_coverage_max:
                report["anomalies"].append(f"sum_coverage {suc:.4f} > threshold {thresholds.sum_coverage_max}")

        # silhouette: mapped to [0,1] where higher = worse
        # original silhouette S → mapped M = 1 - (S + 1) / 2
        # anomaly when original S < silhouette_min ↔ M > (1 - silhouette_min) / 2
        sil = cluster_quality.get("confusion_proxy_silhouette")
        if sil is not None:
            sil_thresh = thresholds.silhouette_min
            mapped_thresh = (1.0 - sil_thresh) / 2  # e.g. 0.30 → 0.35
            if sil > mapped_thresh:
                report["anomalies"].append(
                    f"confusion_proxy_silhouette {sil:.4f} > threshold {mapped_thresh:.4f} (indicates poor clustering)"
                )

        # max_cluster_ratio (by_duration)
        mcr = cluster_quality.get("max_cluster_ratio")
        if mcr is not None and mcr > thresholds.max_cluster_ratio_max:
            report["anomalies"].append(
                f"max_cluster_ratio (by_duration) {mcr:.4f} > threshold {thresholds.max_cluster_ratio_max}"
            )

        # max_cluster_ratio (by_members) — Fix B: Spec 定义口径
        mcr_m = cluster_quality.get("max_cluster_ratio_by_members")
        if mcr_m is not None and mcr_m > thresholds.max_cluster_ratio_max:
            report["anomalies"].append(
                f"max_cluster_ratio (by_members) {mcr_m:.4f} > threshold {thresholds.max_cluster_ratio_max}"
            )

        # P0-3: data integrity — n_clusters > 0 but max_cluster_ratio == 0.0
        n_clusters = cluster_quality.get("n_clusters", 0)
        if n_clusters > 0 and mcr is not None and mcr == 0.0:
            report["anomalies"].append(
                "data_integrity: n_clusters>0 but max_cluster_ratio=0 "
                "(likely field name mismatch in global_clusters.json)"
            )

        # P1-1: confusion_proxy_inconsistency threshold
        inc = cluster_quality.get("confusion_proxy_inconsistency")
        if inc is not None and inc > thresholds.confusion_proxy_inconsistency_max:
            report["anomalies"].append(
                f"confusion_proxy_inconsistency {inc:.4f} > threshold {thresholds.confusion_proxy_inconsistency_max} "
                f"(cluster internal consistency ~{1.0 - inc:.3f}, below merge threshold)"
            )

        # Structural invariant: same-speaker overlap count should be 0
        oss = coverage.get("same_speaker_overlap_count")
        if oss is not None and oss > thresholds.same_speaker_overlap_max:
            report["anomalies"].append(
                f"same_speaker_overlap {oss} > threshold {thresholds.same_speaker_overlap_max} "
                "(indicates _merge_same_speaker_adjacent did not merge all adjacent same-speaker segments)"
            )

    def _check_baseline(self, report: dict[str, Any]) -> None:
        """检查基线退化（可选）。"""
        if not self.cfg.baseline.enabled:
            return

        baseline_path = self.cfg.baseline.path
        if baseline_path is None:
            return

        try:
            with open(baseline_path, "r", encoding="utf-8") as f:
                baseline = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            logger.warning("读取基线文件 %s 失败: %s", baseline_path, e)
            return

        tolerance = self.cfg.baseline.tolerance
        regressions: list[str] = []

        for metric_name, value in report.get("coverage", {}).items():
            if isinstance(value, (int, float)) and metric_name in baseline:
                baseline_val = baseline[metric_name]
                if baseline_val > 0 and value < baseline_val * (1 - tolerance):
                    regressions.append(
                        f"{metric_name} {value:.4f} degraded below baseline {baseline_val:.4f} (tolerance {tolerance})"
                    )

        for metric_name, value in report.get("cluster_quality", {}).items():
            if isinstance(value, (int, float)) and metric_name in baseline:
                baseline_val = baseline[metric_name]
                if baseline_val > 0 and value > baseline_val * (1 + tolerance):
                    regressions.append(
                        f"{metric_name} {value:.4f} degraded above baseline {baseline_val:.4f} (tolerance {tolerance})"
                    )

        report["regressions"] = regressions

    def _log_report(self, report: dict[str, Any]) -> None:
        """将质量报告写入日志。"""
        coverage = report.get("coverage", {})
        cluster_quality = report.get("cluster_quality", {})

        ss = report.get("speaker_structure", {})
        logger.info(
            "Quality report: span_coverage=%.4f, sum_coverage=%.4f, n_clusters=%s, "
            "max_cluster_ratio_dur=%.4f, max_cluster_ratio_members=%.4f, "
            "n_local_id_types=%s, n_local_instances=%s, n_transcript_speakers=%s",
            coverage.get("span_coverage", 0.0),
            coverage.get("sum_coverage", 0.0),
            cluster_quality.get("n_clusters", 0),
            cluster_quality.get("max_cluster_ratio", 0.0),
            cluster_quality.get("max_cluster_ratio_by_members", 0.0),
            ss.get("n_local_speaker_id_types", 0),
            ss.get("n_local_speaker_instances", 0),
            ss.get("transcript_speakers", {}).get("n_speakers", 0),
        )

        if report.get("anomalies"):
            logger.warning("Quality anomalies: %s", report["anomalies"])
        if report.get("regressions"):
            logger.warning("Quality regressions: %s", report["regressions"])

    def _write_db_metrics(self, report: dict[str, Any]) -> None:
        """将质量指标写入 SQLite metrics 表。

        Args:
            report: 质量报告 dict
        """
        if self.store is None or self.job_key is None:
            return

        coverage = report.get("coverage", {})
        cluster_quality = report.get("cluster_quality", {})

        metrics_to_write: list[tuple[str, float]] = [
            ("quality.span_coverage", coverage.get("span_coverage", 0.0)),
            ("quality.sum_coverage", coverage.get("sum_coverage", 0.0)),
        ]

        # confusion_proxy_inconsistency
        inc = cluster_quality.get("confusion_proxy_inconsistency")
        if inc is not None:
            metrics_to_write.append(("quality.confusion_proxy_inconsistency", inc))

        # confusion_proxy_silhouette
        sil = cluster_quality.get("confusion_proxy_silhouette")
        if sil is not None:
            metrics_to_write.append(("quality.confusion_proxy_silhouette", sil))

        # max_cluster_ratio (by_duration)
        mcr = cluster_quality.get("max_cluster_ratio")
        if mcr is not None:
            metrics_to_write.append(("quality.max_cluster_ratio", mcr))

        # max_cluster_ratio (by_members) — Fix B
        mcr_m = cluster_quality.get("max_cluster_ratio_by_members")
        if mcr_m is not None:
            metrics_to_write.append(("quality.max_cluster_ratio_by_members", mcr_m))

        for name, value in metrics_to_write:
            try:
                self.store.metric(self.job_key, "quality", name, float(value))
            except Exception as e:
                logger.warning("DB metrics write failed for %s: %s", name, e)
