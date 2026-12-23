"""SessionData — pipeline 单一真相源（v3.0 改动 A）。

替代现有 ``context: dict`` 传递机制：所有 stage 输出以领域对象
（Sentence / Cluster / SplitPoint / BridgeCache / SilenceSegment）
存放在具名字段中；磁盘物化由各 stage 的 ``materialize_to_disk(session)``
负责（N2）；断点续传通过 ``save_snapshot`` / ``load_snapshot`` 实现（N3）。

注意：含 NDArray 字段，必须 ``arbitrary_types_allowed=True``（N1）。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from meeting_minutes_agent.schemas.moss_td_types import (
    BridgeCache,
    Cluster,
    ClusterItem,
    SilenceSegment,
    SplitPoint,
)
from meeting_minutes_agent.schemas.schemas import MeetingReport, Sentence
from meeting_minutes_agent.schemas.session_types import NDArray

logger = logging.getLogger(__name__)


class SessionData(BaseModel):
    """Pipeline 会话状态：身份 + 音频 + stage 输出 + 大数据 + 执行状态。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)  # N1：NDArray 字段必需

    # --- 身份 ---
    job_key: str = ""
    meeting_dir: Path | None = None  # N4：纯内存 session（如单测）可不带目录
    pipeline_type: str = "meeting_moss_v2"
    snapshot_version: int = 1
    meeting_name: str | None = None  # materialize 用（meeting_id 优先，fallback job_key）

    # --- 音频 ---
    audio_path: Path | None = None
    audio_duration: float = 0.0
    audio_sample_rate: int = 16000

    # --- stage 输出（内存，领域对象） ---
    silence_segments: list[SilenceSegment] = Field(default_factory=list)
    speech_segments: list[dict[str, float]] = Field(default_factory=list)
    chunks: list[dict[str, Any]] = Field(default_factory=list)
    split_points: list[SplitPoint] = Field(default_factory=list)
    bridge_caches: list[BridgeCache] = Field(default_factory=list)
    merged_segments: list[dict[str, Any]] = Field(default_factory=list)
    local_speaker_aggregated: dict[str, Any] = Field(default_factory=dict)
    cluster_mapping: dict[str, str] = Field(default_factory=dict)
    global_speaker_count: int = 0
    clusters: list[Cluster] = Field(default_factory=list)
    bridge_conflicts: dict[str, Any] = Field(default_factory=dict)
    short_speakers: list[dict[str, Any]] = Field(default_factory=list)
    low_conf_assignments: list[dict[str, Any]] = Field(default_factory=list)
    merge_stats: dict[str, Any] = Field(default_factory=dict)
    speaker_index: dict[str, Any] = Field(default_factory=dict)
    overlap_debug_records: list[dict[str, Any]] = Field(default_factory=list)
    final_segments: list[Sentence] = Field(default_factory=list)  # N5：final_merge_dedup 产出
    sentences: list[Sentence] = Field(default_factory=list)  # N5：correction 后
    speaker_map: dict[str, str] = Field(default_factory=dict)  # minutes 解析后 speaker_id -> display_name
    coverage: dict[str, Any] = Field(default_factory=dict)
    split_ratio: dict[str, Any] = Field(default_factory=dict)
    report: MeetingReport | None = None  # N5：minutes 产出

    # --- 大数据（N1/N3） ---
    segment_embeddings: NDArray | None = None
    segment_embeddings_npz_path: Path | None = None
    segment_embeddings_index_path: Path | None = None
    chunks_wav_dir: Path | None = None
    bridge_cache_dir: Path | None = None
    cluster_centers_npz_path: Path | None = None
    clusters_npz_path: Path | None = None  # N3：clusters npz sidecar（方案 B）

    # --- 状态 ---
    stage_completed: set[str] = Field(default_factory=set)
    config_snapshot: dict[str, Any] = Field(default_factory=dict)

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def is_stage_completed(self, stage_name: str) -> bool:
        """判断 stage 是否已完成（断点续传跳过依据）。"""
        return stage_name in self.stage_completed

    def mark_stage_completed(self, stage_name: str) -> None:
        """标记 stage 完成。"""
        self.stage_completed.add(stage_name)

    # ------------------------------------------------------------------
    # 快照（N3）
    # ------------------------------------------------------------------

    def save_snapshot(self) -> Path | None:
        """保存会话快照到 ``meeting_dir/session_snapshot.json``。

        ``meeting_dir`` 为 None（纯内存 session）时直接返回 None，不落盘。

        大数据 / 原始数组不直接进 JSON：

        - ``segment_embeddings`` >10MB：写 npz 到
          ``05_embeddings/segment_embeddings.npz``（key ``data``），
          快照里只记路径并临时清空内存引用（保存完成后恢复，
          不破坏进程内状态，P0-1）。
        - ``clusters``（含原始 np.ndarray，无法 JSON 序列化）：
          写 npz sidecar 到 ``06_layer2_cluster/session_clusters.npz``，
          JSON 快照排除 ``clusters`` 字段。

        Returns:
            快照文件路径；``meeting_dir`` 为 None 时返回 None。
        """
        if self.meeting_dir is None:
            return None
        emb_backup = self.segment_embeddings
        try:
            # 检查 >10MB fallback
            if self.segment_embeddings is not None:
                size_mb = self.segment_embeddings.nbytes / 1024 / 1024
                if size_mb > 10:
                    npz_path = self.meeting_dir / "05_embeddings/segment_embeddings.npz"
                    npz_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(npz_path, data=self.segment_embeddings)
                    self.segment_embeddings_npz_path = npz_path
                    self.segment_embeddings = None  # 清空内存引用（finally 恢复，P0-1）
                    logger.info(
                        "segment_embeddings (%.1f MB) exceeds 10MB, falling back to path-only snapshot",
                        size_mb,
                    )

            # clusters → npz sidecar（原始 ndarray 无法 JSON 序列化）
            if self.clusters:
                self._save_clusters_sidecar()

            snapshot_path = self.meeting_dir / "session_snapshot.json"
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            snapshot_path.write_text(self.model_dump_json(indent=2, exclude={"clusters"}), encoding="utf-8")
            return snapshot_path
        finally:
            # P0-1：恢复内存引用，save_snapshot 不得破坏进程内状态
            self.segment_embeddings = emb_backup

    def _save_clusters_sidecar(self) -> None:
        """将 clusters 写入 npz sidecar（``06_layer2_cluster/session_clusters.npz``）。

        npz 内容：

        - ``centers``: (n_clusters, dim) 簇中心矩阵
        - ``cluster_ids``: (n_clusters,) 簇 ID 数组（object）
        - ``item_embeddings``: (n_items, dim) 全部 item 嵌入矩阵（按簇顺序）
        - ``items_json``: JSON 字符串，每簇 item 元数据（不含 embedding）

        写入后记录路径到 ``self.clusters_npz_path``。
        """
        assert self.meeting_dir is not None  # save_snapshot 入口已检查 None（N4）
        npz_path = self.meeting_dir / "06_layer2_cluster/session_clusters.npz"
        npz_path.parent.mkdir(parents=True, exist_ok=True)

        all_items = [item for c in self.clusters for item in c.items]
        item_embeddings = (
            np.stack([item.embedding for item in all_items]) if all_items else np.zeros((0, 0), dtype=np.float32)
        )
        items_json = json.dumps(
            [
                {
                    "cluster_id": c.cluster_id,
                    "items": [{k: v for k, v in item.to_dict().items() if k != "embedding"} for item in c.items],
                }
                for c in self.clusters
            ],
            ensure_ascii=False,
        )

        np.savez(
            npz_path,
            centers=np.stack([c.center for c in self.clusters]),
            cluster_ids=np.array([c.cluster_id for c in self.clusters], dtype=object),
            item_embeddings=item_embeddings,
            items_json=np.array(items_json),
        )
        self.clusters_npz_path = npz_path
        logger.info("Saved %d clusters to sidecar: %s", len(self.clusters), npz_path)

    @classmethod
    def load_snapshot(cls, meeting_dir: Path) -> SessionData | None:
        """从 ``meeting_dir/session_snapshot.json`` 恢复会话。

        Args:
            meeting_dir: 输出目录（含 session_snapshot.json）

        Returns:
            恢复的 SessionData；快照不存在时返回 None。

        Raises:
            ValueError: 快照版本不受支持（snapshot_version != 1）。
        """
        snapshot_path = meeting_dir / "session_snapshot.json"
        if not snapshot_path.exists():
            return None
        data = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if data.get("snapshot_version") != 1:
            raise ValueError(f"Unsupported snapshot version: {data.get('snapshot_version')}")

        session = cls.model_validate(data)

        # ★ 回填 >10MB 的大文件
        if session.segment_embeddings is None and session.segment_embeddings_npz_path is not None:
            npz_path = Path(session.segment_embeddings_npz_path)
            if npz_path.exists():
                loaded = np.load(npz_path)
                session.segment_embeddings = loaded["data"].copy()
                logger.info("Restored segment_embeddings from %s", npz_path)
            else:
                logger.warning(
                    "segment_embeddings_npz_path recorded but file missing: %s",
                    npz_path,
                )

        # ★ 回填 clusters（npz sidecar）
        if not session.clusters and session.clusters_npz_path is not None:
            npz_path = Path(session.clusters_npz_path)
            if npz_path.exists():
                session.clusters = cls._load_clusters_sidecar(npz_path)
            else:
                logger.warning("clusters_npz_path recorded but file missing: %s", npz_path)

        return session

    @classmethod
    def _load_clusters_sidecar(cls, npz_path: Path) -> list[Cluster]:
        """从 npz sidecar 恢复 clusters。

        Args:
            npz_path: ``session_clusters.npz`` 路径

        Returns:
            Cluster 列表（文件无簇时为空列表）
        """
        with np.load(npz_path, allow_pickle=True) as npz:
            cluster_ids = npz["cluster_ids"]
            centers = npz["centers"]
            item_embeddings = npz["item_embeddings"]
            items_data = json.loads(str(npz["items_json"]))

        clusters: list[Cluster] = []
        emb_offset = 0
        for cluster_id, center, meta in zip(cluster_ids, centers, items_data):
            items = []
            for item_meta in meta["items"]:
                item_dict = {**item_meta, "embedding": item_embeddings[emb_offset].tolist()}
                emb_offset += 1
                items.append(ClusterItem.from_dict(item_dict))
            clusters.append(
                Cluster(
                    cluster_id=str(cluster_id),
                    items=items,
                    center=np.array(center, dtype=np.float32),
                )
            )
        return clusters
