"""MOSS-TD pipeline 共享数据结构。

包含桥接缓存、切分点、修复动作、聚类项等核心 dataclass。
v3.0：从 stages/common/moss_td_types.py 迁入 schemas 包；
Cluster/ClusterItem 自 stages/moss_td/layer2_cluster.py 迁入（供 SessionData 引用）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, eq=False)
class BridgeCache:
    """切分点桥接缓存：声纹嵌入 + 相似度（不存原始音频，避免内存泄漏）。

    原始音频在 Stage 执行完毕后立即释放，仅落盘嵌入向量和元数据。

    Args:
        split_idx: 切分点序号
        split_time: 切分时间点（秒）
        left_emb: 左侧声纹嵌入（numpy ndarray，维度取决于 embedding service：
            CAM++=192, ReDimNet2=192, eres2net=512）
        right_emb: 右侧声纹嵌入（numpy ndarray，维度同上）
        sim: 桥接相似度（余弦相似度，-1~1）
        quality: 桥接质量等级 "high" | "medium" | "low"
        left_speech_dur: 左侧有效语音时长（秒），VAD 过滤后的语音时长
        right_speech_dur: 右侧有效语音时长（秒），VAD 过滤后的语音时长
        left_voice_ratio: 左侧语音占比 = left_speech_dur / window，0.0~1.0
        right_voice_ratio: 右侧语音占比 = right_speech_dur / window，0.0~1.0
    """

    split_idx: int
    split_time: float
    left_emb: Any  # numpy ndarray
    right_emb: Any  # numpy ndarray
    sim: float
    quality: str  # "high" | "medium" | "low"
    left_speech_dur: float
    right_speech_dur: float
    left_voice_ratio: float = 0.0
    right_voice_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典（嵌入 → list，避免 json.dumps 把 ndarray 字符串化）。"""
        return {
            "split_idx": self.split_idx,
            "split_time": self.split_time,
            "left_emb": self.left_emb.tolist() if hasattr(self.left_emb, "tolist") else self.left_emb,
            "right_emb": self.right_emb.tolist() if hasattr(self.right_emb, "tolist") else self.right_emb,
            "sim": self.sim,
            "quality": self.quality,
            "left_speech_dur": self.left_speech_dur,
            "right_speech_dur": self.right_speech_dur,
            "left_voice_ratio": self.left_voice_ratio,
            "right_voice_ratio": self.right_voice_ratio,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BridgeCache:
        """从序列化字典还原 BridgeCache（numpy 数组恢复）。

        Args:
            d: 序列化后的字典（含 left_emb/right_emb 数组）

        Returns:
            BridgeCache 实例
        """
        import numpy as np

        return cls(
            split_idx=d["split_idx"],
            split_time=float(d["split_time"]),
            left_emb=np.array(d["left_emb"], dtype=np.float32),
            right_emb=np.array(d["right_emb"], dtype=np.float32),
            sim=float(d["sim"]),
            quality=d["quality"],
            left_speech_dur=float(d["left_speech_dur"]),
            right_speech_dur=float(d["right_speech_dur"]),
            left_voice_ratio=float(d.get("left_voice_ratio", 0.0)),
            right_voice_ratio=float(d.get("right_voice_ratio", 0.0)),
        )


@dataclass
class SplitPoint:
    """切分点信息。

    Args:
        idx: 切分点序号
        time: 切分时间点（秒）
        level: 切分级别 "L1_3s" | "L2_2s" | "L3_1s" | "HARD"
        silence_dur: 静音时长（秒），硬切时为 0.0
        silence_range: 静音段起止时间 (start, end)，硬切时为 None
        risk: 风险等级 "low" | "medium" | "high"
        ideal_time: 理想切分点（target_len 整数倍）
        offset_from_ideal: 与理想切分点的偏移（秒）
        search_window: 搜索窗口 (start, end)
        bridge: 桥接缓存（Phase 1 在内存中构建，Stage 3 落盘）
        notes: 备注信息
    """

    idx: int
    time: float
    level: str  # "L1_3s" | "L2_2s" | "L3_1s" | "HARD"
    silence_dur: float
    silence_range: tuple[float, float] | None
    risk: str  # "low" | "medium" | "high"
    ideal_time: float
    offset_from_ideal: float
    search_window: tuple[float, float]
    bridge: BridgeCache | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典（bridge 只保留关键信息）。"""
        return {
            "idx": self.idx,
            "time": round(self.time, 3),
            "level": self.level,
            "silence_dur": round(self.silence_dur, 3),
            "silence_range": self.silence_range,
            "risk": self.risk,
            "ideal_time": round(self.ideal_time, 3),
            "offset_from_ideal": round(self.offset_from_ideal, 3),
            "search_window": [
                round(self.search_window[0], 3),
                round(self.search_window[1], 3),
            ],
            "bridge_sim": round(self.bridge.sim, 4) if self.bridge else None,
            "bridge_quality": self.bridge.quality if self.bridge else None,
            "bridge_left_speech_dur": round(self.bridge.left_speech_dur, 3) if self.bridge else None,
            "bridge_right_speech_dur": round(self.bridge.right_speech_dur, 3) if self.bridge else None,
            "bridge_left_voice_ratio": round(self.bridge.left_voice_ratio, 3) if self.bridge else None,
            "bridge_right_voice_ratio": round(self.bridge.right_voice_ratio, 3) if self.bridge else None,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SplitPoint:
        """从序列化字典还原 SplitPoint（bridge 对象恢复）。

        支持两种格式：
        1. 原始 dataclass 格式（含 bridge 嵌套 dict）
        2. to_dict() 扁平格式（bridge_sim, bridge_quality 等）

        Args:
            d: 序列化后的字典

        Returns:
            SplitPoint 实例
        """
        # 判断是原始 dataclass 格式还是 to_dict() 扁平格式
        if "bridge" in d and isinstance(d["bridge"], dict):
            # 原始 dataclass 格式：bridge 是嵌套 dict
            bridge = BridgeCache.from_dict(d["bridge"])
        elif "bridge_sim" in d:
            # to_dict() 扁平格式：bridge 信息已展平
            bridge = None  # 扁平格式不保留完整 BridgeCache
        else:
            bridge = None

        return cls(
            idx=d["idx"],
            time=float(d["time"]),
            level=d["level"],
            silence_dur=float(d["silence_dur"]),
            silence_range=tuple(d["silence_range"]) if d.get("silence_range") else None,
            risk=d["risk"],
            ideal_time=float(d["ideal_time"]),
            offset_from_ideal=float(d["offset_from_ideal"]),
            search_window=(float(d["search_window"][0]), float(d["search_window"][1])),
            bridge=bridge,
            notes=d.get("notes", ""),
        )


@dataclass
class RepairAction:
    """修复动作记录（审计追踪）。

    Args:
        type: 修复类型 "dbscan_merge" | "rule1_fix"
        original_speaker: 原始 speaker 标签
        fixed_to: 修复后 speaker 标签
        reason: 修复原因
        evidence: 证据字典（DBSCAN 标签、相似度等）
        affected_segments: 受影响的片段列表 {start, end, old_speaker, new_speaker}
    """

    type: str
    original_speaker: str | list[str]
    fixed_to: str
    reason: str
    evidence: dict[str, Any]
    affected_segments: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "type": self.type,
            "original_speaker": self.original_speaker,
            "fixed_to": self.fixed_to,
            "reason": self.reason,
            "evidence": self.evidence,
            "affected_segments": self.affected_segments,
        }


@dataclass
class SilenceSegment:
    """静音段。

    Args:
        start: 起始时间（秒）
        end: 结束时间（秒）
        duration: 时长（秒）
    """

    start: float
    end: float
    duration: float

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SilenceSegment:
        """从序列化字典还原 SilenceSegment。"""
        return cls(start=float(d["start"]), end=float(d["end"]), duration=float(d["duration"]))


@dataclass
class ClusterItem:
    """cAHC 聚类项。"""

    key: str  # "chunk_idx:local_speaker"
    chunk_idx: int
    local_speaker: int
    embedding: np.ndarray
    total_dur: float
    quality: str  # "high" | "medium" | "low"
    consistency: float
    # 时间范围（可选，用于碎片合并时的时间冲突检测）
    start_time: float = 0.0
    end_time: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典（embedding 转为 list）。"""
        return {
            "key": self.key,
            "chunk_idx": self.chunk_idx,
            "local_speaker": self.local_speaker,
            "embedding": self.embedding.tolist(),
            "total_dur": self.total_dur,
            "quality": self.quality,
            "consistency": self.consistency,
            "start_time": self.start_time,
            "end_time": self.end_time,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ClusterItem:
        """从序列化字典还原 ClusterItem（numpy 数组恢复）。

        Args:
            d: 序列化后的字典（embedding 为 list）

        Returns:
            ClusterItem 实例
        """
        return cls(
            key=d["key"],
            chunk_idx=int(d["chunk_idx"]),
            local_speaker=int(d["local_speaker"]),
            embedding=np.array(d["embedding"], dtype=np.float32),
            total_dur=float(d["total_dur"]),
            quality=d["quality"],
            consistency=float(d["consistency"]),
            start_time=float(d.get("start_time", 0.0)),
            end_time=float(d.get("end_time", 0.0)),
        )


@dataclass
class Cluster:
    """聚类簇。"""

    cluster_id: str  # 使用 str 类型以支持 "unassigned_xxx" 等 ID
    items: list[ClusterItem]
    center: np.ndarray  # 簇中心（加权平均嵌入）

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典（center/items 转为 list）。"""
        return {
            "cluster_id": self.cluster_id,
            "center": self.center.tolist(),
            "items": [item.to_dict() for item in self.items],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Cluster:
        """从序列化字典还原 Cluster（numpy 数组恢复）。

        Args:
            d: 序列化后的字典（center 为 list，items 为 list[dict]）

        Returns:
            Cluster 实例
        """
        return cls(
            cluster_id=d["cluster_id"],
            items=[ClusterItem.from_dict(i) for i in d["items"]],
            center=np.array(d["center"], dtype=np.float32),
        )

    @property
    def total_weight(self) -> float:
        """簇总权重（基于 duration）。"""
        return sum(item.total_dur for item in self.items)

    @property
    def speakers(self) -> set[int]:
        """簇中所有局部 speaker。"""
        return {item.local_speaker for item in self.items}

    @property
    def chunks(self) -> set[int]:
        """簇中所有 chunk。"""
        return {item.chunk_idx for item in self.items}

    @property
    def total_consistency(self) -> float:
        """簇的平均内部一致性。"""
        if not self.items:
            return 0.0
        consistency_vals = [item.consistency for item in self.items]
        return float(np.mean(consistency_vals))
