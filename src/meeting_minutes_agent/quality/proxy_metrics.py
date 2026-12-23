"""纯 numpy 代理指标计算。

所有函数不依赖外部服务（无 HTTP 调用、无文件写入）。
输入验证：空输入返回默认值，不抛异常。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Coverage metrics
# ---------------------------------------------------------------------------


def span_coverage(segments: list[dict], audio_duration: float) -> float:
    """首尾跨度覆盖：从第一个 segment 开始到最后一个 segment 结束。

    Args:
        segments: final_segments 列表，每个 dict 含 'start' 和 'end'
        audio_duration: 音频总时长（秒）

    Returns:
        覆盖比例 [0.0, 1.0]
    """
    if not segments or audio_duration <= 0:
        return 0.0
    first_start = min(s["start"] for s in segments)
    last_end = max(s["end"] for s in segments)
    return (last_end - first_start) / audio_duration


def sum_coverage(segments: list[dict], audio_duration: float) -> float:
    """时长累加覆盖：所有 segment 时长之和 / 音频时长。

    Args:
        segments: final_segments 列表
        audio_duration: 音频总时长（秒）

    Returns:
        覆盖比例 [0.0, 1.0+]（> 1.0 说明有重叠）
    """
    if not segments or audio_duration <= 0:
        return 0.0
    total = sum(s["end"] - s["start"] for s in segments)
    return total / audio_duration


def same_speaker_overlap_count(segments: list[dict]) -> int:
    """统计同 speaker 重叠对数量。

    相邻 segment 如果 speaker 相同且 end > 下一段 start，计为一对重叠。
    这是 final_merge_dedup 后不应存在的结构性问题。

    兼容两种字段名：global_speaker（final_merge_dedup 输出）和 speaker（测试数据）。

    Args:
        segments: final_segments 列表，按时间排序

    Returns:
        同 speaker 重叠对数量（>= 0）
    """
    if len(segments) < 2:
        return 0
    count = 0
    for i in range(len(segments) - 1):
        curr_spk = segments[i].get("global_speaker") or segments[i].get("speaker")
        next_spk = segments[i + 1].get("global_speaker") or segments[i + 1].get("speaker")
        if curr_spk and next_spk and curr_spk == next_spk:
            if segments[i]["end"] > segments[i + 1]["start"]:
                count += 1
    return count


# ---------------------------------------------------------------------------
# Confusion proxy metrics
# ---------------------------------------------------------------------------


def confusion_proxy_inconsistency(
    aggregated: dict[str, Any],
    cluster_mapping: dict[str, str],
) -> float:
    """加权平均 (1 - cluster internal_consistency)。

    每个 cluster 的 internal_consistency 是成员 pairwise cosine 均值。
    返回 [0.0, 1.0]，越高越差。

    Args:
        aggregated: local_speaker_aggregated.json 解析后的 dict
        cluster_mapping: global_speaker_mapping.json 解析后的 dict

    Returns:
        加权平均 inconsistency
    """
    # 按 cluster 分组
    # 注意：aggregated key 格式为 "chunk_idx_local_speaker"（下划线），
    # cluster_mapping key 格式为 "chunk_idx:local_speaker"（冒号）。
    # 需要转换后 lookup。
    by_cluster: dict[str, list[dict]] = {}
    for key, data in aggregated.items():
        mapping_key = key.replace("_", ":", 1)  # "0_1" → "0:1"
        cluster_id = cluster_mapping.get(mapping_key, "")
        by_cluster.setdefault(cluster_id, []).append(data)

    weighted_sum = 0.0
    total_weight = 0.0
    for cluster_id, members in by_cluster.items():
        embs = [np.array(m["embedding"]) for m in members]
        weights = [m["total_duration"] for m in members]

        if len(embs) >= 2:
            sims: list[float] = []
            for i in range(len(embs)):
                for j in range(i + 1, len(embs)):
                    sims.append(float(np.dot(embs[i], embs[j])))
            consistency = np.mean(sims)
        else:
            consistency = 1.0

        w = sum(weights)
        weighted_sum += w * (1.0 - consistency)
        total_weight += w

    return weighted_sum / total_weight if total_weight > 0 else 1.0


def confusion_proxy_silhouette(
    embeddings: np.ndarray,
    labels: list[str],
    cluster_labels: list[str] | None = None,
    sample_size: int = 2000,
) -> float | None:
    """Silhouette-based confusion proxy。

    If *cluster_labels* is provided (cAHC global cluster assignments), use
    those instead of the per-chunk local_speaker labels.  This is the correct
    metric for clustering quality because local_speaker labels are chunk-local
    and cannot express cross-chunk consistency.

    sklearn 缺失时返回 None（调用方降级到 inconsistency proxy）。
    映射到 [0, 1]，越高越差（聚类越不纯净）。

    Args:
        embeddings: (n, d) 嵌入矩阵
        labels: (n,) 本地 speaker 标签（如 S01, S02）— 当 *cluster_labels*
            为 None 时使用
        cluster_labels: (n,) cAHC cluster 标签（如 G01, G02）— 优先使用
        sample_size: 采样数（silhouette 是 O(n^2)）

    Returns:
        [0.0, 1.0] 或 None（sklearn 缺失）
    """
    try:
        from sklearn.metrics import silhouette_score
    except ImportError:
        return None

    use_labels = cluster_labels if cluster_labels is not None else labels
    unique = set(use_labels)
    if len(unique) < 2:
        return None

    # 大样本采样
    n = len(embeddings)
    if sample_size and n > sample_size:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, sample_size, replace=False)
        embeddings = embeddings[idx]
        use_labels = [use_labels[i] for i in idx]

    sil = float(silhouette_score(embeddings, use_labels, metric="cosine"))
    return 1.0 - (sil + 1) / 2  # 映射到 [0, 1]，越高越差


def max_cluster_ratio(
    clusters: list[dict],
    total_duration: float,
) -> float:
    """最大 cluster 占比（按时长）：最大 cluster 时长 / 总时长。

    这是原始实现使用的口径。Spec 定义的是按成员数计算，两者可能给出
    不同结论（如本场景中 50.19% vs 40.3%）。

    Args:
        clusters: global_clusters.json 解析后的 cluster 列表
        total_duration: 所有 cluster 时长之和

    Returns:
        [0.0, 1.0]
    """
    if total_duration <= 0 or not clusters:
        return 0.0
    max_dur = max(c["total_dur"] for c in clusters)
    return max_dur / total_duration


def max_cluster_ratio_by_members(clusters: list[dict]) -> float:
    """最大 cluster 占比（按成员数）：最大 cluster 成员数 / 总成员数。

    这是 Spec 定义的口径（见 spec.md "max_cluster_ratio" 节）。
    当 cluster 成员数差异大但时长差异小时，与 by_duration 结果不同。

    Args:
        clusters: global_clusters.json 解析后的 cluster 列表

    Returns:
        [0.0, 1.0]
    """
    if not clusters:
        return 0.0
    member_counts = [len(c.get("members", [])) for c in clusters]
    total_members = sum(member_counts)
    if total_members <= 0:
        return 0.0
    return max(member_counts) / total_members
