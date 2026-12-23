"""跨 chunk 说话人对齐（匈牙利算法 / 二分图匹配）

.. deprecated::
    2026-10-01: 已被 Layer2ClusterStage (cAHC) 替代。
    本模块保留仅用于历史数据分析和测试，新管线不再使用。

对每个 (chunk_id, local_spk) 单元的聚合声纹做匈牙利算法一一匹配，
将同一说话人的跨 chunk 单元映射到同一个全局 speaker。

算法：
1. 第一个 chunk 作为基准：local_spk 直接映射为 global speaker
2. 后续 chunk 逐个对齐：
   - 构建相似度矩阵（chunk 内 local_spk vs 已有 global speakers）
   - 匈牙利算法找最大权匹配
   - 匹配成功 → 复用 global ID
   - 相似度 < 阈值 → 新建 global ID
3. 未匹配的 local_spk 新建 global ID

单 chunk 场景：直接跳过对齐，local_spk 即为全局 speaker。

约束：
- 同 chunk 内不同 local_spk → 不同 global_spk（匈牙利算法天然保证）
- 跨 chunk 的相同 speaker → 同一 global_spk
"""

from __future__ import annotations

import logging
import warnings
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger(__name__)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个向量的余弦相似度。

    Args:
        a: 向量 A
        b: 向量 B

    Returns:
        余弦相似度 [-1, 1]
    """
    a_norm = a / (np.linalg.norm(a) + 1e-8)
    b_norm = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a_norm, b_norm))


def align_speakers_hungarian(
    unit_embeddings: dict,
    similarity_threshold: float = 0.6,
) -> dict:
    """跨 chunk 对齐 speaker（匈牙利算法）。

    .. deprecated:: 2026-10-01
        已被 Layer2ClusterStage (cAHC) 替代。
    """
    warnings.warn(
        "align_speakers_hungarian is deprecated (replaced by Layer2ClusterStage cAHC). "
        "This function is kept for historical analysis only.",
        DeprecationWarning,
        stacklevel=2,
    )

    # 1. 按 chunk 分组
    by_chunk: dict[int, list] = defaultdict(list)
    for chunk_id, local_spk in unit_embeddings:
        by_chunk[chunk_id].append(local_spk)

    chunk_ids = sorted(by_chunk.keys())
    if not chunk_ids:
        logger.info("align_speakers_hungarian: 无单元，跳过对齐")
        return {}

    # 2. 第一个 chunk 作为基准
    first_chunk = chunk_ids[0]
    global_speakers: dict[str, np.ndarray] = {}  # global_spk_id → embedding
    next_global_id = 0

    unit_to_global: dict[tuple[int, str], str] = {}
    for local_spk in sorted(by_chunk[first_chunk]):
        global_id = f"spk_{next_global_id}"
        global_speakers[global_id] = unit_embeddings[(first_chunk, local_spk)]
        unit_to_global[(first_chunk, local_spk)] = global_id
        next_global_id += 1

    logger.info(
        "匈牙利对齐：基准 chunk=%d, %d 个初始 global speakers",
        first_chunk,
        len(global_speakers),
    )

    # 3. 逐个 chunk 对齐
    for chunk_id in chunk_ids[1:]:
        local_spks = sorted(by_chunk[chunk_id])
        global_ids = list(global_speakers.keys())

        if not global_ids:
            # 没有已有 global speakers，全部新建
            for local_spk in local_spks:
                new_id = f"spk_{next_global_id}"
                global_speakers[new_id] = unit_embeddings[(chunk_id, local_spk)]
                unit_to_global[(chunk_id, local_spk)] = new_id
                next_global_id += 1
            continue

        # 3.1 构建相似度矩阵
        sim_matrix = np.zeros((len(local_spks), len(global_ids)))
        for i, local_spk in enumerate(local_spks):
            emb_local = unit_embeddings[(chunk_id, local_spk)]
            for j, global_id in enumerate(global_ids):
                emb_global = global_speakers[global_id]
                sim_matrix[i, j] = cosine_similarity(emb_local, emb_global)

        # 3.2 匈牙利算法找最大权匹配
        # linear_sum_assignment 最小化成本，用 1 - sim 作为成本
        cost_matrix = 1.0 - sim_matrix
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # 3.3 应用匹配结果
        matched_local: set[str] = set()
        for i, j in zip(row_ind, col_ind):
            local_spk = local_spks[i]
            global_id = global_ids[j]
            sim = sim_matrix[i, j]

            if sim >= similarity_threshold:
                # 匹配成功
                unit_to_global[(chunk_id, local_spk)] = global_id
                matched_local.add(local_spk)
                logger.debug(
                    "匹配: chunk=%d, local=%s → %s (sim=%.3f)",
                    chunk_id,
                    local_spk,
                    global_id,
                    sim,
                )
            else:
                # 相似度太低，新建 global
                new_global_id = f"spk_{next_global_id}"
                global_speakers[new_global_id] = unit_embeddings[(chunk_id, local_spk)]
                unit_to_global[(chunk_id, local_spk)] = new_global_id
                matched_local.add(local_spk)
                next_global_id += 1
                logger.debug(
                    "新建 global: chunk=%d, local=%s → %s (sim=%.3f < %.2f)",
                    chunk_id,
                    local_spk,
                    new_global_id,
                    sim,
                    similarity_threshold,
                )

        # 3.4 未参与匹配的 local_spk 新建 global
        for local_spk in local_spks:
            if local_spk not in matched_local:
                new_global_id = f"spk_{next_global_id}"
                global_speakers[new_global_id] = unit_embeddings[(chunk_id, local_spk)]
                unit_to_global[(chunk_id, local_spk)] = new_global_id
                next_global_id += 1
                logger.debug(
                    "未匹配 → 新建 global: chunk=%d, local=%s → %s",
                    chunk_id,
                    local_spk,
                    new_global_id,
                )

    unique_global = len(set(unit_to_global.values()))
    logger.info(
        "匈牙利对齐完成：%d 个单元映射，%d 个全局 speakers",
        len(unit_to_global),
        unique_global,
    )

    return unit_to_global


def annotate_segments_global_speaker(
    moss_segments: list[dict],
    unit_to_global: dict,
) -> list[dict]:
    """将 unit_to_global 映射注入 moss_segments。

    .. deprecated:: 2026-10-01
        已被 Layer2ClusterStage (cAHC) 替代。
    """
    warnings.warn(
        "annotate_segments_global_speaker is deprecated (replaced by Layer2ClusterStage cAHC). "
        "This function is kept for historical analysis only.",
        DeprecationWarning,
        stacklevel=2,
    )

    for seg in moss_segments:
        key = (seg["chunk_id"], seg["local_spk"])
        seg["global_speaker"] = unit_to_global.get(key, f"spk_{seg['chunk_id']}_{seg['local_spk']}")

    unique_global = len({seg["global_speaker"] for seg in moss_segments})
    logger.info(
        "注入 global_speaker：%d segments，%d 个全局 speakers",
        len(moss_segments),
        unique_global,
    )

    return moss_segments


def aggregate_global_embeddings(
    unit_embeddings: dict,
    unit_to_global: dict,
) -> dict:
    """按全局 speaker 聚合声纹。

    .. deprecated:: 2026-10-01
        已被 Layer2ClusterStage (cAHC) 替代。
    """
    warnings.warn(
        "aggregate_global_embeddings is deprecated (replaced by Layer2ClusterStage cAHC). "
        "This function is kept for historical analysis only.",
        DeprecationWarning,
        stacklevel=2,
    )

    by_global: defaultdict[str, list[np.ndarray]] = defaultdict(list)
    for unit_key, emb in unit_embeddings.items():
        global_id = unit_to_global.get(unit_key)
        if global_id is not None:
            by_global[global_id].append(emb)

    result: dict[str, np.ndarray] = {}
    for global_id, embs in by_global.items():
        if len(embs) == 1:
            result[global_id] = embs[0]
        else:
            result[global_id] = np.stack(embs).mean(axis=0)

    logger.info(
        "聚合：%d 个全局 speakers",
        len(result),
    )

    return result
