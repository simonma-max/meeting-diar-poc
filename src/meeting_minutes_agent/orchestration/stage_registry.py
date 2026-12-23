"""阶段注册表：名字 -> 类 + 配置段

所有 stage 均使用功能名，不再保留编号别名。
"""

from __future__ import annotations

import logging

from meeting_minutes_agent.stages.common.correction import CorrectionStage
from meeting_minutes_agent.stages.common.denoise import DenoiseStage
from meeting_minutes_agent.stages.common.minutes import MinutesStage
from meeting_minutes_agent.stages.moss_td.bridge_cache_builder import (
    BridgeCacheBuilderStage,
)
from meeting_minutes_agent.stages.moss_td.bridge_validation import (
    BridgeValidationStage,
)
from meeting_minutes_agent.stages.moss_td.final_merge_dedup import (
    FinalMergeDedupStage,
)
from meeting_minutes_agent.stages.moss_td.layer2_cluster import (
    Layer2ClusterStage,
)
from meeting_minutes_agent.stages.moss_td.merge_adjacent_segments import (
    MergeAdjacentSegmentsStage,
)
from meeting_minutes_agent.stages.moss_td.moss_raw_stage import MossRawStage
from meeting_minutes_agent.stages.moss_td.segment_embedding_extractor import (
    SegmentEmbeddingExtractorStage,
)
from meeting_minutes_agent.stages.moss_td.three_level_split import ThreeLevelSplitStage
from meeting_minutes_agent.stages.moss_td.vad_silence_derivation import (
    VadSilenceDerivationStage,
)

logger = logging.getLogger(__name__)


# ============================================================
# STAGE_REGISTRY
# ============================================================

# key: config.yaml 中 pipeline_types.*.stages 使用的名字
# value: (stage_name, stage_class, config_section_name)
STAGE_REGISTRY: dict[str, tuple[str, type, str]] = {
    # --- Common 管线 ---
    "denoise": ("denoise", DenoiseStage, "denoise"),
    "correction": ("correction", CorrectionStage, "llm"),
    "minutes": ("minutes", MinutesStage, "llm"),
    # --- MOSS-TD Phase 1: 音频预处理 + 切分 ---
    "vad_silence_derivation": (
        "vad_silence_derivation",
        VadSilenceDerivationStage,
        "silero_vad",
    ),
    "three_level_split": ("three_level_split", ThreeLevelSplitStage, "split"),
    "bridge_cache_builder": (
        "bridge_cache_builder",
        BridgeCacheBuilderStage,
        "bridge",
    ),
    # --- MOSS-TD Phase 2: MOSS 转写 + 嵌入聚合 ---
    "moss_raw": ("moss_raw", MossRawStage, "moss"),
    "merge_adjacent_segments": (
        "merge_adjacent_segments",
        MergeAdjacentSegmentsStage,
        "merge_adjacent_segments",
    ),
    "segment_embedding_extractor": (
        "segment_embedding_extractor",
        SegmentEmbeddingExtractorStage,
        "embedding",
    ),
    # --- MOSS-TD Phase 3: 全局聚类 ---
    "layer2_cluster": ("layer2_cluster", Layer2ClusterStage, "layer2_cahc"),
    # --- MOSS-TD Phase 4: Bridge 验证 ---
    "bridge_validation": (
        "bridge_validation",
        BridgeValidationStage,
        "bridge",
    ),
    # --- MOSS-TD Phase 5: 最终合并 ---
    "final_merge_dedup": (
        "final_merge_dedup",
        FinalMergeDedupStage,
        "output",
    ),
}
