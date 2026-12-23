"""MOSS-TD pipeline stages: VAD-driven split + bridge cache + speaker consistency.

Phase 1 (completed):
- vad_silence_derivation: 从语音段推导静音段
- three_level_split: 三级降级切分
- bridge_cache_builder: 桥接缓存构建与落盘

Phase 2 (completed):
- moss_raw: MOSS 原始输出
- merge_adjacent_segments: 相邻段合并
- segment_embedding_extractor: 片段嵌入提取（新决策树）

Phase 4 (completed):
- layer2_cluster: 全局聚类 (cAHC)
- bridge_validation: 桥接校验

Phase 5 (completed):
- final_merge_dedup: 最终合并去重
"""

from __future__ import annotations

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
from meeting_minutes_agent.stages.moss_td.moss_raw_stage import MossRawStage
from meeting_minutes_agent.stages.moss_td.segment_embedding_extractor import (
    SegmentEmbeddingExtractorStage,
)
from meeting_minutes_agent.stages.moss_td.three_level_split import ThreeLevelSplitStage
from meeting_minutes_agent.stages.moss_td.vad_silence_derivation import (
    VadSilenceDerivationStage,
)

__all__ = [
    "BridgeCacheBuilderStage",
    "BridgeValidationStage",
    "FinalMergeDedupStage",
    "Layer2ClusterStage",
    "MossRawStage",
    "SegmentEmbeddingExtractorStage",
    "ThreeLevelSplitStage",
    "VadSilenceDerivationStage",
]
