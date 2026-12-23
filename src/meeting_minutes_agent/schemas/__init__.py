"""schemas 包 — 领域模型单一入口（v3.0 改动 A）。

v3.0 前为 ``schemas.py`` 单模块；现拆为包：

- ``schemas.schemas`` — 通用领域模型（Sentence / MeetingReport 等，原 schemas.py）
- ``schemas.moss_td_types`` — MOSS-TD 共享 dataclass（BridgeCache / SplitPoint / Cluster 等）
- ``schemas.session`` — SessionData（pipeline 单一真相源）
- ``schemas.session_types`` — NDArray（numpy ndarray 的 Pydantic 序列化注解）

本 ``__init__`` 重导出全部公共名，既有 ``from meeting_minutes_agent.schemas import X``
导入点无需改动。
"""

from meeting_minutes_agent.schemas.moss_td_types import (
    BridgeCache,
    Cluster,
    ClusterItem,
    RepairAction,
    SilenceSegment,
    SplitPoint,
)
from meeting_minutes_agent.schemas.schemas import (
    AttributedSegment,
    AudioInput,
    MeetingMeta,
    MeetingMinutes,
    MeetingReport,
    MeetingResult,
    Opinion,
    Sentence,
    SpeakerSegment,
    SpeechSegment,
    TopicBlock,
    TranscribedSegment,
)
from meeting_minutes_agent.schemas.session import SessionData
from meeting_minutes_agent.schemas.session_types import NDArray

__all__ = [
    "AudioInput",
    "AttributedSegment",
    "BridgeCache",
    "Cluster",
    "ClusterItem",
    "MeetingMeta",
    "MeetingMinutes",
    "MeetingReport",
    "MeetingResult",
    "NDArray",
    "Opinion",
    "RepairAction",
    "Sentence",
    "SessionData",
    "SilenceSegment",
    "SpeechSegment",
    "SpeakerSegment",
    "SplitPoint",
    "TopicBlock",
    "TranscribedSegment",
]
