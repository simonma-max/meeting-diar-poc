"""阶段层：每个阶段一个文件，输入输出都是 dataclass。

公共导入路径：
    from meeting_minutes_agent.stages import DenoiseStage
    from meeting_minutes_agent.stages import CorrectionStage
    ...
"""

from __future__ import annotations

from .common.correction import CorrectionStage
from .common.denoise import DenoiseStage
from .common.minutes import MinutesStage

__all__ = [
    "CorrectionStage",
    "DenoiseStage",
    "MinutesStage",
]
