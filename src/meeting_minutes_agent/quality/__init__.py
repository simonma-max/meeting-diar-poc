"""质量指标模块。

提供 pipeline 产物的质量评估能力：
- ``proxy_metrics``: 纯 numpy 代理指标计算（coverage / confusion proxy / cluster quality）
- ``quality_reporter``: 编排层，跨目录读取 pipeline 产物并生成质量报告
- ``cli``: 独立 CLI，用于重算已有 meeting_dir 的质量报告
"""

from meeting_minutes_agent.quality.proxy_metrics import (
    confusion_proxy_inconsistency,
    confusion_proxy_silhouette,
    max_cluster_ratio,
    span_coverage,
    sum_coverage,
)
from meeting_minutes_agent.quality.quality_reporter import QualityReporter

__all__ = [
    "confusion_proxy_inconsistency",
    "confusion_proxy_silhouette",
    "max_cluster_ratio",
    "span_coverage",
    "sum_coverage",
    "QualityReporter",
]
