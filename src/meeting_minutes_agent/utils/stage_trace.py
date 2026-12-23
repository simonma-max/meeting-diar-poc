"""阶段产物追踪（Stage Trace）

记录每个阶段的输入/输出统计，用于定位"哪一阶段丢内容"。

数据流：
StageRunner 每阶段执行后自动调用 trace.record() → flush() 写入 JSON
"""

from __future__ import annotations

import json
from pathlib import Path


class StageTrace:
    """记录每个阶段的产物统计。

    用法：
        trace = StageTrace(internal_dir)
        # StageRunner 每阶段执行后调用 trace.record(stage_name, items)
        trace.flush()  # pipeline 结束时调用
    """

    def __init__(self, internal_dir: Path) -> None:
        """
        Args:
            internal_dir: 产物 internal/ 目录路径
        """
        self.path = internal_dir / "stage_trace.json"
        self.traces: dict[str, dict] = {}

    def record(
        self,
        stage_name: str,
        items: list,
        item_type: str = "segment",
    ) -> None:
        """
        记录单个阶段的产物统计。

        Args:
            stage_name: 阶段名（如 "funasr_full.baseline_transcript"）
            items: 产物列表（含 start / end / text 或类似字段）
            item_type: 产物类型（"segment" / "sentence" / "chunk"）
        """
        if not items:
            self.traces[stage_name] = {
                "count": 0,
                "covered_seconds": 0.0,
                "start_min": 0.0,
                "end_max": 0.0,
                "chars": 0,
                "item_type": item_type,
            }
            return

        # 兼容 dict 和 dataclass 对象
        def get_time(item: object, key: str, default: float = 0.0) -> float:
            if isinstance(item, dict):
                return item.get(key, default)
            return float(getattr(item, key, default))

        def get_text(item: object) -> str:
            if isinstance(item, dict):
                return item.get("text", "")
            return str(getattr(item, "text", ""))

        starts = [get_time(i, "start") for i in items]
        ends = [get_time(i, "end") for i in items]
        chars = sum(len(get_text(i)) for i in items)

        self.traces[stage_name] = {
            "count": len(items),
            "covered_seconds": max(ends) - min(starts) if starts else 0.0,
            "start_min": min(starts) if starts else 0.0,
            "end_max": max(ends) if ends else 0.0,
            "chars": chars,
            "item_type": item_type,
        }

    def flush(self) -> None:
        """将追踪数据写入 JSON 文件"""
        self.path.write_text(
            json.dumps(self.traces, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def summary(self) -> str:
        """生成人类可读的 Markdown 摘要。

        Returns:
            Markdown 表格字符串
        """
        lines = ["# Stage Trace Summary\n"]
        lines.append("| 阶段 | 数量 | 覆盖时长 | 字符数 |")
        lines.append("|:---|:---|:---|:---|")
        for name, t in self.traces.items():
            lines.append(f"| {name} | {t['count']} | {t['covered_seconds']:.1f}s | {t['chars']} |")
        return "\n".join(lines)
