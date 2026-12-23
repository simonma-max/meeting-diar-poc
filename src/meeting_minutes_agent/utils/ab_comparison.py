"""跨链路对比报告（A/B Comparison）

汇总两份/多份 pipeline 产出的对比数据，生成综合对比报告。

数据流：
{flow_name: MeetingResult} → 指标对比 + StageTrace 对比 + 报告并排对比 → ab_comparison.md
"""

from __future__ import annotations

import json
from pathlib import Path

from meeting_minutes_agent.schemas import MeetingResult


def generate_ab_comparison(
    results: dict[str, MeetingResult],
    output_path: Path,
) -> None:
    """
    生成跨链路对比报告。

    Args:
        results: {flow_name: MeetingResult}，如
            {"moss": result_moss, "baseline": result_baseline}
        output_path: 输出文件路径（.md）
    """
    lines = ["# A/B 对比报告\n"]

    flow_names = list(results.keys())

    # 1. 指标对比
    lines.append("## 指标对比\n")
    lines.append("| 指标 | " + " | ".join(flow_names) + " |")
    lines.append("|:---|" + "---|" * len(flow_names))

    metrics = {
        "字符数": lambda r: sum(len(s.text) for s in r.sentences),
        "句子数": lambda r: len(r.sentences),
        "说话人数": lambda r: len({s.speaker_id for s in r.sentences}),
    }

    for metric_name, fn in metrics.items():
        values = [str(fn(r)) for r in results.values()]
        lines.append(f"| {metric_name} | " + " | ".join(values) + " |")

    # 2. StageTrace 对比
    lines.append("\n## 各阶段产物对比\n")
    for flow_name in flow_names:
        result = results[flow_name]
        # 从 extra_outputs 获取 meeting_dir（由 pipeline 存储）
        meeting_dir_str = result.extra_outputs.get("_meeting_dir", "")
        if not meeting_dir_str:
            continue
        meeting_dir = Path(meeting_dir_str)
        trace_path = meeting_dir / "internal" / "stage_trace.json"
        if not trace_path.exists():
            continue

        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        lines.append(f"\n### {flow_name}\n")
        lines.append("| 阶段 | 数量 | 覆盖时长 | 字符数 |")
        lines.append("|:---|:---|:---|:---|")
        for stage_name, t in trace.items():
            lines.append(f"| {stage_name} | {t['count']} | {t['covered_seconds']:.1f}s | {t['chars']} |")

    # 3. 报告并排对比
    lines.append("\n## 报告并排对比\n")
    for flow_name in flow_names:
        result = results[flow_name]
        lines.append(f"\n### {flow_name}\n")
        markdown = result.markdown or result.report.markdown if result.report else ""
        lines.append(markdown[:3000] if markdown else "(无报告)")
        lines.append("\n---\n")

    output_path.write_text("\n".join(lines), encoding="utf-8")
