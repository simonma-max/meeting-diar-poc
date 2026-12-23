"""
Transcript 渲染器

从 sentences 列表渲染 transcript.md 逐句记录文本。

纯函数，无外部依赖。
"""

from __future__ import annotations


def render_transcript(sentences: list, meta: dict) -> str:
    """从 sentences 渲染 transcript.md

    Args:
        sentences: Sentence 对象列表（或字典列表），每个对象需有
            speaker_id / display_name、start、end、text 属性。
        meta: 会议元信息字典，至少包含 title。

    Returns:
        Markdown 格式的逐句记录文本。
    """
    title = meta.get("title", "会议记录")
    lines = [f"# {title} 逐句记录\n"]

    for s in sentences:
        # 兼容对象和字典两种输入
        if hasattr(s, "speaker_id"):
            speaker = getattr(s, "display_name", None) or s.speaker_id
            text = s.text.strip()
            start = s.start
            end = s.end
        else:
            speaker = s.get("display_name") or s.get("speaker_id", "")
            text = s.get("text", "").strip()
            start = s.get("start", 0.0)
            end = s.get("end", 0.0)

        start_str = _format_time(start)
        end_str = _format_time(end)
        lines.append(f"[{start_str} → {end_str}] {speaker}：{text}\n")

    return "\n".join(lines)


def _format_time(seconds: float) -> str:
    """将秒数格式化为 MM:ss.ss

    Args:
        seconds: 秒数（浮点数）

    Returns:
        格式化的时间字符串，例如 "00:12.34"。
    """
    m, s = divmod(seconds, 60)
    return f"{int(m):02d}:{s:05.2f}"
