"""会议目录解析工具

提供基于 job_key 的会议目录路径计算。

目录结构（v3.0 扁平布局，与 meta.yaml 无关）：
outputs/{sanitize(audio_stem)}_{job_key}/

job_key 已内嵌 pipeline_type（{content_hash}_{pipeline_type}[_vN]）。
"""

from __future__ import annotations

import re
from pathlib import Path


def sanitize_filename(title: str) -> str:
    """替换文件名非法字符。

    保留中文、字母、数字、下划线、连字符、中文标点。

    Args:
        title: 原始标题

    Returns:
         sanitized 文件名
    """
    return re.sub(r'[\\/:*?"<>|]', "_", title.strip())


def resolve_meeting_dir(
    audio_stem: str,
    job_key: str,
    outputs_root: Path | str,
) -> Path:
    """
    计算会议目录路径（扁平布局，与 meta.yaml 无关）。

    目录名 = {sanitize(audio_stem)}_{job_key}

    Args:
        audio_stem: 音频文件名（不含扩展名）
        job_key: {content_hash}_{pipeline_type}[_vN]
        outputs_root: 产物根目录

    Returns:
        Path，如 outputs/20260913会议记录_da27750d_meeting_moss_v2/
    """
    dir_name = f"{sanitize_filename(audio_stem)}_{job_key}"
    if isinstance(outputs_root, str):
        outputs_root = Path(outputs_root)
    return outputs_root / dir_name


# ============================================================
# ASR / Report 解耦：新目录名生成函数
# ============================================================


def generate_dir_name(
    audio_stem: str,
    audio_hash: str,
    job_type: str = "asr",
    pipeline_type: str = "meeting_moss_v2",
    model_scope: str | None = None,
    version: int = 1,
) -> str:
    """生成目录名。

    ASR 格式: {audio_stem}_{audio_hash}_{pipeline_type}_v{version}
    Report 格式: {audio_stem}_{audio_hash}_report_v{version}

    Args:
        audio_stem: 音频文件名（不含扩展名）
        audio_hash: 音频内容哈希（8 位短哈希）
        job_type: job 类型（"asr" 或 "report"）
        pipeline_type: pipeline 类型（仅 asr 类型需要）
        model_scope: 声纹模型范围（仅 asr 类型需要）
        version: 版本号

    Returns:
        目录名字符串

    Examples:
        >>> generate_dir_name("clip_2min", "da27750d", "asr")
        'clip_2min_da27750d_meeting_moss_v2_v1'
        >>> generate_dir_name("clip_2min", "da27750d", "report")
        'clip_2min_da27750d_report_v1'
    """
    safe_stem = sanitize_filename(audio_stem)
    if job_type == "report":
        return f"{safe_stem}_{audio_hash}_report_v{version}"
    else:
        base = f"{safe_stem}_{audio_hash}_{pipeline_type}"
        if model_scope:
            base = f"{base}_{model_scope}"
        return f"{base}_v{version}"
