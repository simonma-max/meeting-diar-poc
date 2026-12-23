"""job_key 计算工具

提供基于 content_hash + pipeline_type + version 的 job_key 生成逻辑。

job_key 格式：
- ASR (首次): {audio_hash}_{pipeline_type}
- ASR (重跑): {audio_hash}_{pipeline_type}_v{N}
- Report (首次): report:{asr_job_key}
- Report (重跑): report:{asr_job_key}_v{N}
"""

from __future__ import annotations


def compute_job_key(
    content_hash: str,
    pipeline_type: str,
    version: int = 0,
) -> str:
    """
    计算 job_key。

    首次: {content_hash}_{pipeline_type}
    重跑: {content_hash}_{pipeline_type}_v{N}

    Args:
        content_hash: 音频内容哈希（8 位短哈希，如 "da27750d"）
        pipeline_type: pipeline 类型（默认 "meeting_moss_v2"）
        version: 版本号（0 = 首次，>0 = 重跑递增）

    Returns:
        job_key 字符串

    Examples:
        >>> compute_job_key("da27750d", "meeting_moss_v2")
        'da27750d_meeting_moss_v2'
        >>> compute_job_key("da27750d", "meeting_moss_v2", version=1)
        'da27750d_meeting_moss_v2_v1'
    """
    base = f"{content_hash}_{pipeline_type}"
    if version == 0:
        return base
    return f"{base}_v{version}"


# ============================================================
# ASR / Report 解耦：新 job_key 生成函数
# ============================================================


def generate_asr_job_key(
    audio_hash: str,
    pipeline_type: str = "meeting_moss_v2",
    model_scope: str | None = None,
    version: int = 1,
) -> str:
    """生成 ASR job_key。

    格式: {audio_hash}_{pipeline_type}[_v{version}]

    Args:
        audio_hash: 音频内容哈希（8 位短哈希，如 "da27750d"）
        pipeline_type: pipeline 类型（默认 "meeting_moss_v2"）
        model_scope: 声纹模型范围（campplus/redimnet2/eres2net），用于缓存隔离
        version: 版本号（>=1）

    Returns:
        ASR job_key 字符串

    Examples:
        >>> generate_asr_job_key("da27750d")
        'da27750d_meeting_moss_v2_v1'
        >>> generate_asr_job_key("da27750d", model_scope="campplus")
        'da27750d_meeting_moss_v2_campplus_v1'
    """
    base = f"{audio_hash}_{pipeline_type}"
    if model_scope:
        base = f"{base}_{model_scope}"
    return f"{base}_v{version}"


def generate_report_job_key(asr_job_key: str, version: int = 1) -> str:
    """生成 Report job_key。

    格式: report:{asr_job_key}_v{version}

    Args:
        asr_job_key: ASR job_key（如 "da27750d_meeting_moss_v2_campplus_v1"）
        version: 版本号（>=1）

    Returns:
        Report job_key 字符串

    Examples:
        >>> generate_report_job_key("da27750d_meeting_moss_v2_v1")
        'report:da27750d_meeting_moss_v2_v1_v1'
    """
    return f"report:{asr_job_key}_v{version}"
