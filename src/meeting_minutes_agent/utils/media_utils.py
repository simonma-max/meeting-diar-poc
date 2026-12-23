"""视频 / 音频处理工具（基于 ffmpeg）。

硬规则：
- 模块导入时调用 _check_ffmpeg() 一次。
- normalize_video 仅在视频非 mp4 时调用 ffmpeg。
- extract_audio 始终调用 ffmpeg 提取 16kHz 单声道 WAV。
"""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".aac", ".ogg", ".m4a", ".wma"}
VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mkv",
    ".mov",
    ".wmv",
    ".flv",
    ".webm",
    ".m4v",
    ".mpeg",
    ".mpg",
}


def _check_ffmpeg() -> None:
    """导入时检查 ffmpeg 是否可用"""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg 未安装或不在 PATH 中。Windows: 运行 winget install ffmpeg 或 go install 安装。")


# 模块加载时执行一次检查
_check_ffmpeg()


def is_video(path: Path) -> bool:
    """判断是否为视频文件（基于扩展名）"""
    return path.suffix.lower() in VIDEO_EXTENSIONS


def is_audio(path: Path) -> bool:
    """判断是否为音频文件（基于扩展名）"""
    return path.suffix.lower() in AUDIO_EXTENSIONS


def normalize_video(path: Path, work_dir: Path) -> Path:
    """将非 mp4 视频转为 mp4（ffmpeg 转码）。

    如果输入已经是 mp4，直接返回原路径。

    Args:
        path: 输入视频文件路径
        work_dir: 临时输出目录

    Returns:
        输出 mp4 文件路径（如果是 mp4 则返回原路径）
    """
    if path.suffix.lower() == ".mp4":
        return path

    output_path = work_dir / f"{path.stem}.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(path),
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(output_path),
        ],
        check=True,
        capture_output=True,
    )
    return output_path


def extract_audio(path: Path, work_dir: Path) -> Path:
    """从视频 / 音频提取 16kHz 单声道 WAV（ffmpeg）。

    Args:
        path: 输入视频或音频文件路径
        work_dir: 临时输出目录

    Returns:
        输出 WAV 文件路径
    """
    output_path = work_dir / "extracted_audio.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(path),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_path),
        ],
        check=True,
        capture_output=True,
    )
    return output_path


def get_audio_duration(path: Path) -> float:
    """获取音频文件时长（秒）。

    Args:
        path: 音频文件路径

    Returns:
        时长（秒）
    """
    info = sf.info(str(path))
    return float(info.duration)


def save_wav(waveform: "np.ndarray", sample_rate: int, path: Path) -> None:
    """保存 float32 波形为 16kHz 单声道 WAV（ffmpeg 重采样）。

    使用 ffmpeg 确保输出格式统一（16kHz 单声道 PCM），
    避免 soundfile 写入的 WAV 文件因字节对齐/元数据差异导致 MOSS CLI 无法打开。

    Args:
        waveform: float32 波形数据
        sample_rate: 输入采样率（通常 16000）
        path: 输出 WAV 路径
    """
    import tempfile

    # 先写临时 float32 WAV，再用 ffmpeg 转为 16kHz 单声道
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    sf.write(tmp_path, waveform, sample_rate, subtype="float")

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            tmp_path,
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
