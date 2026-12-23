"""音频 IO 工具"""

import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from meeting_minutes_agent.schemas import AudioInput

# Formats that soundfile cannot read natively
_SOUNDFILE_UNSUPPORTED = {".m4a", ".aac", ".ogg", ".flac", ".wma", ".opus", ".mp3", ".mp4"}


def _convert_with_ffmpeg(path: str, target_sr: int, target_channels: int) -> np.ndarray:
    """Use ffmpeg to decode audio to target_sr/target_channels float32 WAV via temp file."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        cmd = [
            "ffmpeg",
            "-i",
            path,
            "-ar",
            str(target_sr),
            "-ac",
            str(target_channels),
            "-acodec",
            "pcm_f32le",
            "-y",
            tmp_path,
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        waveform, _ = sf.read(tmp_path, dtype="float32")
    finally:
        os.unlink(tmp_path)
    return waveform


def load_audio(
    path: str,
    target_sr: int = 16000,
    channels: int = 1,
) -> AudioInput:
    """
    加载音频文件并转换为指定采样率/声道数。

    对于 soundfile 不支持的格式（如 M4A、OGG、FLAC、WMA 等），
    自动调用 ffmpeg 解码为 WAV 再读取。

    Args:
        path: 音频文件路径
        target_sr: 目标采样率
        channels: 目标声道数

    Returns:
        AudioInput
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in _SOUNDFILE_UNSUPPORTED:
        waveform = _convert_with_ffmpeg(path, target_sr, channels)
        sr = target_sr  # already decoded at target_sr
    else:
        waveform, sr = sf.read(path, dtype="float32")

    # 多声道 → 单声道
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    # 确保 1-D（soundfile 有时返回 (n_channels, n_samples) 或 (1,) 单声道）
    waveform = np.asarray(waveform).flatten()
    # 重采样
    if sr != target_sr:
        import librosa

        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)
    duration = len(waveform) / target_sr
    return AudioInput(
        path=path,
        waveform=waveform,
        sample_rate=target_sr,
        duration=duration,
    )


def crop_waveform(
    audio: AudioInput,
    start: float,
    end: float,
) -> np.ndarray:
    """
    根据时间戳截取音频片段。

    Args:
        audio: AudioInput
        start: 起始秒
        end:   结束秒

    Returns:
        单声道 float32 波形
    """
    sr = audio.sample_rate
    s_idx = max(0, int(start * sr))
    e_idx = min(len(audio.waveform), int(end * sr))
    chunk = audio.waveform[s_idx:e_idx]
    if chunk.ndim > 1:
        chunk = chunk.mean(axis=1)
    return chunk.astype(np.float32)


def extract_chunk(
    audio_path: str,
    start: float,
    end: float,
    target_sr: int = 16000,
) -> np.ndarray:
    """从音频文件中提取指定时间段的片段。

    使用 ffmpeg 精确提取，确保输出格式统一（16kHz 单声道 PCM）。

    Args:
        audio_path: 音频文件路径
        start: 起始时间（秒）
        end: 结束时间（秒）
        target_sr: 目标采样率

    Returns:
        单声道 float32 波形
    """
    duration = end - start
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            audio_path,
            "-ss",
            str(start),
            "-t",
            str(duration),
            "-ar",
            str(target_sr),
            "-ac",
            "1",
            "-c:a",
            "pcm_f32le",
            tmp_path,
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        waveform, _ = sf.read(tmp_path, dtype="float32")
    finally:
        os.unlink(tmp_path)
    return waveform
