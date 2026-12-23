"""Silero VAD 服务封装"""

from __future__ import annotations

import logging

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from meeting_minutes_agent.schemas import AudioInput, SpeechSegment

logger = logging.getLogger(__name__)


class SileroService:
    """Silero VAD 封装（主 + 兜底双阈值）"""

    def __init__(self) -> None:
        self._model = load_silero_vad()
        torch.set_num_threads(1)
        logger.info("Silero VAD model loaded")

    def detect(
        self,
        audio: AudioInput,
        threshold: float,
        min_speech_duration_ms: int = 300,
        min_silence_duration_ms: int = 200,
    ) -> list[SpeechSegment]:
        """
        对完整音频做 Silero VAD 检测。

        Args:
            audio: 音频输入
            threshold: 检测阈值（越高越严格，越低越敏感）
            min_speech_duration_ms: 最小语音时长（ms），过滤短噪声
            min_silence_duration_ms: 最小静音间隔（ms），控制区间分割粒度

        Returns:
            语音区间列表
        """
        waveform = audio.waveform
        sample_rate = audio.sample_rate

        # 确保输入是 torch.Tensor（Silero 对 tensor 支持最好）
        if isinstance(waveform, np.ndarray):
            wav_tensor = torch.from_numpy(waveform).float()
        else:
            wav_tensor = waveform

        # Silero 要求 16kHz / 8kHz
        if sample_rate not in (8000, 16000):
            logger.warning(
                "Silero VAD 仅支持 8kHz / 16kHz，当前 %dHz，可能影响精度",
                sample_rate,
            )

        # 调用官方 API
        timestamps = get_speech_timestamps(
            wav_tensor,
            self._model,
            sampling_rate=sample_rate,
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            return_seconds=True,
        )

        segments = [
            SpeechSegment(
                start=float(ts["start"]),
                end=float(ts["end"]),
                source="silero",
                confidence=threshold,
            )
            for ts in timestamps
        ]

        logger.debug(
            "SileroService.detect: threshold=%.2f, %d segments detected",
            threshold,
            len(segments),
        )
        return segments
