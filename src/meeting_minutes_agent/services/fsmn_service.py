"""FSMN VAD 服务封装（FunASR fsmn-vad 本地模型）

.. deprecated::
    Use :class:`FunASRService` (local AutoModel) instead.
    FSMN VAD 能力已集成到统一 AutoModel 中，通过 vad_kwargs 控制分段质量。
    此模块将在后续版本中移除。
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

from funasr import AutoModel

from meeting_minutes_agent.schemas import AudioInput

logger = logging.getLogger(__name__)

_DEPRECATION_MSG = (
    "FSMNService is deprecated; use FunASRService (local AutoModel) instead. FSMN VAD 能力已集成到统一 AutoModel 中。"
)


class FSMNService:
    """FunASR FSMN-VAD 封装（局部窗口调用）

    .. deprecated::
        Use :class:`FunASRService` instead.
    """

    def __init__(self, model_path: str | Path | None = None):
        warnings.warn(_DEPRECATION_MSG, category=DeprecationWarning, stacklevel=2)
        """
        加载 FSMN-VAD 模型。

        Args:
            model_path: 本地模型目录路径。如果为 None，使用默认模型名从 hub 下载。
        """
        if model_path is None:
            model_path = "fsmn-vad"

        self._model_path = Path(model_path)
        self._model = AutoModel(
            model=str(self._model_path),
            device="cpu",
            hub="ms",
            disable_update=True,
        )
        logger.info("FSMN-VAD model loaded from: %s", self._model_path)

    def detect_local(
        self,
        audio: AudioInput,
        win_start: float,
        win_end: float,
        threshold: float,
    ) -> list[tuple[float, float]]:
        """
        在局部窗口内做 FSMN VAD 检测。

        策略：
        1. 将窗口对应的音频片段裁剪出来
        2. 对裁剪片段做 VAD 检测（返回 ms 单位的区间）
        3. 将 ms 区间偏移回原始音频坐标系

        Args:
            audio: 完整音频
            win_start: 窗口起始秒（在原始音频中的位置）
            win_end: 窗口结束秒（在原始音频中的位置）
            threshold: 检测阈值（FunASR fsmn-vad 内部不支持直接传 threshold，
                       通过 min_speech_duration_ms 间接控制灵敏度）

        Returns:
            精修后的 (start_sec, end_sec) 区间列表，坐标在原始音频中
        """
        if win_end <= win_start:
            logger.warning("Invalid window: [%.2f, %.2f]", win_start, win_end)
            return []

        # 1. 裁剪窗口音频
        sr = audio.sample_rate
        s_idx = int(win_start * sr)
        e_idx = int(win_end * sr)
        window_audio = audio.waveform[s_idx:e_idx]
        window_duration = (e_idx - s_idx) / sr

        if len(window_audio) < sr * 0.1:
            logger.debug("Window too short (%.2fs), skip", window_duration)
            return []

        # 2. 对窗口音频做 VAD
        res = self._model.generate(input=window_audio, sr=sr)

        # 3. 解析结果并偏移回原始坐标系
        # FunASR fsmn-vad 返回格式: [{'key': 'output', 'value': [[start_ms, end_ms]]}]
        # 单位是毫秒
        intervals = []
        for item in res:
            for seg in item["value"]:
                start_ms, end_ms = seg[0], seg[1]
                # ms → sec，加上窗口偏移
                abs_start = win_start + start_ms / 1000.0
                abs_end = win_start + end_ms / 1000.0
                intervals.append((abs_start, abs_end))

        logger.debug(
            "FSMN detect_local: window=[%.2f, %.2f], %d intervals",
            win_start,
            win_end,
            len(intervals),
        )
        return intervals
