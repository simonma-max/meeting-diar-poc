"""Stage 1: 从语音段推导静音段。

输入：audio（session.audio_path）+ speech_segments（可选，session）
输出：session.silence_segments；01_vad/vad_silence_points.json（materialize）

数据流：
  audio + speech_segments (可选) -> derive_silence_points() -> silence_segments
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, ClassVar

from meeting_minutes_agent.orchestration.stage_io import StageIO
from meeting_minutes_agent.schemas import AudioInput
from meeting_minutes_agent.schemas.moss_td_types import SilenceSegment
from meeting_minutes_agent.schemas.session import SessionData
from meeting_minutes_agent.services.silero_service import SileroService
from meeting_minutes_agent.utils.audio_io import load_audio

logger = logging.getLogger(__name__)


class VadSilenceDerivationStage:
    """从语音段推导静音段。

    规则：
    - prev_end = 0.0
    - 遍历 speech_segments：若 gap = seg.start - prev_end >= min_silence_sec，记录静音段
    - 末尾静音：tail = total_dur - prev_end，若 tail >= min_silence_sec，记录

    min_silence_sec 由 silero_vad.min_silence_duration_ms 统一派生，避免
    VAD、derived silence、three_level_split L3 三处各写一个阈值。
    """

    stage_name = "vad_silence_derivation"
    config_section_name = "silero_vad"

    io: ClassVar[StageIO] = StageIO(
        depends_on=(),
        output_fields=("silence_segments", "speech_segments"),
        required_output_fields=("silence_segments",),
    )

    def __init__(self, cfg: Any = None):
        self.cfg = cfg

    def run(self, session: SessionData, config: Any) -> SessionData:
        """执行阶段：VAD 语音段 → 静音段。

        Args:
            session: SessionData（读 audio_path / speech_segments / audio_duration）
            config: AppConfig（读 silero_vad 段）

        Returns:
            session（silence_segments / speech_segments 已写回，stage 已标记完成）
        """
        section = getattr(config, self.config_section_name, None)

        speech_segments = session.speech_segments
        if not speech_segments:
            audio = self._load_audio(session)
            speech_segments = self._run_silero_vad(audio, section)
            session.speech_segments = speech_segments
            logger.info("Silero VAD produced %d speech segments", len(speech_segments))
            total_dur = audio.duration
        else:
            total_dur = float(session.audio_duration or 0.0)
            if total_dur <= 0.0:
                audio = self._load_audio(session)
                total_dur = audio.duration

        min_silence_ms = getattr(section, "min_silence_duration_ms", 1000) if section is not None else 1000
        min_silence_sec = max(0.0, float(min_silence_ms) / 1000.0)
        silence_segments = self.derive_silence_points(
            speech_segments,
            total_dur,
            min_silence_sec=min_silence_sec,
        )
        session.silence_segments = silence_segments

        logger.info(
            "VadSilenceDerivationStage: %d speech segments -> %d silence segments (total_dur=%.2fs)",
            len(speech_segments),
            len(silence_segments),
            total_dur,
        )
        session.mark_stage_completed(self.stage_name)
        return session

    @staticmethod
    def _load_audio(session: SessionData) -> AudioInput:
        """从 session.audio_path 加载音频。

        Args:
            session: SessionData

        Returns:
            AudioInput

        Raises:
            ValueError: session.audio_path 缺失
        """
        if session.audio_path is None:
            raise ValueError("session 中缺少 audio_path")
        return load_audio(str(session.audio_path))

    def materialize_to_disk(self, session: SessionData) -> None:
        """落盘 01_vad/vad_silence_points.json（从 session 派生）。

        Args:
            session: SessionData（读 meeting_dir / silence_segments / speech_segments / audio_duration）
        """
        if session.meeting_dir is None:
            return  # 纯内存 session（N4）：无目录，跳过磁盘物化
        min_silence_ms = getattr(self.cfg, "min_silence_duration_ms", 1000) if self.cfg is not None else 1000
        self._save_silence_points(
            meeting_dir=session.meeting_dir,
            silence_segments=session.silence_segments,
            speech_segments=session.speech_segments,
            total_dur=session.audio_duration,
            min_silence_ms=min_silence_ms,
        )

    @staticmethod
    def _save_silence_points(
        meeting_dir: Path,
        silence_segments: list[Any],
        speech_segments: list[Any],
        total_dur: float,
        min_silence_ms: float = 1000.0,
    ) -> None:
        """落盘 vad_silence_points.json 到 01_vad/。

        Args:
            meeting_dir: 会议目录
            silence_segments: 静音段列表
            speech_segments: 语音段列表
            total_dur: 音频总时长
        """
        vad_dir = Path(meeting_dir) / "01_vad"
        vad_dir.mkdir(parents=True, exist_ok=True)

        points = []
        for idx, seg in enumerate(silence_segments):
            if hasattr(seg, "to_dict"):
                points.append(seg.to_dict())
            elif isinstance(seg, dict):
                points.append(seg)
            else:
                points.append(
                    {"start": round(seg.start, 3), "end": round(seg.end, 3), "duration": round(seg.duration, 3)}
                )

        data = {
            "engine": "silero_vad",
            "params": {"min_silence_duration_ms": int(min_silence_ms)},
            "total_count": len(silence_segments),
            "total_speech_segments": len(speech_segments),
            "total_duration": round(total_dur, 3),
            "points": points,
        }

        output_file = vad_dir / "vad_silence_points.json"
        output_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("VAD silence points saved: %s (%d points)", output_file, len(points))

    def _run_silero_vad(self, audio: Any, config_section: Any) -> list[dict[str, float]]:
        """调用 Silero VAD 检测语音段。

        Args:
            audio: 音频输入（AudioInput 或 dict）
            config_section: 配置节（含 silero_vad 子配置）

        Returns:
            语音段列表 [{start, end}]
        """
        # 获取波形和采样率
        if hasattr(audio, "waveform"):
            waveform = audio.waveform
            sample_rate = audio.sample_rate
            duration = float(getattr(audio, "duration", len(waveform) / sample_rate))
        elif isinstance(audio, dict) and "waveform" in audio:
            waveform = audio["waveform"]
            sample_rate = audio.get("sample_rate", 16000)
            duration = float(audio.get("duration", len(waveform) / sample_rate))
        else:
            raise ValueError("audio 中缺少 waveform")

        # 构建 AudioInput（SileroService 需要）
        audio_input = AudioInput(
            path="",
            waveform=waveform,
            sample_rate=sample_rate,
            duration=duration,
        )

        # 解析 VAD 参数
        threshold = getattr(config_section, "main_threshold", 0.5)
        min_speech_dur = getattr(config_section, "min_speech_duration_ms", 300)
        min_silence_dur = getattr(config_section, "min_silence_duration_ms", 200)

        # 调用 Silero VAD
        service = SileroService()
        segments = service.detect(
            audio=audio_input,
            threshold=threshold,
            min_speech_duration_ms=min_speech_dur,
            min_silence_duration_ms=min_silence_dur,
        )

        # 转换为字典格式
        return [{"start": seg.start, "end": seg.end} for seg in segments]

    @staticmethod
    def derive_silence_points(
        speech_segments: list[Any],
        total_dur: float,
        min_silence_sec: float = 1.0,
    ) -> list[SilenceSegment]:
        """从语音段推导静音段。

        Args:
            speech_segments: 语音段列表，每个元素有 .start, .end 属性
            total_dur: 音频总时长（秒）

        Returns:
            静音段列表（仅 >= 1s）
        """
        silence_segments: list[SilenceSegment] = []

        # U4：先规范化为 (start, end) 并按时间排序，避免未排序/重叠输入导致
        # prev_end 回退或尾部静音计算错误。
        intervals: list[tuple[float, float]] = []
        for seg in speech_segments:
            start = float(seg.start if hasattr(seg, "start") else seg.get("start", 0.0))
            end = float(seg.end if hasattr(seg, "end") else seg.get("end", 0.0))
            if end > start:
                intervals.append((start, end))
        intervals.sort(key=lambda item: item[0])

        merged: list[list[float]] = []
        for start, end in intervals:
            if not merged or start > merged[-1][1]:
                merged.append([start, end])
            else:
                merged[-1][1] = max(merged[-1][1], end)

        prev_end = 0.0
        for start, end in merged:
            gap = start - prev_end
            if gap >= min_silence_sec:
                silence_segments.append(SilenceSegment(start=prev_end, end=start, duration=gap))
            prev_end = max(prev_end, end)

        # 末尾静音
        tail = total_dur - prev_end
        if tail >= min_silence_sec:
            silence_segments.append(SilenceSegment(start=prev_end, end=total_dur, duration=tail))

        return silence_segments
