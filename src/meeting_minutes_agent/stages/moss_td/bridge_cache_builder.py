"""Stage 3: 桥接缓存构建与落盘。

输入：session.split_points + session.audio_path + session.speech_segments（可选）
输出：session.bridge_caches；02_split/bridge_cache/（materialize）

数据流：
  split_points + audio + speech_segments -> build_bridge_cache() -> bridge_caches

VAD 可靠性判断（reliability_guard_enabled）：
  - 用 VAD 语音段过滤窗口音频，计算真实语音时长
  - 语音占比 < min_voice_ratio → quality=low（不可靠）
  - 覆盖 VAD 切分和 hardcut 两种场景
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from meeting_minutes_agent.orchestration.stage_io import StageIO
from meeting_minutes_agent.schemas import AudioInput
from meeting_minutes_agent.schemas.moss_td_types import BridgeCache, SplitPoint
from meeting_minutes_agent.schemas.session import SessionData
from meeting_minutes_agent.services.moss_td_embedding_service import (
    get_td_embedding_service,
)
from meeting_minutes_agent.utils.audio_io import load_audio

logger = logging.getLogger(__name__)


class BridgeCacheBuilderStage:
    """桥接缓存构建与落盘。

    对每个切分点：
    1. 取切分点左侧 window 秒音频
    2. 取切分点右侧 window 秒音频
    3. （VAD 过滤）用 speech_segments 过滤出语音部分
    4. 分别提取声纹嵌入（CAM++=192-dim / ReDimNet2=192-dim / eres2net=512-dim）
    5. 计算桥接相似度
    6. 评估桥接质量（基于 voice_ratio + speech_dur）
    7. 将 BridgeCache 挂到 split_point.bridge
    8. 落盘到 02_split/bridge_cache/（materialize_to_disk）
    """

    stage_name = "bridge_cache_builder"
    config_section_name = "bridge"

    io: ClassVar[StageIO] = StageIO(
        depends_on=("three_level_split", "vad_silence_derivation"),
        output_fields=("bridge_caches",),
        required_output_fields=("bridge_caches",),
    )

    def __init__(self, cfg: Any = None):
        self.cfg = cfg

    def run(self, session: SessionData, config: Any) -> SessionData:
        """执行阶段：桥接缓存构建。

        Args:
            session: SessionData（读 split_points / audio_path / speech_segments）
            config: AppConfig（读 bridge 段 + embedding 服务工厂）

        Returns:
            session（bridge_caches 已写回、split_points 带 bridge，stage 已标记完成）

        Raises:
            ValueError: session.audio_path 缺失
        """
        split_points = session.split_points

        # 解析配置
        section = getattr(config, self.config_section_name, None)
        enabled = bool(getattr(section, "enabled", False))
        compute_when_disabled = bool(getattr(section, "compute_when_disabled", False))
        window = getattr(section, "window", 5.0)
        min_speech_dur = getattr(section, "min_speech_dur", 2.0)
        reliability_guard_enabled = getattr(section, "reliability_guard_enabled", True)
        min_voice_ratio = getattr(section, "min_voice_ratio", 0.3)

        # U5：disabled 且未要求诊断时直接跳过嵌入，避免无意义计算
        if not enabled and not compute_when_disabled:
            for sp in split_points:
                sp.bridge = None
            session.bridge_caches = []
            logger.info(
                "BridgeCacheBuilderStage: bridge.enabled=false 且 compute_when_disabled=false，跳过 %d 个 split 的 bridge 计算",
                len(split_points),
            )
            session.mark_stage_completed(self.stage_name)
            return session

        audio = self._load_audio(session)
        waveform = audio.waveform
        sample_rate = audio.sample_rate

        # 获取 speech_segments（来自 vad_silence_derivation）
        speech_segments = session.speech_segments

        # 获取嵌入服务（工厂内部处理 config.embedding）
        emb_service = get_td_embedding_service(config)

        # 推断嵌入维度（优先服务/配置，避免硬编码）
        emb_dim = self._infer_emb_dim(emb_service, config)

        # 构建桥接缓存
        bridge_caches: list[BridgeCache] = []
        audio_dur = (
            audio.duration if getattr(audio, "duration", 0.0) else (len(waveform) / sample_rate if sample_rate else 0.0)
        )
        for sp in split_points:
            # 最后一个 split point 位于音频末尾（无右侧 chunk），不生成无意义 bridge
            if audio_dur > 0 and sp.time >= audio_dur - 1e-6:
                sp.bridge = None
                continue
            bridge = self._build_single_bridge(
                split_point=sp,
                waveform=waveform,
                sample_rate=sample_rate,
                window=window,
                min_speech_dur=min_speech_dur,
                min_voice_ratio=min_voice_ratio,
                reliability_guard_enabled=reliability_guard_enabled,
                speech_segments=speech_segments,
                emb_service=emb_service,
                emb_dim=emb_dim,
            )
            sp.bridge = bridge
            bridge_caches.append(bridge)

        session.bridge_caches = bridge_caches

        logger.info(
            "BridgeCacheBuilderStage: %d split points -> %d bridge caches",
            len(split_points),
            len(bridge_caches),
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
        """落盘 02_split/bridge_cache/（从 session 派生）。

        Args:
            session: SessionData（读 meeting_dir / split_points / chunks）
        """
        if session.meeting_dir is None:
            return  # 纯内存 session（N4）：无目录，跳过磁盘物化
        enabled = bool(getattr(self.cfg, "enabled", True)) if self.cfg is not None else True
        self._save_bridge_cache(
            session.meeting_dir,
            session.split_points,
            session.chunks,
            used_in_validation=enabled,
        )

    @staticmethod
    def _infer_emb_dim(emb_service: Any, config: Any = None) -> int:
        """从嵌入服务/配置推断向量维度。

        优先使用服务真实的 embedding_dim 属性，其次读取 config.embedding 对应服务的
        embedding_dim；仅在没有配置/服务信息时使用按名称的安全回退。
        """
        dim = getattr(emb_service, "embedding_dim", None)
        if dim:
            return int(dim)

        emb_cfg = getattr(config, "embedding", None) if config is not None else None
        if emb_cfg is not None:
            name = getattr(emb_service, "name", None) or getattr(emb_cfg, "service", None)
            sub_cfg = getattr(emb_cfg, name, None) if name else None
            sub_dim = getattr(sub_cfg, "embedding_dim", None) if sub_cfg is not None else None
            if sub_dim:
                return int(sub_dim)

        name = getattr(emb_service, "name", "unknown")
        if name == "eres2net":
            return 512
        return 192

    @staticmethod
    def _extract_speech_in_range(
        waveform: np.ndarray,
        sample_rate: int,
        start: float,
        end: float,
        speech_segments: list[Any],
    ) -> np.ndarray:
        """从窗口音频中提取 VAD 语音段。

        Args:
            waveform: 完整波形
            sample_rate: 采样率
            start: 窗口起始时间（秒）
            end: 窗口结束时间（秒）
            speech_segments: VAD 输出的语音段列表，每个元素有 .start/.end 属性

        Returns:
            拼接后的语音波形（仅包含 VAD 语音段）
        """
        if not speech_segments:
            # 无 VAD 数据，返回完整窗口
            start_sample = int(start * sample_rate)
            end_sample = int(end * sample_rate)
            return waveform[start_sample:end_sample]

        # 收集窗口内的语音段
        parts: list[np.ndarray] = []
        for seg in speech_segments:
            seg_start = seg.start if hasattr(seg, "start") else seg.get("start", 0)
            seg_end = seg.end if hasattr(seg, "end") else seg.get("end", 0)

            # 与窗口求交集
            overlap_start = max(seg_start, start)
            overlap_end = min(seg_end, end)

            if overlap_end > overlap_start:
                s0 = int(overlap_start * sample_rate)
                s1 = int(overlap_end * sample_rate)
                parts.append(waveform[s0:s1])

        if not parts:
            # 窗口内无语音，返回零向量（与空音频行为一致）
            return np.array([], dtype=waveform.dtype)

        return np.concatenate(parts)

    def _build_single_bridge(
        self,
        split_point: SplitPoint,
        waveform: np.ndarray,
        sample_rate: int,
        window: float,
        min_speech_dur: float,
        min_voice_ratio: float,
        reliability_guard_enabled: bool,
        speech_segments: list[Any],
        emb_service: Any,
        emb_dim: int,
    ) -> BridgeCache:
        """构建单个切分点的桥接缓存。

        VAD 可靠性判断：
        - 用 speech_segments 过滤窗口音频，计算真实语音时长
        - 语音占比 < min_voice_ratio → quality=low
        - 否则按语音时长评估 quality

        Args:
            split_point: 切分点信息
            waveform: 完整波形
            sample_rate: 采样率
            window: 桥接窗口长度（秒）
            min_speech_dur: 最小有效语音时长
            min_voice_ratio: 最小语音占比阈值
            reliability_guard_enabled: 是否启用 VAD 可靠性判断
            speech_segments: VAD 输出的语音段列表
            emb_service: 嵌入服务
            emb_dim: 嵌入维度

        Returns:
            BridgeCache 实例
        """
        split_time = split_point.time

        # 左侧窗口
        left_start = max(split_time - window, 0.0)
        left_end = split_time
        # 右侧窗口
        right_start = split_time
        right_end = min(split_time + window, len(waveform) / sample_rate)

        if reliability_guard_enabled:
            if speech_segments:
                # VAD 过滤：仅提取语音段
                left_audio = self._extract_speech_in_range(waveform, sample_rate, left_start, left_end, speech_segments)
                right_audio = self._extract_speech_in_range(
                    waveform, sample_rate, right_start, right_end, speech_segments
                )
            else:
                # U3：guard 启用但无 speech_segments 时不得静默当高可靠完整窗口
                left_audio = np.array([], dtype=waveform.dtype)
                right_audio = np.array([], dtype=waveform.dtype)
        else:
            # 旧行为：使用完整窗口音频
            left_samples = (int(left_start * sample_rate), int(left_end * sample_rate))
            right_samples = (int(right_start * sample_rate), int(right_end * sample_rate))
            left_audio = waveform[left_samples[0] : left_samples[1]]
            right_audio = waveform[right_samples[0] : right_samples[1]]

        # 提取嵌入（维度动态匹配 emb_dim，带错误处理）
        try:
            left_emb = emb_service.extract(left_audio) if len(left_audio) > 0 else np.zeros(emb_dim, dtype=np.float32)
        except Exception:
            logger.warning(
                "Bridge cache: left embedding extract failed for split %d, using zero vector",
                split_point.idx,
                exc_info=True,
            )
            left_emb = np.zeros(emb_dim, dtype=np.float32)

        try:
            right_emb = (
                emb_service.extract(right_audio) if len(right_audio) > 0 else np.zeros(emb_dim, dtype=np.float32)
            )
        except Exception:
            logger.warning(
                "Bridge cache: right embedding extract failed for split %d, using zero vector",
                split_point.idx,
                exc_info=True,
            )
            right_emb = np.zeros(emb_dim, dtype=np.float32)

        # 计算相似度（嵌入已 L2 归一化，np.dot = 余弦相似度）
        sim = (
            float(np.dot(left_emb, right_emb))
            if np.linalg.norm(left_emb) > 0 and np.linalg.norm(right_emb) > 0
            else 0.0
        )

        # 评估有效语音时长
        left_speech_dur = float(len(left_audio)) / sample_rate
        right_speech_dur = float(len(right_audio)) / sample_rate

        # 计算语音占比
        left_window_dur = left_end - left_start
        right_window_dur = right_end - right_start
        left_voice_ratio = left_speech_dur / left_window_dur if left_window_dur > 0 else 0.0
        right_voice_ratio = right_speech_dur / right_window_dur if right_window_dur > 0 else 0.0

        # 桥接质量评估
        quality = self._assess_bridge_quality(
            left_speech_dur,
            right_speech_dur,
            left_voice_ratio,
            right_voice_ratio,
            min_speech_dur,
            min_voice_ratio,
            reliability_guard_enabled,
        )

        return BridgeCache(
            split_idx=split_point.idx,
            split_time=split_time,
            left_emb=left_emb,
            right_emb=right_emb,
            sim=sim,
            quality=quality,
            left_speech_dur=left_speech_dur,
            right_speech_dur=right_speech_dur,
            left_voice_ratio=round(left_voice_ratio, 4),
            right_voice_ratio=round(right_voice_ratio, 4),
        )

    @staticmethod
    def _assess_bridge_quality(
        left_speech_dur: float,
        right_speech_dur: float,
        left_voice_ratio: float,
        right_voice_ratio: float,
        min_speech_dur: float,
        min_voice_ratio: float,
        reliability_guard_enabled: bool,
    ) -> str:
        """评估桥接质量。

        质量评估规则（按优先级）：
        1. VAD 可靠性判断：语音占比 < min_voice_ratio → low
        2. 语音时长足够 → high
        3. 语音时长一半以上 → medium
        4. 其他 → low

        Args:
            left_speech_dur: 左侧语音时长（秒）
            right_speech_dur: 右侧语音时长（秒）
            left_voice_ratio: 左侧语音占比
            right_voice_ratio: 右侧语音占比
            min_speech_dur: 最小有效语音时长
            min_voice_ratio: 最小语音占比阈值
            reliability_guard_enabled: 是否启用 VAD 可靠性判断

        Returns:
            "high" | "medium" | "low"
        """
        # VAD 可靠性判断：语音占比太低 → 不可靠
        if reliability_guard_enabled:
            if left_voice_ratio < min_voice_ratio or right_voice_ratio < min_voice_ratio:
                return "low"

        # 语音时长评估
        if left_speech_dur >= min_speech_dur and right_speech_dur >= min_speech_dur:
            return "high"
        if left_speech_dur >= min_speech_dur * 0.5 or right_speech_dur >= min_speech_dur * 0.5:
            return "medium"
        return "low"

    @staticmethod
    def _save_bridge_cache(
        meeting_dir: Path,
        split_points: list[SplitPoint],
        chunks: list[dict[str, Any]],
        used_in_validation: bool = True,
    ) -> None:
        """落盘桥接缓存到 02_split/bridge_cache/（per-split 文件）。

        每个切分点输出：
        - split_XXX_bridge.json — 桥接元数据（含 left_chunk_idx / right_chunk_idx）
        - split_XXX_left.npy — 左侧嵌入向量
        - split_XXX_right.npy — 右侧嵌入向量

        Args:
            meeting_dir: 会议目录
            split_points: 带 bridge 的切分点列表
            chunks: 分块列表（用于推导 left_chunk_idx / right_chunk_idx）
        """
        bridge_dir = Path(meeting_dir) / "02_split" / "bridge_cache"
        bridge_dir.mkdir(parents=True, exist_ok=True)

        # 构建 chunk 索引（按 idx）
        chunk_by_idx: dict[int, dict[str, Any]] = {c["idx"]: c for c in chunks}

        for sp in split_points:
            if sp.bridge is None:
                continue
            bridge = sp.bridge
            idx_str = f"{bridge.split_idx:03d}"

            # 推导 left_chunk_idx / right_chunk_idx：split point idx=n 位于 chunk n 与 chunk n+1 之间
            left_chunk_idx = bridge.split_idx if bridge.split_idx in chunk_by_idx else None
            right_chunk_idx = bridge.split_idx + 1 if (bridge.split_idx + 1) in chunk_by_idx else None

            # 桥接 JSON 元数据
            bridge_json = {
                "split_idx": bridge.split_idx,
                "split_time": round(bridge.split_time, 3),
                "left_speech_dur": round(bridge.left_speech_dur, 3),
                "right_speech_dur": round(bridge.right_speech_dur, 3),
                "left_voice_ratio": round(bridge.left_voice_ratio, 4),
                "right_voice_ratio": round(bridge.right_voice_ratio, 4),
                "left_chunk_idx": left_chunk_idx,
                "right_chunk_idx": right_chunk_idx,
                "left_emb_path": f"split_{idx_str}_left.npy",
                "right_emb_path": f"split_{idx_str}_right.npy",
                "sim": round(bridge.sim, 4),
                "quality": bridge.quality,
                "used_in_validation": used_in_validation,
            }
            (bridge_dir / f"split_{idx_str}_bridge.json").write_text(
                json.dumps(bridge_json, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # 嵌入向量 NPY（使用 np.save 以便后续 np.load 恢复）
            np.save(bridge_dir / f"split_{idx_str}_left.npy", bridge.left_emb)
            np.save(bridge_dir / f"split_{idx_str}_right.npy", bridge.right_emb)

        logger.info("Bridge cache saved to %s (%d splits)", bridge_dir, len(split_points))
