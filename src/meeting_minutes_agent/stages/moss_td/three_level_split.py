"""Stage 2: 三级降级切分。

输入：silence_segments（session）+ audio（session.audio_path）
输出：session.chunks + session.split_points；02_split/ 产物（materialize）

数据流：
  silence_segments + audio -> three_level_split() -> chunks + split_points
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import soundfile as sf

from meeting_minutes_agent.orchestration.stage_io import StageIO
from meeting_minutes_agent.schemas import AudioInput
from meeting_minutes_agent.schemas.moss_td_types import SplitPoint
from meeting_minutes_agent.schemas.session import SessionData
from meeting_minutes_agent.utils.audio_io import load_audio

logger = logging.getLogger(__name__)


class ThreeLevelSplitStage:
    """三级降级切分。

    算法：
    1. current = 0.0
    2. 循环直到 current >= audio_dur：
       - window = [current, current + target_len]
       - 在 window 内搜索 >= 3s 静音 -> 一级
       - 若未找到，搜索 >= 2s 静音 -> 二级
       - 若未找到，搜索 >= 1s 静音 -> 三级
       - 若未找到，硬切在 current + max_len -> 硬切
       - 记录 split_point
       - current = split.time（硬切时 current += max_len - overlap）
    3. 切分点 <= min_len 处合并
    4. 输出 chunks + split_points（bridge 由 BridgeCacheBuilderStage 填充）

    硬规则：
    - 单段长度 in [min_len, max_len]
    - 硬切点两侧设置 3s 重叠
    """

    stage_name = "three_level_split"
    config_section_name = "split"

    io: ClassVar[StageIO] = StageIO(
        depends_on=("vad_silence_derivation",),
        output_fields=("chunks", "split_points"),
        required_output_fields=("chunks", "split_points"),
    )

    def __init__(self, cfg: Any = None):
        self.cfg = cfg

    def run(self, session: SessionData, config: Any) -> SessionData:
        """执行阶段：三级降级切分。

        Args:
            session: SessionData（读 silence_segments / audio_path）
            config: AppConfig（读 split 段）

        Returns:
            session（chunks / split_points 已写回，stage 已标记完成）

        Raises:
            ValueError: session.audio_path 缺失
        """
        silence_segments = session.silence_segments

        # 推导音频总时长：优先使用 session 已加载的 duration，避免仅为取 duration 重复加载整段音频
        audio_dur = float(session.audio_duration or 0.0)
        if audio_dur <= 0.0:
            audio = self._load_audio(session)
            audio_dur = audio.duration

        # 解析配置
        section = getattr(config, self.config_section_name, None)
        target_len = getattr(section, "target_len", 240.0)
        min_len = getattr(section, "min_len", 120.0)
        max_len = getattr(section, "max_len", 240.0)
        prefer_silence_dur = getattr(section, "prefer_silence_dur", 3.0)
        fallback_silence_dur = getattr(section, "fallback_silence_dur", 2.0)
        hard_overlap = getattr(section, "hard_overlap", 3.0)
        search_window = getattr(section, "search_window", 60.0)
        # L3 静音阈值与 VAD/derive_silence_points 同源，避免三处各写一个 1s。
        vad_section = getattr(config, "silero_vad", None)
        min_silence_ms = getattr(vad_section, "min_silence_duration_ms", 1000) if vad_section is not None else 1000
        min_silence_sec = max(0.0, float(min_silence_ms) / 1000.0)

        # 将 silence_segments 转换为字典格式供内部函数使用
        silence_dicts: list[dict[str, float]] = []
        for s in silence_segments:
            if hasattr(s, "to_dict"):
                silence_dicts.append(s.to_dict())
            elif isinstance(s, dict):
                silence_dicts.append(s)
            else:
                silence_dicts.append({"start": s.start, "end": s.end, "duration": s.duration})

        # 执行三级降级切分
        chunks, split_points = self.three_level_split(
            silence_points=silence_dicts,
            audio_dur=audio_dur,
            target_len=target_len,
            min_len=min_len,
            max_len=max_len,
            prefer_silence_dur=prefer_silence_dur,
            fallback_silence_dur=fallback_silence_dur,
            hard_overlap=hard_overlap,
            search_window=search_window,
            min_silence_sec=min_silence_sec,
            audio_path=str(session.audio_path),
        )

        session.chunks = chunks
        session.split_points = split_points

        logger.info(
            "ThreeLevelSplitStage: audio_dur=%.2fs -> %d chunks, %d split points",
            audio_dur,
            len(chunks),
            len(split_points),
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
        """落盘 02_split/ 产物（从 session 派生）。

        产物：
        - chunks/chunk_XXX.wav（需完整 waveform，从 session.audio_path 重新加载）
        - split_points.json / chunks.json / split_quality_report.json

        Args:
            session: SessionData（读 meeting_dir / chunks / split_points / audio_path / audio_duration）
        """
        if session.meeting_dir is None:
            return  # 纯内存 session（N4）：无目录，跳过磁盘物化

        # chunk WAV 需要完整 waveform；audio_path 缺失时跳过 WAV 写入（JSON 产物仍可派生）
        if session.audio_path is not None:
            audio = load_audio(str(session.audio_path))
            self._write_chunk_files(session.chunks, audio.waveform, audio.sample_rate, session.meeting_dir)
        else:
            logger.warning("materialize: session.audio_path 缺失，跳过 chunk WAV 写入")

        self._write_split_outputs(session.chunks, session.split_points, session.audio_duration, session.meeting_dir)

    @staticmethod
    def _write_chunk_files(
        chunks: list[dict[str, Any]],
        waveform: np.ndarray,
        sample_rate: int,
        output_dir: str | Path,
    ) -> None:
        """将每个 chunk 写为独立 WAV 文件到 02_split/chunks/。

        Args:
            chunks: 切分后的 chunk 列表（含 start/end 时间戳）
            waveform: 完整音频波形（float32）
            sample_rate: 采样率
            output_dir: 输出根目录
        """
        chunk_dir = os.path.join(str(output_dir), "02_split", "chunks")
        os.makedirs(chunk_dir, exist_ok=True)

        for chunk in chunks:
            start_s = chunk["start"]
            end_s = chunk["end"]
            s_idx = int(start_s * sample_rate)
            e_idx = int(end_s * sample_rate)
            s_idx = max(0, s_idx)
            e_idx = min(len(waveform), e_idx)

            if e_idx <= s_idx:
                logger.warning(
                    "chunk %d 区间越界（start=%.2f, end=%.2f, sr=%d），跳过。",
                    chunk["idx"],
                    start_s,
                    end_s,
                    sample_rate,
                )
                continue

            chunk_data = waveform[s_idx:e_idx]

            # soundfile int16 写入：先 clip 再映射到 int16，避免 astype 溢出/回绕
            chunk_clipped = np.clip(chunk_data, -1.0, 1.0)
            chunk_int16 = (chunk_clipped * 32767).astype(np.int16)

            filepath = os.path.join(chunk_dir, f"chunk_{chunk['idx']:03d}.wav")
            sf.write(filepath, chunk_int16, sample_rate, subtype="PCM_16")
            logger.debug("已写入 chunk %d -> %s (%.2fs)", chunk["idx"], filepath, chunk["duration"])

    @staticmethod
    def _write_split_outputs(
        chunks: list[dict[str, Any]],
        split_points: list[SplitPoint],
        audio_dur: float,
        output_dir: str | Path,
    ) -> None:
        """落盘 split_points.json, chunks.json, split_quality_report.json 到 02_split/。

        Args:
            chunks: 切分后的 chunk 列表
            split_points: 切分点列表
            audio_dur: 音频总时长
            output_dir: 输出根目录
        """
        split_dir = os.path.join(str(output_dir), "02_split")
        os.makedirs(split_dir, exist_ok=True)

        # D2: split_points.json
        _write_split_points(split_dir, split_points)

        # D3: chunks.json
        _write_chunks_json(split_dir, chunks)

        # D4: split_quality_report.json
        _write_split_quality_report(split_dir, split_points, chunks, audio_dur)

        logger.info("Split outputs saved: split_points.json, chunks.json, split_quality_report.json")

    @staticmethod
    def three_level_split(
        silence_points: list[dict[str, float]],
        audio_dur: float,
        target_len: float = 240.0,
        min_len: float = 120.0,
        max_len: float = 240.0,
        prefer_silence_dur: float = 3.0,
        fallback_silence_dur: float = 2.0,
        hard_overlap: float = 3.0,
        search_window: float = 60.0,
        min_silence_sec: float = 1.0,
        audio_path: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[SplitPoint]]:
        """三级降级切分算法。

        Args:
            silence_points: 静音段列表 [{start, end, duration}]
            audio_dur: 音频总时长（秒）
            target_len: 目标窗口长度
            min_len: 最小段长度
            max_len: 最大段长度
            prefer_silence_dur: 优先静音时长（一级）
            fallback_silence_dur: 退回静音时长（二级）
            hard_overlap: 硬切重叠长度
            search_window: 搜索窗口半径
            min_silence_sec: L3 静音阈值（由 silero_vad.min_silence_duration_ms 传入）
            audio_path: 源音频文件路径

        Returns:
            (chunks, split_points)
        """
        chunks: list[dict[str, Any]] = []
        split_points: list[SplitPoint] = []

        current = 0.0
        split_idx = 0
        ideal_base = 0.0  # 理想切分点基数（target_len 整数倍）

        # 按 start 排序静音段
        silence_points = sorted(silence_points, key=lambda s: s["start"])

        # 最大迭代次数兜底，防止异常情况下无限循环
        max_iterations = int(audio_dur / max(min_len, 1.0)) + 100
        iteration = 0

        while current < audio_dur:
            iteration += 1
            if iteration > max_iterations:
                logger.error(
                    "three_level_split 迭代次数异常（%d 次），强制退出。current=%.2f, audio_dur=%.2f",
                    iteration,
                    current,
                    audio_dur,
                )
                break

            old_current = current
            # U1/U2：搜索范围不得越过 max_len；静音允许与窗口取交集。
            search_end = min(current + target_len + search_window, current + max_len, audio_dur)
            allowed_min = min(current + min_len, audio_dur)
            allowed_max = search_end

            # 在合法切分区间内查找静音段（按等级依次降级）
            win_start = current
            win_end = search_end
            split_time, level, silence_dur, silence_range = None, None, 0.0, None
            for min_dur, level_name in (
                (prefer_silence_dur, "L1_3s"),
                (fallback_silence_dur, "L2_2s"),
                (min_silence_sec, "L3_1s"),
            ):
                result = _find_silence_in_window(
                    silence_points,
                    win_start,
                    win_end,
                    min_dur,
                    split_min=allowed_min,
                    split_max=allowed_max,
                )
                if result is not None:
                    split_time, silence_dur, silence_range = result
                    level = level_name
                    break

            # 硬切
            if split_time is None:
                split_time = search_end
                level = "HARD"
                silence_dur = 0.0
                silence_range = None

            # U1：避免剩余尾块 < min_len。能延伸到音频末尾时直接收尾，
            # 否则把切点调整到 audio_dur - min_len（仍受 max_len 约束）。
            if split_time < audio_dur - 1e-6 and audio_dur - split_time < min_len:
                if audio_dur - current <= max_len + 1e-6:
                    split_time = audio_dur
                else:
                    candidate = audio_dur - min_len
                    if current + min_len - 1e-6 <= candidate <= current + max_len + 1e-6:
                        split_time = candidate
                level = "HARD"
                silence_dur = 0.0
                silence_range = None

            # 判断是否到达音频末尾
            is_last = split_time >= audio_dur - 1e-6

            # 保护：切分点没有前进且不是最后一段，强制硬切前进
            if not is_last and split_time <= current + 1e-6:
                logger.warning(
                    "切分点未前进（current=%.2f, split_time=%.2f），强制硬切前进。",
                    current,
                    split_time,
                )
                split_time = min(current + max_len, audio_dur)
                level = "HARD"
                silence_dur = 0.0
                silence_range = None
                if split_time >= audio_dur - 1e-6:
                    is_last = True

            # Type guard: after hard cut fallback, level is guaranteed to be set
            assert level is not None

            # 计算风险等级
            risk = _calculate_risk(level, silence_dur)

            # 计算理想切分点
            ideal_time = round(ideal_base + target_len, 1)
            offset_from_ideal = split_time - ideal_time

            split_point = SplitPoint(
                idx=split_idx,
                time=split_time,
                level=level,
                silence_dur=silence_dur,
                silence_range=silence_range,
                risk=risk,
                ideal_time=ideal_time,
                offset_from_ideal=offset_from_ideal,
                search_window=(win_start, win_end),
                bridge=None,  # 暂不构建，由 BridgeCacheBuilderStage 处理
                notes=f"level={level}, silence={silence_dur:.1f}s",
            )
            split_points.append(split_point)

            # 记录 chunk
            chunk_duration = split_time - current
            chunk_idx = len(chunks)

            # 计算与前一 chunk 的重叠
            overlap_with_prev: float | None = None
            if chunk_idx > 0:
                prev_end = chunks[-1]["end"]
                if current < prev_end:
                    overlap_with_prev = prev_end - current

            chunk = {
                "idx": chunk_idx,
                "start": current,
                "end": split_time,
                "duration": chunk_duration,
                "split_level": level,
                "overlap_with_prev": overlap_with_prev,
                "overlap_with_next": None,  # 待后续填充
                "audio_path": audio_path,
                "moss_status": "pending",
                "notes": None,
            }
            chunks.append(chunk)

            # 如果是最后一段，直接结束循环
            if is_last:
                break

            # 更新 current
            if level == "HARD":
                current = split_time - hard_overlap if split_time > hard_overlap else split_time
                # 保护：必须前进
                if current <= old_current:
                    current = split_time
                ideal_base = current  # 硬切后重新对齐理想点
            else:
                current = split_time
                # 保护：必须前进
                if current <= old_current:
                    current = old_current + 1e-6
                # 每成功切一次，理想基数前进 target_len
                ideal_base += target_len

            split_idx += 1

        # 填充 overlap_with_next（当前 chunk 与下一 chunk 的重叠）
        for i in range(len(chunks) - 1):
            curr_end = chunks[i]["end"]
            next_start = chunks[i + 1]["start"]
            if next_start < curr_end:
                chunks[i]["overlap_with_next"] = curr_end - next_start

        return chunks, split_points


def _find_silence_in_window(
    silence_points: list[dict[str, float]],
    win_start: float,
    win_end: float,
    min_dur: float,
    split_min: float | None = None,
    split_max: float | None = None,
) -> tuple[float, float, tuple[float, float]] | None:
    """在窗口内查找静音段，返回 (time, dur, range) 或 None。

    U2：静音段允许与搜索窗口取交集（不再要求整段静音完全落在窗口内）。
    U1：通过 split_min/split_max 约束切分点落在合法 chunk 长度区间。
    策略：选择交集最接近窗口末尾的静音段；切分点取交集的中点，
    避免下一轮窗口起点与该静音段起点重合导致重复选中。

    Args:
        silence_points: 静音段列表
        win_start: 搜索窗口起点
        win_end: 搜索窗口终点
        min_dur: 静音最小总时长
        split_min: 允许的切分点下界（默认 win_start）
        split_max: 允许的切分点上界（默认 win_end）
    """
    lo = win_start if split_min is None else max(win_start, split_min)
    hi = win_end if split_max is None else min(win_end, split_max)
    if hi <= lo:
        return None

    best_sp: dict[str, float] | None = None
    best_end = float("-inf")

    for sp in silence_points:
        s_start = sp["start"]
        s_end = sp["end"]
        s_dur = sp["duration"]

        # 静音段必须与搜索窗口有交集
        if s_end <= win_start or s_start >= win_end:
            continue
        if s_dur < min_dur:
            continue
        # 切分点合法区间必须与静音段有交集
        c_start = max(s_start, lo)
        c_end = min(s_end, hi)
        if c_end <= c_start:
            continue

        # 选择交集最接近窗口末尾的（贪心：让每段尽可能长）
        if c_end > best_end:
            best_end = c_end
            best_sp = sp

    if best_sp is None:
        return None

    s_start = best_sp["start"]
    s_end = best_sp["end"]
    s_dur = best_sp["duration"]
    c_start = max(s_start, lo)
    c_end = min(s_end, hi)
    split_time = (c_start + c_end) / 2.0
    return (split_time, s_dur, (s_start, s_end))


def _calculate_risk(level: str, silence_dur: float) -> str:
    """计算切分风险等级。

    Args:
        level: 切分级别
        silence_dur: 静音时长

    Returns:
        "low" | "medium" | "high"
    """
    if level == "HARD":
        return "high"
    if level == "L1_3s":
        return "low"
    if level == "L2_2s":
        return "medium"
    if level == "L3_1s":
        return "medium" if silence_dur >= 1.5 else "high"
    return "medium"


def _write_split_points(split_dir: str, split_points: list[SplitPoint]) -> None:
    """落盘 split_points.json 到 02_split/。

    Args:
        split_dir: 02_split 输出目录
        split_points: 切分点列表
    """
    level_summary: dict[str, int] = {}
    risk_summary: dict[str, int] = {}
    points = []
    for sp in split_points:
        d = sp.to_dict()
        points.append(d)
        level = d["level"]
        level_summary[level] = level_summary.get(level, 0) + 1
        risk = d["risk"]
        risk_summary[risk] = risk_summary.get(risk, 0) + 1

    data = {
        "total_splits": len(split_points),
        "level_summary": level_summary,
        "risk_summary": risk_summary,
        "split_points": points,
    }

    output_file = os.path.join(split_dir, "split_points.json")
    with open(output_file, "w", encoding="utf-8") as f:
        import json

        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info("split_points.json saved: %s (%d splits)", output_file, len(points))


def _write_chunks_json(split_dir: str, chunks: list[dict[str, Any]]) -> None:
    """落盘 chunks.json 到 02_split/。

    Args:
        split_dir: 02_split 输出目录
        chunks: chunk 列表
    """
    chunk_data = []
    for c in chunks:
        chunk_data.append(
            {
                "chunk_id": c["idx"],
                "start": round(c["start"], 3),
                "end": round(c["end"], 3),
                "duration": round(c["duration"], 3),
                "split_level": c.get("split_level"),
                "overlap_with_prev": round(c["overlap_with_prev"], 3)
                if c.get("overlap_with_prev") is not None
                else None,
                "overlap_with_next": round(c["overlap_with_next"], 3)
                if c.get("overlap_with_next") is not None
                else None,
                "audio_path": c.get("audio_path"),
                "moss_status": c.get("moss_status"),
                "notes": c.get("notes"),
            }
        )

    data = {
        "total_chunks": len(chunks),
        "chunks": chunk_data,
    }

    output_file = os.path.join(split_dir, "chunks.json")
    with open(output_file, "w", encoding="utf-8") as f:
        import json

        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info("chunks.json saved: %s (%d chunks)", output_file, len(chunk_data))


def _write_split_quality_report(
    split_dir: str,
    split_points: list[SplitPoint],
    chunks: list[dict[str, Any]],
    audio_dur: float,
) -> None:
    """落盘 split_quality_report.json 到 02_split/。

    Args:
        split_dir: 02_split 输出目录
        split_points: 切分点列表
        chunks: chunk 列表
        audio_dur: 音频总时长
    """
    level_distribution: dict[str, int] = {}
    alerts = []
    high_risk_splits = []

    for sp in split_points:
        level = sp.level
        level_distribution[level] = level_distribution.get(level, 0) + 1

        if sp.risk == "high":
            high_risk_splits.append(
                {
                    "split_idx": sp.idx,
                    "time": round(sp.time, 3),
                    "level": sp.level,
                    "silence_dur": round(sp.silence_dur, 3),
                }
            )

        if sp.level == "HARD":
            alerts.append(
                {
                    "type": "hard_cut",
                    "split_idx": sp.idx,
                    "time": round(sp.time, 3),
                    "message": f"Hard cut at {sp.time:.1f}s (no silence >= 1s found)",
                }
            )
        elif sp.level == "L3_1s" and sp.silence_dur < 1.5:
            alerts.append(
                {
                    "type": "short_silence",
                    "split_idx": sp.idx,
                    "time": round(sp.time, 3),
                    "message": f"Short silence ({sp.silence_dur:.1f}s) at split {sp.idx}",
                }
            )

    # 计算平均 chunk 时长
    avg_chunk_dur = sum(c["duration"] for c in chunks) / len(chunks) if chunks else 0.0

    recommendations = []
    if level_distribution.get("HARD", 0) > 0:
        recommendations.append("Consider increasing target_len or search_window to reduce hard cuts")
    if level_distribution.get("L3_1s", 0) > len(split_points) * 0.3:
        recommendations.append("High proportion of L3_1s splits; consider increasing fallback_silence_dur")

    data = {
        "total_splits": len(split_points),
        "total_chunks": len(chunks),
        "audio_duration": round(audio_dur, 3),
        "avg_chunk_duration": round(avg_chunk_dur, 3),
        "level_distribution": level_distribution,
        "alerts": alerts,
        "high_risk_splits": high_risk_splits,
        "recommendations": recommendations,
    }

    output_file = os.path.join(split_dir, "split_quality_report.json")
    with open(output_file, "w", encoding="utf-8") as f:
        import json

        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info("split_quality_report.json saved: %s", output_file)
