"""Stage 5: MOSS 原始输出 — 逐 chunk 调用 MOSS CLI

输入：session.chunks + session.audio_path
输出：session.chunks（enriched with moss_segments）
     落盘 03_moss_raw/chunk_XXX_moss_raw.json（永不覆盖，materialize）

数据流：
  chunks + audio -> MOSSService.transcribe_single() -> enriched chunks -> 03_moss_raw/
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from meeting_minutes_agent.orchestration.stage_io import StageIO
from meeting_minutes_agent.schemas import AudioInput
from meeting_minutes_agent.schemas.session import SessionData
from meeting_minutes_agent.services.moss_service import MOSSService
from meeting_minutes_agent.utils.audio_io import load_audio
from meeting_minutes_agent.utils.segment_time import get_end, get_start

logger = logging.getLogger(__name__)


class MossRawStage:
    """逐 chunk 调用 MOSS CLI，输出原始 JSON 到 03_moss_raw/。

    规则：
    - 每个 chunk 独立调用 MOSS CLI（transcribe_single）
    - 输出到 03_moss_raw/chunk_XXX_moss_raw.json（materialize 落盘）
    - 永不覆盖：若文件已存在，追加时间戳后缀
    - 失败不影响其他 chunk（容错）
    - truncated chunk 递归细分重试（max_depth=4，每份至少 30s）
    """

    stage_name = "moss_raw"
    config_section_name = "moss"

    io: ClassVar[StageIO] = StageIO(
        depends_on=("bridge_cache_builder",),
        output_fields=("chunks",),
        required_output_fields=("chunks",),
    )

    def __init__(self, cfg: Any = None):
        self.cfg = cfg
        self._moss_service: MOSSService | None = None
        logger.info("MossRawStage init")

    @property
    def moss_service(self):
        """懒加载 raw 服务：默认 MOSS，配置 provider=funasr 时用 FunASR。"""
        if self._moss_service is None:
            provider = str(getattr(self.cfg, "provider", "moss")).lower()
            if provider == "funasr":
                from meeting_minutes_agent.services.funasr_service import FunASRService

                logger.info("MossRawStage: using FunASR raw provider")
                self._moss_service = FunASRService(self.cfg)
            else:
                self._moss_service = MOSSService(self.cfg)
        return self._moss_service

    def run(self, session: SessionData, config: Any) -> SessionData:
        """执行 MOSS 原始转写。

        Args:
            session: SessionData（读 chunks / audio_path / meeting_dir）
            config: AppConfig（本 stage 不读配置段；MOSS 配置由 self.cfg 提供）

        Returns:
            session（chunks 已 enriched，stage 已标记完成）

        Raises:
            ValueError: session.audio_path 缺失
        """
        chunks = session.chunks

        if not chunks:
            logger.warning("MossRawStage: 无输入 chunks，跳过")
            session.mark_stage_completed(self.stage_name)
            return session

        # 1. 准备临时 WAV 目录（raw JSON / manifest 由 materialize 落盘）
        if session.meeting_dir is None:
            raise ValueError("MossRawStage.run 需要 session.meeting_dir（临时 WAV 目录）")
        moss_raw_dir = session.meeting_dir / "03_moss_raw"
        moss_raw_dir.mkdir(parents=True, exist_ok=True)

        # 2. 提取音频波形（一次性加载）
        audio = self._load_audio(session)
        waveform = audio.waveform
        sample_rate = audio.sample_rate
        logger.info(
            "MossRawStage: %d chunks, audio sr=%d, waveform len=%d",
            len(chunks),
            sample_rate,
            len(waveform),
        )

        # 3. 逐 chunk 调用 MOSS CLI
        enriched_chunks: list[dict[str, Any]] = []

        # 需要重试的 truncated chunk 队列（dict 含 chunk 数据 + sub_idx / depth / parent 元信息）
        retry_queue: list[dict[str, Any]] = []
        for chunk in chunks:
            retry_queue.append({**chunk, "_sub_idx": 0, "_depth": 0, "_parent_idx": chunk["idx"]})

        max_depth = 4  # 最多细分 2^4 = 16 份
        next_chunk_idx = max((c["idx"] for c in chunks), default=-1) + 1

        while retry_queue:
            item = retry_queue.pop(0)
            chunk = {k: v for k, v in item.items() if not k.startswith("_")}
            sub_idx: int = item.get("_sub_idx", 0)
            depth: int = item.get("_depth", 0)
            parent_idx: int = int(item.get("_parent_idx", chunk["idx"]))

            # 如果已细分过，生成子索引标签
            if depth > 0:
                chunk_idx = chunk["idx"]
                sub_label = f"{chunk_idx}.{item.get('_sub_idx', 0)}"
            else:
                chunk_idx = chunk["idx"]
                sub_label = str(chunk_idx)

            start = chunk["start"]
            end = chunk["end"]
            duration = chunk["duration"]

            # 提取 chunk 音频
            chunk_audio = self._extract_chunk_audio(waveform, sample_rate, start, end)

            # 保存临时音频文件
            chunk_audio_path = moss_raw_dir / f"chunk_{chunk_idx:03d}_raw.wav"
            self._save_wav(chunk_audio, sample_rate, str(chunk_audio_path))

            # 调用 MOSS CLI
            result = self._transcribe_chunk(str(chunk_audio_path))

            # 检查是否截断（需要细分重试）
            if result.get("_truncated") and depth < max_depth:
                dur = duration
                half = dur / 2.0
                if half >= 30:  # 每份至少 30s 才细分
                    logger.info(
                        "MossRawStage: chunk %s 截断，细分为 2 份（depth=%d, dur=%.1fs）",
                        sub_label,
                        depth,
                        dur,
                    )
                    left_idx = next_chunk_idx
                    next_chunk_idx += 1
                    right_idx = next_chunk_idx
                    next_chunk_idx += 1
                    retry_queue.append(
                        {
                            "start": start,
                            "end": start + half,
                            "duration": half,
                            "idx": left_idx,
                            "split_level": chunk.get("split_level", "unknown"),
                            "_parent_idx": parent_idx,
                            "_sub_idx": sub_idx + 1,
                            "_depth": depth + 1,
                        }
                    )
                    retry_queue.append(
                        {
                            "start": start + half,
                            "end": end,
                            "duration": dur - half,
                            "idx": right_idx,
                            "split_level": chunk.get("split_level", "unknown"),
                            "_parent_idx": parent_idx,
                            "_sub_idx": sub_idx + 2,
                            "_depth": depth + 1,
                        }
                    )
                    continue
                else:
                    logger.warning(
                        "MossRawStage: chunk %s 截断但时长过短（%.1fs），放弃细分",
                        sub_label,
                        dur,
                    )

            # 格式化 segments（speaker_id int → 同时保留 local_speaker str）
            raw_segments = result.get("segments", [])
            formatted_segments = self._format_segments(raw_segments)

            # 构建 enriched chunk
            # _prefill_tokens / _inference_time 供 materialize 重建 manifest chunk_stats
            enriched = {
                "idx": chunk_idx,
                "parent_chunk_idx": parent_idx,
                "sub_index": sub_idx if depth > 0 else None,
                "sub_depth": depth,
                "start": start,
                "end": end,
                "duration": duration,
                "split_level": chunk.get("split_level", "unknown"),
                "moss_segments": formatted_segments,
                "moss_error": result.get("error"),
                "raw_path": str(chunk_audio_path),
                "_sub_index": sub_idx if depth > 0 else None,
                "_depth": depth,
                "_prefill_tokens": result.get("_prefill_tokens", 0),
                "_inference_time": result.get("_inference_time", 0.0),
            }
            enriched_chunks.append(enriched)

            if result.get("error"):
                logger.warning(
                    "MossRawStage: chunk %s MOSS 失败: %s",
                    sub_label,
                    result["error"],
                )
            else:
                seg_count = len(formatted_segments)
                logger.info("MossRawStage: chunk %s -> %d segments", sub_label, seg_count)

        logger.info(
            "MossRawStage: %d chunks -> %d enriched chunks",
            len(chunks),
            len(enriched_chunks),
        )

        # 4. 回写 enriched chunks 到 session
        session.chunks = enriched_chunks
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
        """落盘 03_moss_raw/（从 session.chunks 派生）。

        产物：
        - chunk_XXX_moss_raw.json — per-chunk 原始输出（永不覆盖）
        - moss_raw_manifest.json — 清单（含 SHA-256）

        Args:
            session: SessionData（读 meeting_dir / chunks）
        """
        chunks = session.chunks
        if not chunks:
            return
        if session.meeting_dir is None:
            return  # 纯内存 session（N4）：无目录，跳过磁盘物化

        moss_raw_dir = session.meeting_dir / "03_moss_raw"
        moss_raw_dir.mkdir(parents=True, exist_ok=True)

        # 从 session.chunks 重建 chunk_stats / failed_chunks（对齐 run 时的统计语义）
        chunk_stats: list[dict[str, Any]] = []
        failed_chunks: list[int] = []
        for chunk in chunks:
            chunk_idx = chunk["idx"]
            base_name = f"chunk_{chunk_idx:03d}_moss_raw.json"
            moss_segments = chunk.get("moss_segments", [])
            seg_count = len(moss_segments)
            if chunk.get("moss_error"):
                moss_status = "failed"
                failed_chunks.append(chunk_idx)
            else:
                moss_status = "success" if seg_count > 0 else "empty"
            chunk_stats.append(
                {
                    "chunk_id": chunk_idx,
                    "parent_chunk_idx": chunk.get("parent_chunk_idx", chunk_idx),
                    "sub_index": chunk.get("sub_index"),
                    "start": round(chunk["start"], 3),
                    "end": round(chunk["end"], 3),
                    "duration": round(chunk["duration"], 3),
                    "moss_status": moss_status,
                    "file": base_name,
                    "segment_count": seg_count,
                    "prefill_tokens": chunk.get("_prefill_tokens", 0),
                    "inference_time_sec": round(chunk.get("_inference_time", 0.0), 2),
                }
            )

        # 落盘 per-chunk raw JSON（永不覆盖）
        for chunk in chunks:
            self._save_raw_json(
                moss_raw_dir,
                chunk["idx"],
                chunk.get("moss_segments", []),
                chunk["start"],
                chunk["end"],
                inference_time=chunk.get("_inference_time", 0.0),
            )

        # 生成 moss_raw_manifest.json（完整版，对齐 spec）
        self._save_manifest(
            moss_raw_dir,
            chunk_stats,
            failed_chunks,
            chunks,
        )

    @staticmethod
    def _extract_chunk_audio(waveform: np.ndarray, sample_rate: int, start: float, end: float) -> np.ndarray:
        """从完整波形中提取 chunk 音频。

        Args:
            waveform: 完整音频波形
            sample_rate: 采样率
            start: 起始时间（秒）
            end: 结束时间（秒）

        Returns:
            chunk 音频波形
        """
        start_sample = int(start * sample_rate)
        end_sample = int(end * sample_rate)
        return waveform[start_sample:end_sample]

    def _transcribe_chunk(self, audio_path: str) -> dict[str, Any]:
        """调用 MOSS CLI 转写单个 chunk。

        Args:
            audio_path: chunk 音频文件路径

        Returns:
            {"segments": [...], "error": str | None}
        """
        return self.moss_service.transcribe_single(audio_path)

    @staticmethod
    def _format_segments(raw_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """将 MOSS 原始输出格式化为下游消费格式。

        原始输出使用 speaker_id (int)，下游需要同时提供
        speaker_id (int) 和 local_speaker (str, 如 "S01")。

        Args:
            raw_segments: MOSS 原始 segments 列表

        Returns:
            格式化后的 segments 列表（含 speaker_id + local_speaker）
        """
        formatted: list[dict[str, Any]] = []
        for seg in raw_segments:
            spk_id = seg.get("speaker_id")
            try:
                local_speaker = f"S{int(spk_id):02d}" if spk_id is not None else None
            except (ValueError, TypeError):
                local_speaker = str(spk_id) if spk_id is not None else None

            t0_raw = get_start(seg)
            t1_raw = get_end(seg)
            formatted.append(
                {
                    "speaker_id": spk_id,
                    "local_speaker": local_speaker,
                    "start": round(t0_raw, 3),
                    "end": round(t1_raw, 3),
                    "text": seg.get("text", ""),
                    "confidence": seg.get("confidence", 1.0),
                }
            )
        return formatted

    @staticmethod
    def _save_wav(audio: np.ndarray, sample_rate: int, output_path: str) -> None:
        """保存 WAV 文件（使用 scipy 或手动构造）。

        Args:
            audio: 音频波形
            sample_rate: 采样率
            output_path: 输出路径
        """
        # 归一化到 16-bit PCM（保留原有 per-chunk peak normalization 语义，向量化实现）
        if audio is not None and len(audio) > 0:
            audio_arr = np.asarray(audio, dtype=np.float32)
            peak = float(np.max(np.abs(audio_arr)))
            normalized = audio_arr / peak * 0.95 if peak > 0 else audio_arr
            pcm = np.clip(normalized * 32767, -32768, 32767).astype(np.int16)
        else:
            pcm = np.array([], dtype=np.int16)

        try:
            from scipy.io import wavfile

            wavfile.write(output_path, sample_rate, pcm)
        except ImportError:
            # scipy 不可用时使用标准库写 PCM16 WAV，而不是静默跳过
            import wave

            with wave.open(output_path, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(pcm.tobytes())

    def _save_raw_json(
        self,
        moss_raw_dir: Path,
        chunk_idx: int,
        formatted_segments: list[dict[str, Any]],
        chunk_start: float = 0.0,
        chunk_end: float | None = None,
        inference_time: float = 0.0,
    ) -> None:
        """保存原始 JSON，永不覆盖。

        输出格式（对齐 spec）：
        {chunk_id, chunk_start, chunk_end, moss_model, moss_version, raw_output, moss_metadata}

        若文件已存在，追加时间戳后缀。

        Args:
            moss_raw_dir: 输出目录
            chunk_idx: chunk 序号
            formatted_segments: 已格式化的 segments（含 speaker_id + local_speaker）
            chunk_start: chunk 起始时间（秒）
            chunk_end: chunk 结束时间（秒）
            inference_time: MOSS 推理耗时（秒）
        """
        base_name = f"chunk_{chunk_idx:03d}_moss_raw.json"
        output_path = moss_raw_dir / base_name

        if output_path.exists():
            # 追加时间戳避免覆盖
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_path = moss_raw_dir / f"chunk_{chunk_idx:03d}_moss_raw_{timestamp}.json"
            logger.info("MossRawStage: 文件已存在，追加时间戳: %s", output_path.name)

        # 构建 wrapper 结构（对齐 spec）
        model_name = ""
        if hasattr(self.cfg, "get"):
            model_name = self.cfg.get("model_name", "")
        elif isinstance(self.cfg, dict):
            model_name = self.cfg.get("model_name", "")

        wrapper = {
            "chunk_id": chunk_idx,
            "chunk_start": round(chunk_start, 3),
            "chunk_end": round(chunk_end, 3) if chunk_end is not None else round(chunk_start + 300.0, 3),
            "moss_model": model_name,
            "moss_version": "0.9B",
            "raw_output": {
                "segments": formatted_segments,
            },
            "moss_metadata": {
                "inference_time": inference_time,
            },
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(wrapper, f, ensure_ascii=False, indent=2)

        logger.info("MossRawStage: saved %s", output_path.name)

    def _save_manifest(
        self,
        moss_raw_dir: Path,
        chunk_stats: list[dict[str, Any]],
        failed_chunks: list[int],
        enriched_chunks: list[dict[str, Any]],
    ) -> None:
        """生成 moss_raw_manifest.json（完整版，对齐 spec）。

        作为 pipeline 的事实源头，必须完整可追溯：
        - manifest_version / pipeline / stage / created_at 用于复现
        - audio_file 记录输入音频路径
        - chunks 列表记录每个 chunk 的状态、统计和 SHA-256 校验
        - entries 数组对应每个 chunk 的完整条目（含 checksum）
        - files 文件清单供下游定位
        - moss_config 配置快照供复现
        - stats 汇总统计
        - errors / warnings 记录问题

        Args:
            moss_raw_dir: 输出目录
            chunk_stats: 每个 chunk 的统计信息列表
            failed_chunks: 失败的 chunk ID 列表
            enriched_chunks: 已处理的 enriched chunks
        """
        manifest_path = moss_raw_dir / "moss_raw_manifest.json"

        # 计算汇总统计
        success_chunks = [s for s in chunk_stats if s["moss_status"] == "success"]
        empty_chunks = [s for s in chunk_stats if s["moss_status"] == "empty"]
        failed_chunks_list = [s for s in chunk_stats if s["moss_status"] == "failed"]
        total_duration = round(sum(s["duration"] for s in chunk_stats), 3)
        total_inference_time = round(sum(s["inference_time_sec"] for s in chunk_stats), 2)
        total_segments_found = sum(s["segment_count"] for s in chunk_stats)

        # 确定整体状态
        if failed_chunks_list:
            overall_status = "partial" if success_chunks else "failed"
        else:
            overall_status = "success"

        # 收集 errors / warnings
        errors: list[str] = []
        warnings: list[str] = []
        for s in chunk_stats:
            if s["moss_status"] == "failed":
                errors.append(f"chunk_{s['chunk_id']}: MOSS inference failed")
            if s["moss_status"] == "empty":
                warnings.append(f"chunk_{s['chunk_id']}: MOSS returned 0 segments")
            if s["segment_count"] == 0 and s["moss_status"] == "success":
                warnings.append(f"chunk_{s['chunk_id']}: success but 0 segments")

        # 构建 entries 数组（含 SHA-256 checksum）
        entries: list[dict[str, Any]] = []
        for s in chunk_stats:
            chunk_idx = s["chunk_id"]
            raw_path = moss_raw_dir / s["file"]
            checksum = ""
            if raw_path.exists():
                checksum = self._compute_sha256(str(raw_path))
            entries.append(
                {
                    "chunk_id": chunk_idx,
                    "parent_chunk_idx": s.get("parent_chunk_idx", chunk_idx),
                    "sub_index": s.get("sub_index"),
                    "file": s["file"],
                    "status": s["moss_status"],
                    "segment_count": s["segment_count"],
                    "sha256": checksum,
                }
            )

        # 构建 moss_config 快照
        moss_config_snapshot: dict[str, Any] = {}
        if self.cfg is not None:
            if isinstance(self.cfg, dict):
                moss_config_snapshot = {
                    "cli_path": self.cfg.get("cli_path", ""),
                    "model_path": self.cfg.get("model_path", ""),
                    "backend": self.cfg.get("backend", ""),
                    "device": self.cfg.get("device", 0),
                    "n_ctx": self.cfg.get("n_ctx", 32768),
                }
            else:
                moss_config_snapshot = {
                    "cli_path": getattr(self.cfg, "cli_path", ""),
                    "model_path": getattr(self.cfg, "model_path", ""),
                    "backend": getattr(self.cfg, "backend", ""),
                    "device": getattr(self.cfg, "device", 0),
                    "n_ctx": getattr(self.cfg, "n_ctx", 32768),
                }

        # 提取 audio_file 路径
        audio_file = ""
        for ec in enriched_chunks:
            rp = ec.get("raw_path", "")
            if rp:
                audio_file = rp
                break

        manifest = {
            "manifest_version": "1.0",
            "pipeline": "meeting_moss_v2",
            "stage": "moss_raw",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
            "audio_file": audio_file,
            "chunk_count": len(chunk_stats),
            "total_segments_expected": total_segments_found,
            "total_segments_found": total_segments_found,
            "status": overall_status,
            "moss_config": moss_config_snapshot,
            "entries": entries,
            "chunks": chunk_stats,
            "files": [s["file"] for s in chunk_stats],
            "errors": errors,
            "warnings": warnings,
            "stats": {
                "total_chunks": len(chunk_stats),
                "logical_chunk_count": len({s.get("parent_chunk_idx", s["chunk_id"]) for s in chunk_stats}),
                "success_chunks": len(success_chunks),
                "empty_chunks": len(empty_chunks),
                "failed_chunks": len(failed_chunks_list),
                "total_segments": total_segments_found,
                "total_duration": total_duration,
                "total_inference_time_sec": total_inference_time,
                "failed_chunk_ids": [s["chunk_id"] for s in failed_chunks_list],
            },
        }

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        logger.info(
            "MossRawStage: manifest saved (%d chunks, %d success, %d empty, %d failed, status=%s)",
            len(chunk_stats),
            len(success_chunks),
            len(empty_chunks),
            len(failed_chunks_list),
            overall_status,
        )

    @staticmethod
    def _compute_sha256(file_path: str) -> str:
        """计算文件的 SHA-256 哈希。

        Args:
            file_path: 文件路径

        Returns:
            十六进制哈希字符串
        """
        import hashlib

        h = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for block in iter(lambda: f.read(65536), b""):
                    h.update(block)
            return h.hexdigest()
        except OSError:
            logger.warning("无法计算文件 SHA-256: %s", file_path)
            return ""
