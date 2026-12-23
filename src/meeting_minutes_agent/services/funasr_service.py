"""FunASR raw 转写服务 —— 替换 stage 5 moss_raw 的 provider。

与 MOSSService.transcribe_single 同契约：输入一个 chunk wav，返回
{"segments": [{"start": sec, "end": sec, "speaker_id": int, "text": str}], "error": ...}

使用 FunASR AutoModel 默认 diarization 路径（ASR + VAD + PUNC + speaker model），
sentence_info 的 spk 映射为 1-based speaker_id，下游 _format_segments 会生成 S01/S02...。
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class FunASRService:
    def __init__(self, cfg: Any):
        self.cfg = cfg
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from funasr import AutoModel

        def path(v: str) -> str:
            return str(Path(v).resolve())

        logger.info(
            "FunASRService init: asr=%s vad=%s punc=%s spk=%s device=%s ncpu=%s",
            self.cfg.funasr_asr_model,
            self.cfg.funasr_vad_model,
            self.cfg.funasr_punc_model,
            self.cfg.funasr_spk_model,
            self.cfg.funasr_device,
            self.cfg.funasr_ncpu,
        )
        self._model = AutoModel(
            model=path(self.cfg.funasr_asr_model),
            vad_model=path(self.cfg.funasr_vad_model),
            punc_model=path(self.cfg.funasr_punc_model),
            spk_model=path(self.cfg.funasr_spk_model),
            device=self.cfg.funasr_device,
            ncpu=self.cfg.funasr_ncpu,
            hub="ms",
            disable_update=True,
        )

    def transcribe_single(self, audio_path: str | Path) -> dict[str, Any]:
        self._load()
        t0 = time.time()
        try:
            result = self._model.generate(input=str(audio_path))
        except Exception as e:  # keep per-chunk failure isolated like MOSSService
            logger.error("FunASR raw failed for %s: %s", audio_path, e, exc_info=True)
            return {
                "segments": [],
                "error": f"FunASR exception: {e}",
                "_inference_time": round(time.time() - t0, 2),
            }

        r0 = result[0] if result else {}
        sentences = r0.get("sentence_info") or []
        segments: list[dict[str, Any]] = []
        for s in sentences:
            start_ms, end_ms = s.get("start"), s.get("end")
            if start_ms is None or end_ms is None or end_ms <= start_ms:
                continue
            spk = s.get("spk")
            try:
                speaker_id = int(spk) + 1 if spk is not None else None
            except (TypeError, ValueError):
                speaker_id = None
            segments.append(
                {
                    "start": round(float(start_ms) / 1000.0, 3),
                    "end": round(float(end_ms) / 1000.0, 3),
                    "speaker_id": speaker_id,
                    "text": s.get("text", ""),
                    "confidence": 1.0,
                }
            )
        return {
            "segments": segments,
            "error": None,
            "_inference_time": round(time.time() - t0, 2),
            "_prefill_tokens": 0,
            "_truncated": False,
        }
