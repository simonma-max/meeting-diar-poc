"""Qwen3 ASR 服务封装（llama.cpp server）"""

from __future__ import annotations

import io
import json
import logging
import uuid

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


class ASRService:
    """Qwen3 ASR 封装（通过 llama.cpp server API）"""

    def __init__(
        self,
        base_url: str = "http://localhost:18081",
        model_name: str = "qwen3-asr-1.7b",
        language: str | None = None,
        hotwords: list[str] | None = None,
    ):
        """
        Args:
            base_url: llama.cpp server 地址
            model_name: ASR 模型名（需与服务端加载的模型一致）
            language: 语言代码，None=自动检测
            hotwords: 热词列表
        """
        self._base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._language = language
        self._hotwords = hotwords or []
        logger.info(
            "ASRService init: url=%s, model=%s, language=%s",
            base_url,
            model_name,
            language,
        )

    def transcribe(
        self,
        chunk: np.ndarray,
        sample_rate: int = 16000,
    ) -> tuple[str, str | None, float | None]:
        """
        对音频片段做 ASR 识别。

        流程：
        1. 将 numpy 波形写入临时 wav 字节流
        2. POST multipart/form-data 到 llama.cpp server
        3. 解析 JSON 响应

        Args:
            chunk: 音频片段 (float32, [-1, 1])
            sample_rate: 采样率（应 >= 16000）

        Returns:
            (text, language, confidence)
        """
        # 1. 写入临时 wav 到内存
        wav_buf = io.BytesIO()
        sf.write(wav_buf, chunk, sample_rate, format="WAV", subtype="PCM_16")
        wav_bytes = wav_buf.getvalue()
        wav_buf.close()

        # 2. 构造 multipart/form-data 请求
        boundary = uuid.uuid4().hex
        parts = []

        # file 字段
        parts.append(f"--{boundary}\r\n".encode())
        parts.append(b'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n')
        parts.append(b"Content-Type: audio/wav\r\n\r\n")
        parts.append(wav_bytes)
        parts.append(b"\r\n")

        # model 字段
        parts.append(f"--{boundary}\r\n".encode())
        parts.append(b'Content-Disposition: form-data; name="model"\r\n\r\n')
        parts.append(self._model_name.encode())
        parts.append(b"\r\n")

        # response_format 字段
        parts.append(f"--{boundary}\r\n".encode())
        parts.append(b'Content-Disposition: form-data; name="response_format"\r\n\r\n')
        parts.append(b"json\r\n")
        parts.append(f"--{boundary}--\r\n".encode())

        body = b"".join(parts)

        # 3. HTTP POST
        import urllib.request

        req = urllib.request.Request(
            f"{self._base_url}/v1/audio/transcriptions",
            data=body,
            method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )

        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                status = resp.status
                raw = resp.read().decode("utf-8", errors="replace")
        except Exception as e:
            logger.error(
                "ASR transcribe failed: %s (url=%s, model=%s)",
                e,
                self._base_url,
                self._model_name,
            )
            return ("[ASR请求失败]", None, None)

        if status != 200:
            logger.error(
                "ASR transcribe HTTP %d: %s",
                status,
                raw[:500],
            )
            return ("[ASR请求失败]", None, None)

        # 4. 解析 JSON 响应
        try:
            result = json.loads(raw)
            raw_text = result.get("text", "")

            # ASR 返回格式: "language Chinese<asr_text>实际识别文本"
            # 需要提取 <asr_text> 之后的内容
            text = raw_text
            lang = result.get("language", None)
            conf = result.get("confidence", None)

            marker = "<asr_text>"
            if marker in raw_text:
                text = raw_text.split(marker, 1)[1]
                logger.debug(
                    "ASR transcribe: raw_text=%s, extracted=%s",
                    raw_text[:80],
                    text[:50],
                )
            else:
                logger.debug(
                    "ASR transcribe: text=%s, lang=%s, conf=%s",
                    raw_text[:50],
                    lang,
                    conf,
                )

            return (text, lang, conf)

        except json.JSONDecodeError as e:
            logger.error("ASR JSON parse error: %s, raw=%s", e, raw[:200])
            return ("[ASR响应解析失败]", None, None)
