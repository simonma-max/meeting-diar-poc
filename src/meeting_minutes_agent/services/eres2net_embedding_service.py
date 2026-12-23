"""ERes2Net 声纹嵌入服务（3D-Speaker）。

ERes2Net 对远场/短语音的区分度优于 CAM++，
特别适合会议场景的说话人识别。

模型来源：
    https://modelscope.cn/models/iic/speech_eres2net_base_sv_zh-cn_3dspeaker_16k

输出维度：192 维（与 CAM++ 一致，下游无需修改）

输入处理：
    原始音频 (N,) → log-mel filterbank (80, T) → ONNX 模型 → embedding (192,)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from meeting_minutes_agent.config import Eres2netEmbeddingConfig

logger = logging.getLogger(__name__)


class Eres2netTDService:
    """ERes2Net 声纹嵌入实现（ONNX Runtime）。

    使用本地 ONNX 模型文件，不依赖 FunASR 框架。
    输入：16kHz 单声道 float32 音频
    输出：192 维 L2 归一化 embedding

    内部流程：
        1. 音频预处理 → 6 秒
        2. STFT → 功率谱 → mel filterbank → log-mel features
        3. ONNX 推理 → embedding (192,)
        4. L2 归一化
    """

    name = "eres2net"
    _EXPECTED_LEN = 96000  # 6 秒 @ 16kHz
    _SAMPLE_RATE = 16000
    _N_MELS = 80

    def __init__(self, config: Eres2netEmbeddingConfig) -> None:
        self.cfg = config
        self._initialized = False
        self._session: object | None = None
        self._input_name: str = ""
        self._mel_filters: np.ndarray | None = None

    def initialize(self) -> None:
        """懒加载 ONNX 模型。"""
        if self._initialized:
            return
        self._load_onnx()
        self._initialized = True

    def _load_onnx(self) -> None:
        """加载 ERes2Net ONNX 模型。"""
        import onnxruntime_ggml as ort

        model_path = self.cfg.model_path
        if model_path is None:
            raise ValueError(
                "Eres2netTDService: model_path must be specified for ONNX model. "
                "Please set embedding.eres2net.model_path in config.yaml."
            )

        logger.info("Eres2netTDService: loading ONNX from %s", model_path)
        # ggml provider（GPU 加速）→ CPU fallback
        self._session = ort.InferenceSession(  # type: ignore[assignment]
            model_path, providers=["ggml", "CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name  # type: ignore[union-attr]
        output_shapes = [list(o.shape) for o in self._session.get_outputs()]  # type: ignore[union-attr]
        logger.info(
            "Eres2netTDService: ONNX model loaded, input=%r output_shapes=%s (expected embedding dim=512)",
            self._input_name,
            output_shapes,
        )

    def _audio_to_logmel(self, audio: np.ndarray) -> np.ndarray:
        """将原始音频转换为 log-mel filterbank features。

        使用 librosa 构建 mel filterbank，确保正确性。

        Args:
            audio: 输入音频 (N,) float32，16kHz

        Returns:
            log-mel features (80, T) float32
        """
        import librosa

        # librosa 默认 sr=22050, hop_length=512, n_fft=2048
        # 我们需要 sr=16000, hop_length=200, n_fft=1024
        logmel = librosa.feature.melspectrogram(
            y=audio,
            sr=self._SAMPLE_RATE,
            n_fft=1024,
            hop_length=200,
            n_mels=self._N_MELS,
            fmin=0.0,
            fmax=self._SAMPLE_RATE / 2.0,
            power=2.0,  # 功率谱
        )
        # 功率谱 → log10
        logmel = np.log10(np.maximum(logmel, 1e-10))
        return logmel.astype(np.float32)

    def _prepare_audio(self, audio: np.ndarray) -> np.ndarray:
        """预处理音频：对齐到 6 秒（96000 样本 @ 16kHz）。

        Args:
            audio: 输入音频 (N,) float32

        Returns:
            对齐后的音频 (96000,) float32
        """
        if len(audio) < self._EXPECTED_LEN:
            repeat = int(np.ceil(self._EXPECTED_LEN / len(audio)))
            audio = np.tile(audio, repeat)[: self._EXPECTED_LEN]
        elif len(audio) > self._EXPECTED_LEN:
            start = (len(audio) - self._EXPECTED_LEN) // 2
            audio = audio[start : start + self._EXPECTED_LEN]
        return audio

    def extract(self, audio: np.ndarray) -> np.ndarray:
        """从音频片段提取声纹嵌入。

        Args:
            audio: 音频波形 (N,) float32，16kHz

        Returns:
            嵌入向量 (192,) float32，已 L2 归一化
        """
        self.initialize()
        if self._session is None:
            raise RuntimeError("ONNX session not initialized")

        audio = self._prepare_audio(audio)
        # 转换为 log-mel filterbank features (80, T)
        logmel = self._audio_to_logmel(audio)
        # ONNX 模型期望 (batch, seq_len, feature_dim) = (1, T, 80)
        audio_input = logmel.T.astype(np.float32)  # (T, 80)
        audio_input = audio_input.reshape(1, *audio_input.shape)  # (1, T, 80)
        emb = self._session.run(None, {self._input_name: audio_input})[0]  # type: ignore[union-attr]

        emb = emb.flatten().astype(np.float32)
        return self.normalize(emb)

    def batch_extract(self, audio_segments: list[np.ndarray]) -> list[np.ndarray]:
        """批量提取声纹嵌入。

        Args:
            audio_segments: 音频片段列表

        Returns:
            嵌入向量列表
        """
        return [self.extract(seg) for seg in audio_segments]

    @staticmethod
    def normalize(emb: np.ndarray) -> np.ndarray:
        """L2 归一化。

        Args:
            emb: 原始嵌入向量

        Returns:
            L2 归一化后的向量
        """
        norm = np.linalg.norm(emb, ord=2)
        if norm < 1e-8:
            return emb
        return emb / norm
