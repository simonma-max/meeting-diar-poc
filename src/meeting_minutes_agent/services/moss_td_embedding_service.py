"""MOSS-TD 声纹嵌入服务抽象层。

支持 campplus / redimnet2 / eres2net 三种嵌入模型，通过工厂函数路由。
与现有 EmbeddingService（SpeakerId 管线用）正交，不互相依赖。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from meeting_minutes_agent.config import (
        CampplusEmbeddingConfig,
        Redimnet2EmbeddingConfig,
    )

logger = logging.getLogger(__name__)


# Lazy import to avoid circular dependency
def __getattr__(name: str):
    if name == "Eres2netTDService":
        from meeting_minutes_agent.services.eres2net_embedding_service import Eres2netTDService

        return Eres2netTDService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class TDEmbeddingService(ABC):
    """MOSS-TD 声纹嵌入服务抽象基类。

    Args:
        name: 服务名称 "campplus" | "redimnet2"
    """

    name: str

    @abstractmethod
    def extract(self, audio: np.ndarray) -> np.ndarray:
        """从音频片段提取声纹嵌入。

        Args:
            audio: 音频波形 (N,) float32，16kHz

        Returns:
            嵌入向量 (D,) float32，已 L2 归一化
        """

    @abstractmethod
    def batch_extract(self, audio_segments: list[np.ndarray]) -> list[np.ndarray]:
        """批量提取声纹嵌入。

        Args:
            audio_segments: 音频片段列表

        Returns:
            嵌入向量列表
        """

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


class CampplusTDService(TDEmbeddingService):
    """CAM++ 声纹嵌入实现（ONNX Runtime）。

    使用本地 ONNX 模型文件，不依赖 ModelScope pipeline API。
    输入：16kHz 单声道 float32 音频
    输出：192 维 L2 归一化 embedding

    内部流程：
        1. 音频预处理 → 6 秒
        2. STFT → 功率谱 → mel filterbank → log-mel features
        3. ONNX 推理 → embedding (192,)
        4. L2 归一化
    """

    name = "campplus"
    _EXPECTED_LEN = 96000  # 6 秒 @ 16kHz
    _SAMPLE_RATE = 16000
    _N_MELS = 80

    def __init__(self, config: CampplusEmbeddingConfig) -> None:
        self.cfg = config
        self._initialized = False
        self._session: object | None = None
        self._input_name: str = ""
        logger.info(
            "CampplusTDService init: model_path=%s",
            config.model_path,
        )

    def initialize(self) -> None:
        """懒加载 ONNX 模型。"""
        if self._initialized:
            return
        self._load_campplus()
        self._initialized = True

    def _load_campplus(self) -> None:
        """加载 CAM++ ONNX 模型。"""
        import onnxruntime_ggml as ort

        model_path = self.cfg.model_path
        if model_path is None:
            raise ValueError(
                "CampplusTDService: model_path must be specified for ONNX model. "
                "Please set embedding.campplus.model_path in config.yaml."
            )

        logger.info("CampplusTDService: loading ONNX from %s", model_path)
        # ggml provider（GPU 加速）→ CPU fallback
        self._session = ort.InferenceSession(model_path, providers=["ggml", "CPUExecutionProvider"])  # type: ignore[assignment]
        self._input_name = self._session.get_inputs()[0].name  # type: ignore[union-attr]
        output_shapes = [list(o.shape) for o in self._session.get_outputs()]  # type: ignore[union-attr]
        logger.info(
            "CampplusTDService: ONNX model loaded, input=%r output_shapes=%s (expected embedding dim=192)",
            self._input_name,
            output_shapes,
        )

    def _audio_to_logmel(self, audio: np.ndarray) -> np.ndarray:
        """将原始音频转换为 log-mel filterbank features。

        Args:
            audio: 输入音频 (N,) float32，16kHz

        Returns:
            log-mel features (80, T) float32
        """
        import librosa

        logmel = librosa.feature.melspectrogram(
            y=audio,
            sr=self._SAMPLE_RATE,
            n_fft=1024,
            hop_length=200,
            n_mels=self._N_MELS,
            fmin=0.0,
            fmax=self._SAMPLE_RATE / 2.0,
            power=2.0,
        )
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
        return [self.extract(seg) for seg in audio_segments]


class Redimnet2TDService(TDEmbeddingService):
    """ReDimNet2 B6 ONNX 声纹嵌入实现。"""

    name = "redimnet2"
    _EXPECTED_LEN = 96000  # 6 秒 @ 16kHz

    def __init__(self, config: Redimnet2EmbeddingConfig) -> None:
        self.cfg = config
        self._initialized = False
        self._session: object | None = None
        self._input_name: str = ""
        logger.info(
            "Redimnet2TDService init: model_path=%s",
            config.model_path,
        )

    def initialize(self) -> None:
        """懒加载 ONNX 模型。"""
        if self._initialized:
            return
        self._load_onnx()
        self._initialized = True

    def _load_onnx(self) -> None:
        import onnxruntime_ggml as ort

        model_path = self.cfg.model_path
        if model_path is None:
            raise ValueError("Redimnet2TDService: model_path must be specified for ONNX model")

        logger.info("Redimnet2TDService: loading ONNX from %s", model_path)
        # ggml provider（GPU 加速）→ CPU fallback
        self._session = ort.InferenceSession(model_path, providers=["ggml", "CPUExecutionProvider"])  # type: ignore[assignment]
        self._input_name = self._session.get_inputs()[0].name
        output_shapes = [list(o.shape) for o in self._session.get_outputs()]
        logger.info(
            "Redimnet2TDService: ONNX model loaded, input=%r output_shapes=%s (expected embedding dim=192)",
            self._input_name,
            output_shapes,
        )

    def _prepare_audio(self, audio: np.ndarray) -> np.ndarray:
        """预处理音频：对齐到 6 秒（96000 样本 @ 16kHz）。"""
        if len(audio) < self._EXPECTED_LEN:
            repeat = int(np.ceil(self._EXPECTED_LEN / len(audio)))
            audio = np.tile(audio, repeat)[: self._EXPECTED_LEN]
        elif len(audio) > self._EXPECTED_LEN:
            start = (len(audio) - self._EXPECTED_LEN) // 2
            audio = audio[start : start + self._EXPECTED_LEN]
        return audio

    def extract(self, audio: np.ndarray) -> np.ndarray:
        self.initialize()
        if self._session is None:
            raise RuntimeError("ONNX session not initialized")

        audio = self._prepare_audio(audio)
        audio_input = audio.reshape(1, -1).astype(np.float32)
        emb = self._session.run(None, {self._input_name: audio_input})[0]  # type: ignore[union-attr]

        emb = emb.flatten().astype(np.float32)
        return self.normalize(emb)

    def batch_extract(self, audio_segments: list[np.ndarray]) -> list[np.ndarray]:
        return [self.extract(seg) for seg in audio_segments]


def get_td_embedding_service(config: object) -> TDEmbeddingService:
    """工厂函数：按 config.embedding.service 路由到具体实现。

    Args:
        config: AppConfig（取 config.embedding 子配置）或 EmbeddingConfig 直接传入

    Returns:
        嵌入服务实例

    Raises:
        ValueError: 未知的 service 类型
    """
    from meeting_minutes_agent.config import (
        CampplusEmbeddingConfig,
        Eres2netEmbeddingConfig,
        Redimnet2EmbeddingConfig,
    )
    from meeting_minutes_agent.services.eres2net_embedding_service import (
        Eres2netTDService,
    )

    # 兼容两种传入方式：
    # 1. config 是 AppConfig → 取 config.embedding
    # 2. config 已经是 EmbeddingConfig → 直接使用
    if hasattr(config, "embedding") and not hasattr(config, "service"):
        emb_cfg = config.embedding  # type: ignore[union-attr]
    else:
        emb_cfg = config
    service_name = emb_cfg.service  # type: ignore[union-attr]
    logger.info(
        "get_td_embedding_service: dispatching service=%s (model_name=%s)",
        service_name,
        getattr(emb_cfg, "model_name", "?"),
    )
    if service_name == "campplus":
        sub_cfg = CampplusEmbeddingConfig(**emb_cfg.campplus.model_dump())  # type: ignore[union-attr]
        logger.info(
            "get_td_embedding_service: routed -> CampplusTDService model_path=%s (exists=%s)",
            sub_cfg.model_path,
            Path(sub_cfg.model_path).exists() if sub_cfg.model_path else False,
        )
        return CampplusTDService(sub_cfg)
    elif service_name == "redimnet2":
        sub_cfg = Redimnet2EmbeddingConfig(**emb_cfg.redimnet2.model_dump())  # type: ignore[union-attr]
        logger.info(
            "get_td_embedding_service: routed -> Redimnet2TDService model_path=%s (exists=%s)",
            sub_cfg.model_path,
            Path(sub_cfg.model_path).exists() if sub_cfg.model_path else False,
        )
        return Redimnet2TDService(sub_cfg)
    elif service_name == "eres2net":
        sub_cfg = Eres2netEmbeddingConfig(**emb_cfg.eres2net.model_dump())  # type: ignore[union-attr]
        logger.info(
            "get_td_embedding_service: routed -> Eres2netTDService model_path=%s (exists=%s)",
            sub_cfg.model_path,
            Path(sub_cfg.model_path).exists() if sub_cfg.model_path else False,
        )
        # Eres2netTDService 尚未继承 TDEmbeddingService（独立实现），此处按工厂契约返回
        return Eres2netTDService(sub_cfg)  # type: ignore[return-value]
    else:
        raise ValueError(f"未知的嵌入服务类型: {service_name}")
