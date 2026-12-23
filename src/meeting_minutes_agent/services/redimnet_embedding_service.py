"""ReDimNet2 B6 ONNX 声纹提取服务

使用 ReDimNet2 B6 ONNX 模型从音频片段提取 192 维 L2 归一化声纹 embedding。

- 模型：ReDimNet2-B6-ONNX-FP32（~48.9 MB）
- 运行时：onnxruntime-ggml（GPU 加速，fallback CPU）
- 输入：16kHz 单声道 float32，固定 6 秒（不足重复填充，超出居中截取）
- 输出：192 维 L2 归一化 float32 向量

与旧 CAM++ EmbeddingService 完全独立，避免 PyTorch vs ONNX 依赖混淆。
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

# ================================================================
# 常量
# ================================================================

EMBEDDING_DIM = 192  # ReDimNet2 输出维度
EXPECTED_LEN = 96000  # 6 秒 @ 16kHz


class ReDimNet2EmbeddingService:
    """ReDimNet2 B6 ONNX 声纹提取服务。

    使用 onnxruntime-ggml 插件，优先走 GPU（Vulkan），fallback CPU。
    """

    def __init__(self, model_path: str) -> None:
        """
        Args:
            model_path: ONNX 模型文件路径
        """
        self.model_path = model_path
        self.session: object | None = None
        self.input_name: str = ""
        self.expected_len = EXPECTED_LEN
        self._load_model()

    def _load_model(self) -> None:
        """加载 ONNX 模型（ggml provider，GPU 加速）。"""
        import onnxruntime_ggml as ort

        # onnxruntime-ggml 插件：优先使用 ggml provider（GPU 加速），
        # fallback 到 CPU。ggml 会自动选择最强 GPU（如 Vulkan0）。
        logger.info("ReDimNet2: loading ONNX model from %s", self.model_path)
        self.session = ort.InferenceSession(
            self.model_path,
            providers=["ggml", "CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        logger.info(
            "ReDimNet2: model loaded, input=%r, expected_len=%d",
            self.input_name,
            self.expected_len,
        )

    def extract(self, waveform: np.ndarray) -> np.ndarray:
        """提取声纹 embedding。

        对齐到 96000 样本（6 秒 @ 16kHz）：
        - 不足 6 秒：重复填充
        - 超出 6 秒：居中截取

        Args:
            waveform: 16kHz 单声道 float32 音频

        Returns:
            192 维 L2 归一化声纹 embedding
        """
        if self.session is None:
            raise RuntimeError("ONNX session not initialized")

        # 1. 对齐到 96000 样本（6 秒）
        if len(waveform) < self.expected_len:
            # 不足则重复填充
            repeat = int(np.ceil(self.expected_len / len(waveform)))
            waveform = np.tile(waveform, repeat)[: self.expected_len]
            logger.debug("ReDimNet2: short segment padded to %d samples", self.expected_len)
        elif len(waveform) > self.expected_len:
            # 超出则居中截取
            start = (len(waveform) - self.expected_len) // 2
            waveform = waveform[start : start + self.expected_len]

        # 2. ONNX 推理
        audio = waveform.reshape(1, -1).astype(np.float32)
        emb = self.session.run(None, {self.input_name: audio})[0]  # type: ignore[union-attr]

        # 3. L2 归一化
        emb = emb.flatten()
        emb = emb / (np.linalg.norm(emb) + 1e-8)

        return emb

    @staticmethod
    def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
        """计算两个 embedding 的余弦距离。

        Args:
            a: embedding 向量 1（已归一化）
            b: embedding 向量 2（已归一化）

        Returns:
            余弦距离 [0, 2]，0 = 完全相同，2 = 完全相反
        """
        a_norm = a / (np.linalg.norm(a) + 1e-8)
        b_norm = b / (np.linalg.norm(b) + 1e-8)
        sim = np.dot(a_norm, b_norm)
        sim = np.clip(sim, -1.0, 1.0)
        return float(1.0 - sim)
