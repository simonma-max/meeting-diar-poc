"""
Stage 0: 降噪（旁路对比）

设计要点：
- 使用 audiosronnx + MossFormerGAN-SE-16K ONNX 模型做降噪
- A/B 对比：能量比 + 谱平坦度，决定是否使用降噪结果
- 降噪失败时 fallback 到原始音频（可配置）
- 模型懒加载：首次调用时加载，缓存复用
"""

from __future__ import annotations

import logging
import tempfile
from typing import ClassVar

import numpy as np
import soundfile as sf

from meeting_minutes_agent.config import DenoiseConfig
from meeting_minutes_agent.orchestration.stage_io import StageIO
from meeting_minutes_agent.schemas import AudioInput
from meeting_minutes_agent.utils.audio_features import spectral_flatness

logger = logging.getLogger(__name__)

# 全局缓存：避免每次 run() 都重新加载模型
_model_cache: dict[str, object] = {}


class DenoiseStage:
    """Stage 0 降噪：旁路对比"""

    io: ClassVar[StageIO] = StageIO(
        depends_on=(),
        output_fields=("audio_path",),
        required_output_fields=(),
    )

    def __init__(self, config: DenoiseConfig):
        self.cfg = config
        self._model: object | None = None
        self._last_ab_chose_original: bool = False  # 标记 A/B 是否选择了原始音频
        logger.info(
            "Stage0 init: enabled=%s, ab_test=%s, fallback=%s",
            config.enabled,
            config.ab_test_enabled,
            config.fallback_to_original,
        )

    # ----------------------------------------------------------
    # 公开接口
    # ----------------------------------------------------------
    def run(self, audio: AudioInput) -> AudioInput:
        """
        对音频做降噪处理并返回最佳音频。

        Args:
            audio: 原始 AudioInput

        Returns:
            降噪后或原始 AudioInput（取决于 A/B 对比结果）
        """
        # 重置标记
        self._last_ab_chose_original = False

        # 1. 未启用：直接返回原始音频
        if not self.cfg.enabled:
            logger.info("Stage0: disabled, returning original audio")
            self._last_ab_chose_original = True
            return audio

        # 3. 加载模型（懒加载 + 全局缓存）
        dn = self._load_model()

        # 4. 写原始音频到临时文件（audiosronnx 需要文件路径）
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            original_path = tmp.name
            sf.write(original_path, audio.waveform, audio.sample_rate)

        try:
            # 5. 执行降噪
            clean_audio, out_rate = self._denoise(dn, original_path)

            # 6. A/B 对比
            final_waveform, final_sr, used_denoised = self._ab_compare(
                audio.waveform,
                audio.sample_rate,
                clean_audio,
                out_rate,
            )

            # 标记 A/B 是否选择了原始音频
            if not used_denoised:
                self._last_ab_chose_original = True

            # 7. 写最终音频到临时文件
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                output_path = tmp.name
                sf.write(output_path, final_waveform, final_sr)

            logger.info(
                "Stage0: %s audio, duration=%.2fs, sr=%d, samples=%d",
                "denoised" if used_denoised else "original",
                len(final_waveform) / final_sr,
                final_sr,
                len(final_waveform),
            )

            return AudioInput(
                path=output_path,
                waveform=final_waveform,
                sample_rate=final_sr,
                duration=len(final_waveform) / final_sr,
            )

        except Exception as e:
            logger.error("Stage0: denoise failed: %s", e, exc_info=True)
            if self.cfg.fallback_to_original:
                logger.info("Stage0: falling back to original audio")
                self._last_ab_chose_original = True
                return audio
            raise

    # ----------------------------------------------------------
    # 内部方法
    # ----------------------------------------------------------
    def _load_model(self) -> object:
        """
        懒加载降噪模型。

        Returns:
            audiosronnx denoise 对象
        """
        if self._model is not None:
            return self._model

        try:
            from audiosronnx import load_denoise

            logger.info("Loading denoise model: mossformergan")
            self._model = load_denoise(
                "mossformergan",
                providers=["CPUExecutionProvider"],
            )
            logger.info("Denoise model loaded successfully")
        except ImportError:
            raise RuntimeError("audiosronnx not installed. Install with: uv add audiosronnx")
        except Exception as e:
            raise RuntimeError(f"Failed to load denoise model: {e}") from e

        return self._model

    def _denoise(
        self,
        model: object,
        input_path: str,
    ) -> tuple[np.ndarray, int]:
        """
        调用降噪模型。

        Args:
            model: 降噪模型对象
            input_path: 输入音频路径

        Returns:
            (clean_audio, output_sample_rate)
        """
        clean_audio, out_rate = model.denoise(input_path)  # type: ignore[union-attr]
        return clean_audio, out_rate

    def _ab_compare(
        self,
        original: np.ndarray,
        orig_sr: int,
        denoised: np.ndarray,
        denoised_sr: int,
    ) -> tuple[np.ndarray, int, bool]:
        """
        A/B 对比：决定使用原始音频还是降噪音频。

        三级决策规则：
        1. 原始谱平坦度 <= 0.3 → 音频已干净，跳过降噪（返回原始）
        2. 能量比 < 0.5 AND 谱平坦度增加 → 降噪有害，回退原始
        3. 能量比 < 0.3 → 过度降噪，回退原始
        4. 其他 → 使用降噪

        Args:
            original: 原始波形
            orig_sr: 原始采样率
            denoised: 降噪波形
            denoised_sr: 降噪采样率

        Returns:
            (final_waveform, final_sr, used_denoised)
        """
        if not self.cfg.ab_test_enabled:
            logger.info("Stage0: A/B test disabled, using denoised audio")
            return denoised, denoised_sr, True

        # 确保采样率一致（先展平为 1-D，避免 librosa.resample 收到 2-D 输入）
        if orig_sr != denoised_sr:
            import librosa

            denoised = np.asarray(denoised).flatten()
            denoised = librosa.resample(
                denoised,
                orig_sr=denoised_sr,
                target_sr=orig_sr,
            )

        # 计算能量比
        orig_energy = np.mean(original**2)
        denoised_energy = np.mean(denoised**2)

        if orig_energy < 1e-10:
            logger.warning("Stage0: original audio energy near zero")
            return denoised, orig_sr, True

        energy_ratio = denoised_energy / orig_energy

        # 计算谱平坦度
        orig_flatness = spectral_flatness(original, orig_sr)
        denoised_flatness = spectral_flatness(denoised, orig_sr)

        logger.info(
            "Stage0: A/B compare — energy_ratio=%.3f, orig_flatness=%.4f, denoised_flatness=%.4f",
            energy_ratio,
            orig_flatness,
            denoised_flatness,
        )

        # 规则 1：原始音频已干净（谱平坦度低）→ 跳过降噪
        if orig_flatness <= 0.3:
            logger.info(
                "Stage0: A/B chose original (orig_flatness=%.4f <= 0.3, audio already clean)",
                orig_flatness,
            )
            return original, orig_sr, False

        # 规则 2：能量下降 > 50% AND 谱平坦度增加 → 降噪有害
        if energy_ratio < 0.5 and denoised_flatness > orig_flatness:
            logger.info(
                "Stage0: A/B chose original (energy_ratio=%.3f < 0.5 and flatness increased)",
                energy_ratio,
            )
            return original, orig_sr, False

        # 规则 3：能量比 < 0.3 → 过度降噪
        if energy_ratio < 0.3:
            logger.info(
                "Stage0: A/B chose original (energy_ratio=%.3f < 0.3, over-denoised)",
                energy_ratio,
            )
            return original, orig_sr, False

        logger.info("Stage0: A/B chose denoised audio")
        return denoised, orig_sr, True
