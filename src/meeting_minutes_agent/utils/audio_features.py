"""音频特征提取纯函数"""

import numpy as np
from scipy.signal import stft


def spectral_flatness(
    waveform: np.ndarray,
    sample_rate: int,
    frame_size: int = 1024,
    hop_size: int = 256,
) -> float:
    """
    计算谱平坦度（Spectral Flatness Measure, SFM）。

    定义：几何均值 / 算术均值，取值 [0, 1]
    - 接近 1：噪声（频谱平坦）
    - 接近 0：语音（有谐波峰）

    Args:
        waveform: 单声道 float32 波形，[-1, 1]
        sample_rate: 采样率
        frame_size: STFT 帧长
        hop_size: STFT 帧移

    Returns:
        平均谱平坦度
    """
    if waveform is None or len(waveform) < frame_size:
        return 1.0  # 数据不足，视为噪声

    # 确保单声道
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    # STFT
    _, _, Zxx = stft(
        waveform,
        fs=sample_rate,
        nperseg=frame_size,
        noverlap=frame_size - hop_size,
    )

    # 功率谱
    power = np.abs(Zxx) ** 2
    power = np.maximum(power, 1e-10)  # 避免 log(0)

    # 几何均值 / 算术均值
    geometric_mean = np.exp(np.mean(np.log(power), axis=0))
    arithmetic_mean = np.mean(power, axis=0)

    sfm_per_frame = geometric_mean / (arithmetic_mean + 1e-10)

    # 排除静音帧（能量过低）
    frame_energy = np.mean(power, axis=0)
    valid = frame_energy > np.percentile(frame_energy, 20)
    if valid.sum() == 0:
        return 1.0

    return float(np.mean(sfm_per_frame[valid]))


def compute_stability_score(
    waveform: np.ndarray,
    sample_rate: int,
    frame_size: int = 1024,
    hop_size: int = 256,
) -> float:
    """
    计算音频片段的平稳度（Stability Score）。

    基于能量变异系数（Coefficient of Variation）的指数衰减模型。
    取值 [0, 1]，值越高表示能量越平稳，适合提取声纹。

    定义：
    - 将波形分帧，计算每帧能量
    - 计算能量的变异系数 CV = std / mean
    - stability = exp(-CV)，CV 越小（能量越平稳）得分越高

    Args:
        waveform: 单声道 float32 波形，[-1, 1]
        sample_rate: 采样率
        frame_size: 帧长
        hop_size: 帧移

    Returns:
        平稳度评分 [0, 1]
    """
    if waveform is None or len(waveform) < frame_size:
        return 0.0  # 数据不足，视为不稳定

    # 确保单声道
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    # 分帧能量
    start = 0
    frames_energy = []
    while start + frame_size <= len(waveform):
        frame = waveform[start : start + frame_size]
        energy = np.sum(frame**2)
        frames_energy.append(energy)
        start += hop_size

    if len(frames_energy) < 2:
        return 0.0

    frames_energy = np.array(frames_energy)

    # 排除极低能量帧（静音段）
    threshold = np.percentile(frames_energy, 10)
    valid = frames_energy > threshold
    if valid.sum() < 2:
        return 0.0

    frames_energy = frames_energy[valid]

    # 变异系数 CV = std / mean
    mean_energy = np.mean(frames_energy)
    if mean_energy < 1e-10:
        return 0.0

    std_energy = np.std(frames_energy)
    cv = std_energy / (mean_energy + 1e-10)

    # 指数衰减：stability = exp(-CV)
    score = float(np.exp(-cv))
    return score
