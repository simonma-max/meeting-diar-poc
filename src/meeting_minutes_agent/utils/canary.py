"""金丝雀路由（Canary Routing）

根据配置将请求路由到 control 或 treatment pipeline。

路由策略：
- content_hash: 基于音频内容哈希的确定性路由
- user_id: 基于用户 ID 的确定性路由
- random: 随机路由（非确定性）

数据流：
content_hash / user_id + canary_cfg -> route_canary() -> pipeline_type
"""

from __future__ import annotations

import hashlib
import secrets

from meeting_minutes_agent.config import CanaryConfig


def route_canary(
    content_hash: str,
    user_id: str | None = None,
    canary_cfg: CanaryConfig | None = None,
    route_by: str = "content_hash",
    treatment_ratio: float = 1.0,
    control: str = "meeting_moss_v2",
    treatment: str = "meeting_moss_v2",
) -> str:
    """
    金丝雀路由：根据配置将请求路由到 control 或 treatment。

    优先级：canary_cfg > 独立参数。
    若 canary_cfg 提供，则使用其 control/treatment/treatment_ratio/route_by/enabled 字段。

    Args:
        content_hash: 音频内容哈希（用于确定性路由）
        user_id: 用户 ID（可选，用于基于用户的路由）
        canary_cfg: 金丝雀配置对象（优先使用，若提供则忽略其他路由参数）
        route_by: 路由策略（"content_hash" | "user_id" | "random"）
        treatment_ratio: treatment 流量比例 [0.0, 1.0]
        control: control pipeline 类型（默认 "meeting_moss_v2"）
        treatment: treatment pipeline 类型（默认 "meeting_moss_v2"）

    Returns:
        选中的 pipeline_type（默认 "meeting_moss_v2"）
    """
    # 解析配置：canary_cfg 优先
    if canary_cfg is not None:
        enabled = canary_cfg.enabled
        cfg_control = canary_cfg.control
        cfg_treatment = canary_cfg.treatment
        cfg_ratio = canary_cfg.treatment_ratio
        cfg_route_by = canary_cfg.route_by
    else:
        enabled = True
        cfg_control = control
        cfg_treatment = treatment
        cfg_ratio = treatment_ratio
        cfg_route_by = route_by

    # 如果 canary 关闭，直接返回 control
    if not enabled:
        return cfg_control

    # 计算 bucket [0, 1)
    bucket = _compute_bucket(content_hash, user_id, cfg_route_by)

    if bucket < cfg_ratio:
        return cfg_treatment
    return cfg_control


def _should_route(route_by: str, treatment_ratio: float) -> bool:
    """
    判断是否应该执行路由逻辑。

    Args:
        route_by: 路由策略
        treatment_ratio: treatment 流量比例

    Returns:
        True 如果应该路由，False 如果应直接返回 control
    """
    if route_by == "random":
        # 随机路由：每次都执行（使用 secrets 保证安全性）
        return True
    # content_hash / user_id 路由：需要有效的输入
    return True


def _compute_bucket(
    content_hash: str,
    user_id: str | None = None,
    route_by: str = "content_hash",
) -> float:
    """
    计算路由 bucket [0, 1)。

    Args:
        content_hash: 音频内容哈希
        user_id: 用户 ID
        route_by: 路由策略

    Returns:
        float 在 [0, 1) 范围内的 bucket 值
    """
    if route_by == "random":
        # 非确定性：使用 cryptographically secure random
        return _hex_to_float(secrets.token_hex(8))

    # 确定性路由：SHA256 -> [0, 1)
    if route_by == "user_id" and user_id:
        key = user_id
    else:
        # 默认 content_hash
        key = content_hash

    return _hash_to_bucket(key)


def _hash_to_bucket(key: str) -> float:
    """
    将字符串哈希为 [0, 1) 范围内的浮点数。

    Args:
        key: 输入字符串

    Returns:
        float 在 [0, 1) 范围内的 bucket 值
    """
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return _hex_to_float(h)


def _hex_to_float(hex_str: str) -> float:
    """
    将十六进制字符串转换为 [0, 1) 范围内的浮点数。

    Args:
        hex_str: 十六进制字符串

    Returns:
        float 在 [0, 1) 范围内的值
    """
    # 取前 16 个十六进制字符（64 bit），保证精度
    int_val = int(hex_str[:16], 16)
    # 除以最大可能值 2^64
    return int_val / (2**64)
