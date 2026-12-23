"""转写段（segment）时间读取统一入口。

v3.0 改动 B：MOSS CLI 输出的时间单位为**秒**，历史字段名 ``t0_ms`` / ``t1_ms``
是误命名（实际存秒）。新产物只写 ``start`` / ``end``；旧产物同时含
``t0_ms`` / ``t1_ms`` 与 ``start`` / ``end``。本模块是所有 stage 读取段时间的
唯一入口，带旧字段 fallback 以兼容旧产物（cache hit 场景）。
"""


def get_start(seg: dict) -> float:
    """
    读取段起始时间（秒）。

    Args:
        seg: 转写段 dict，优先读 ``start``，fallback 旧字段 ``t0_ms``

    Returns:
        起始时间（秒），缺失时返回 0.0
    """
    value = seg.get("start")
    if value is None:
        value = seg.get("t0_ms", 0.0)
    return float(value)


def get_end(seg: dict) -> float:
    """
    读取段结束时间（秒）。

    Args:
        seg: 转写段 dict，优先读 ``end``，fallback 旧字段 ``t1_ms``

    Returns:
        结束时间（秒），缺失时返回 0.0
    """
    value = seg.get("end")
    if value is None:
        value = seg.get("t1_ms", 0.0)
    return float(value)


def get_duration(seg: dict) -> float:
    """
    读取段时长（秒）。

    Args:
        seg: 转写段 dict

    Returns:
        ``end - start``（秒），可为负（异常数据不在此纠正）
    """
    return get_end(seg) - get_start(seg)
