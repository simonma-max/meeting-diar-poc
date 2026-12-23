"""SessionData 专用类型：numpy ndarray 的 Pydantic 序列化注解。

v3.0 N1：NDArray 通过 BeforeValidator 在 model_validate 时把
``{"_type": "ndarray", ...}`` dict 还原为 ndarray（frombuffer 后必须
``.copy()``——frombuffer 返回只读视图，下游 in-place 操作会 ValueError），
通过 PlainSerializer 在 model_dump_json 时序列化为 base64 dict。

注意：任何含 NDArray 字段的 Pydantic 模型必须声明
``model_config = ConfigDict(arbitrary_types_allowed=True)``，
否则 Pydantic 拒绝注册 ndarray 类型（PydanticUserError）。
"""

from __future__ import annotations

import base64
from typing import Annotated

import numpy as np
from pydantic import BeforeValidator, PlainSerializer, WithJsonSchema


def _serialize_ndarray(arr: np.ndarray) -> dict:
    """ndarray → base64 dict（model_dump_json 用）。"""
    return {
        "_type": "ndarray",
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "data_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
    }


def _deserialize_ndarray(data: dict) -> np.ndarray:
    """base64 dict → ndarray（model_validate 用）。

    Returns:
        可写的 ndarray 副本（frombuffer 返回只读视图，copy 后才可写）。
    """
    raw = base64.b64decode(data["data_b64"])
    arr = np.frombuffer(raw, dtype=data["dtype"]).reshape(data["shape"])
    return arr.copy()  # ★ frombuffer 返回只读视图，copy 后才可写


def _maybe_decode(v: object) -> object:
    """BeforeValidator：dict 形态还原为 ndarray，ndarray 原样通过。"""
    if isinstance(v, dict) and v.get("_type") == "ndarray":
        return _deserialize_ndarray(v)
    return v


NDArray = Annotated[
    np.ndarray,
    BeforeValidator(_maybe_decode),
    PlainSerializer(_serialize_ndarray, return_type=dict),
    WithJsonSchema({"type": "object"}),
]
