"""
安全字符串工具函数

提供类型安全的 join / str 转换，防止 int/None 等非字符串类型
在 join() 或字符串拼接时抛出 TypeError。

使用场景：
- 显示名称列表拼接（speaker display names）
- 可能包含 None 的字符串连接
- 任何不确定元素类型的 join 调用

示例：
    >>> safe_join([1, 2, 3], " / ")
    '1 / 2 / 3'
    >>> safe_join([1, None, 2], " / ")
    '1 / 2'
    >>> safe_str(None, "未知")
    '未知'
    >>> safe_str(42)
    '42'
"""

from __future__ import annotations


def safe_str(value: object, default: str = "") -> str:
    """
    安全地将任意值转为 str，None 返回默认值。

    Args:
        value: 任意可转为字符串的值
        default: value 为 None 时的默认返回值

    Returns:
        字符串表示
    """
    if value is None:
        return default
    return str(value)


def safe_join(items: list[object], sep: str = "；") -> str:
    """
    安全 join：过滤 None 后逐元素转 str 再拼接。

    Args:
        items: 可能包含 None 或任意类型的元素列表
        sep: 分隔符，默认中文分号

    Returns:
        拼接后的字符串（空列表返回 ""）
    """
    return sep.join(str(item) for item in items if item is not None)
