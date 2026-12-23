"""统一日志工具"""

import logging
import sys

# 统一日志格式：与 Python 标准 logging 一致
# 2026-09-22 14:43:32,564 [INFO] module.name | message
_DEFAULT_FMT = "%(asctime)s [%(levelname)s] %(name)s | %(message)s"


def setup_logging(level: str = "INFO", fmt: str = _DEFAULT_FMT) -> None:
    """配置 root logger（幂等）：确保有且仅有一个 handler，避免日志重复打印。

    所有 logger（无论用 get_logger 还是 logging.getLogger）都通过 propagation
    把记录交给 root 的唯一 handler 输出一次。此前 get_logger 给每个 logger 单独
    挂 StreamHandler，而 main.py 又用 basicConfig 给 root 挂一个，导致 get_logger
    模块的日志被两个 handler 各打一遍。

    Args:
        level: 日志级别（DEBUG/INFO/WARNING/ERROR）
        fmt: 日志格式
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(fmt))
        root.addHandler(handler)


def get_logger(
    name: str,
    level: str = "INFO",
    fmt: str = _DEFAULT_FMT,
) -> logging.Logger:
    """
    统一 logger 工厂。

    不再给单个 logger 挂 handler（会与 root handler 叠加、导致日志重复打印），
    改为确保 root 有唯一 handler，所有 logger 通过 propagation 输出一次。

    Args:
        name: logger 名称（通常用 __name__）
        level: 日志级别（DEBUG/INFO/WARNING/ERROR）
        fmt: 日志格式

    Returns:
        配置好的 Logger 实例
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    setup_logging(level, fmt)
    return logger
