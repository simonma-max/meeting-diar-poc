"""Prompt 模板加载器"""

from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, Template

_DEFAULTS_DIR = Path(__file__).parent / "defaults"

_env = Environment(
    loader=FileSystemLoader(str(_DEFAULTS_DIR)),
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=False,
)


@lru_cache(maxsize=32)
def _load_template(name: str) -> Template:
    """加载并缓存编译后的 Template"""
    if not name.endswith(".j2"):
        name = f"{name}.j2"
    return _env.get_template(name)


def load_prompt(name: str, **kwargs) -> str:
    """
    加载并渲染 prompt。

    Args:
        name: 模板名（可省略 .j2 后缀）
        **kwargs: 模板变量

    Returns:
        渲染后的字符串

    Examples:
        system = load_prompt("system_common")
        user = load_prompt("user_topic_segment", context_text=ctx)
    """
    template = _load_template(name)
    return template.render(**kwargs)
