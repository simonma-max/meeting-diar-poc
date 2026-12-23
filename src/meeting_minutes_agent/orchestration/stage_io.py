"""Stage 输入输出声明（v3.0 N2）。

每个 stage 以 ``io: ClassVar[StageIO]`` 声明自己的依赖与产出字段，
作为 StageRunner 校验与文档的单一真相。

注意：**无 disk_outputs 字段**——磁盘物化由 stage 的
``materialize_to_disk(session)`` 方法负责（P4 原则：物化失败不得
破坏 session，StageRunner 调用点 try/except 兜底）。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StageIO:
    """Stage 的输入输出声明 — 单一真相。

    Args:
        depends_on: 上游 stage 功能名（与 stage_registry 一致）
        output_fields: 本 stage 写入 SessionData 的字段名
        required_output_fields: 必须非空的产出字段（断言 ⊆ output_fields）
    """

    depends_on: tuple[str, ...] = ()
    output_fields: tuple[str, ...] = ()
    required_output_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for f in self.required_output_fields:
            assert f in self.output_fields, f"required_output_field {f!r} not in output_fields"
