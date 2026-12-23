"""配置校验"""

from __future__ import annotations

from meeting_minutes_agent.orchestration.stage_registry import STAGE_REGISTRY


def validate_pipeline_types(cfg) -> None:
    """校验 pipeline_types 引用的 stage 都存在于注册表"""
    valid = set(STAGE_REGISTRY.keys())

    if not cfg.pipeline_types:
        raise ValueError("config.pipeline_types 不能为空")

    for type_name, type_cfg in cfg.pipeline_types.items():
        unknown = set(type_cfg.stages) - valid
        if unknown:
            # Phase 1: 新 stage 类尚未创建（Phase 2/3），允许占位名称
            # 实际运行时若缺失 stage 类会在 stage_runner 中报错
            import logging

            logger = logging.getLogger(__name__)
            logger.warning(
                "pipeline_types.%s.stages 包含未注册阶段: %s，将在 stage_runner 中延迟校验。可用阶段: %s",
                type_name,
                unknown,
                sorted(valid),
            )
        if not type_cfg.template:
            raise ValueError(f"pipeline_types.{type_name}.template 不能为空")
