"""
配置系统：从 config.yaml 加载，用 Pydantic 做校验，提供类型安全的配置对象。

设计原则：
- YAML 是唯一真实来源（single source of truth），方便运维调参
- Pydantic 负责边界校验，避免非法值（如负阈值）流入 pipeline
- 所有阶段通过 AppConfig 的子配置访问参数，禁止硬编码
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

VALID_MODES: set[str] = {"full", "asr", "report", "srt"}


def validate_mode(mode: str) -> None:
    """验证模式名是否合法。

    Args:
        mode: 模式名

    Raises:
        ValueError: 模式名不合法
    """
    if mode not in VALID_MODES:
        raise ValueError(f"未知模式: {mode}，可选: {sorted(VALID_MODES)}")


# ============================================================
# 子配置：每个阶段一个 Config 类
# ============================================================


class AudioConfig(BaseModel):
    """音频输入相关"""

    target_sample_rate: int = Field(16000, ge=8000, le=48000)
    channels: int = Field(1, ge=1, le=2)
    dtype: str = Field("float32")


class DenoiseConfig(BaseModel):
    """阶段 0：降噪（旁路对比）

    ``enabled`` 支持三态：
    - ``True`` / ``"on"``：始终启用降噪
    - ``False`` / ``"off"``：始终禁用降噪
    - ``"auto"``（默认）：由下游 stage 根据音频特征动态决定是否启用
    """

    enabled: str | bool = "auto"
    ab_test_enabled: bool = False  # 是否跑 A/B 对比（默认关闭）
    service_url: str = "http://localhost:8001/denoise"
    timeout_sec: int = 60
    fallback_to_original: bool = True  # 降噪失败时回退原始音频
    cache_skipped: bool = True  # A/B 选择原始音频时，缓存跳过标记


class SileroVADConfig(BaseModel):
    """阶段 1：Silero VAD 粗检测"""

    main_threshold: float = Field(0.5, ge=0.0, le=1.0)
    min_speech_duration_ms: int = Field(300, ge=0)
    min_silence_duration_ms: int = Field(1000, ge=0, description="最小静音段时长（ms），MOSS-TD 管线建议 1000")


class PerformanceConfig(BaseModel):
    """性能约束：限制各阶段资源使用"""

    max_total_duration_sec: float = Field(3600.0, ge=1.0)


class MOSSConfig(BaseModel):
    """MOSS CLI 配置（VAD 驱动切分 + 串行推理）

    语言统一使用全局 ``language.source``，Pipeline 运行时注入到 ``language`` 字段。

    Args:
        cli_path: MOSS CLI 可执行文件路径
        model_path: MOSS 模型文件路径
        backend: 推理后端（vulkan / cpu）
        device: 推理设备 ID
        timeout_sec: 单段转写超时秒数
        n_ctx: 上下文窗口大小（Vulkan 2GB 限制）

    切分由 vad_silence_derivation + three_level_split 完成，MOSSConfig
    不再保存重复的 chunk/VAD 参数。
    """

    # ---- 全局语言（由 Pipeline 运行时注入） ----
    language: str | None = Field(
        default=None,
        description="源语言代码（由全局 cfg.language.source 注入）",
    )

    # ---- provider ----
    # moss: 原 MOSS CLI 路径（默认）；funasr: 用 FunASR AutoModel 替换 stage 5 的 raw 转写
    provider: str = "moss"

    # ---- CLI ----
    cli_path: str = "./external/transcribe.cpp/transcribe-cli.exe"
    model_path: str = "./models/MOSS-Transcribe-Diarize-Q6_K.gguf"
    backend: str = "vulkan"
    device: int = 0
    timeout_sec: int = 900

    # ---- FunASR raw（provider=funasr 时生效） ----
    funasr_asr_model: str = "./models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
    funasr_vad_model: str = "./models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
    funasr_punc_model: str = "./models/iic/punc_ct-transformer_cn-en-common-vocab471067-large"
    funasr_spk_model: str = "./models/iic/speech_campplus_sv_zh-cn_16k-common"
    funasr_device: str = "cpu"
    funasr_ncpu: int = 4

    # ---- 推理 ----
    n_ctx: int = 32768  # Vulkan 2GB 限制

    # 切分参数由 split 段统一维护；MOSS CLI 只负责对已切好的 chunk 转写。


class MergeAdjacentSegmentsConfig(BaseModel):
    """合并相邻同 speaker 片段配置。

    在 moss_raw 之后执行，将 MOSS 输出的短片段合并为更长的片段，
    减少 embedding 提取时的噪声。

    Args:
        max_gap: 最大允许间隙（秒），相邻同 speaker 片段间隙 < 此值合并
        max_merged_duration: 合并后最大时长（秒），超过则断开
    """

    max_gap: float = Field(
        default=1.0,
        gt=0.1,
        le=5.0,
        description="最大允许间隙（秒），相邻同 speaker 片段间隙 < 此值合并",
    )
    max_merged_duration: float = Field(
        default=30.0,
        ge=5.0,
        le=120.0,
        description="合并后最大时长（秒），超过则断开",
    )


class Stage8Config(BaseModel):
    """Stage 8（结构化会议记录）配置"""

    summarize_opinions: bool = Field(
        True,
        description="是否对观点做 LLM 总结（True=开启，False=原始规则聚合）",
    )
    summarize_long_opinions: bool = Field(
        False,
        description="是否对超长观点做 LLM 精简（保留，向后兼容）",
    )
    max_opinion_chars: int = Field(150, ge=10, le=500, description="LLM 总结观点最大字符数")
    resolution_confidence_threshold: float = Field(
        0.7,
        ge=0.0,
        le=1.0,
        description="决议低置信度阈值",
    )


class LLMConfig(BaseModel):
    """阶段 8 + 可选纠错"""

    provider: str = "llama_cpp"  # llama_cpp / ollama / openai / vllm
    base_url: str = "http://localhost:18081/v1"
    model_name: str = "qwen3.6-35b-a3b-thinking"
    temperature: float = Field(0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(40960, ge=1)
    correction_enabled: bool = False  # LLM 纠错开关
    correction_batch_size: int = Field(5, ge=1)  # 纠错批次大小
    correction_model_name: str = Field(
        default="qwen3.6-35b-a3b-thinking",
        description="纠错专用模型（为空则用 model_name）",
    )
    correction_temperature: float = Field(0.1, ge=0.0, le=2.0)
    correction_max_tokens: int = Field(4096, ge=1)
    protected_terms: list[str] = Field(
        default_factory=list,
        description="纠错白名单术语",
    )
    minutes_enabled: bool = True  # 纪要生成开关
    stage8: Stage8Config = Field(default_factory=Stage8Config)  # type: ignore[reportArgumentType]
    max_workers: int = Field(
        4,
        ge=1,
        le=8,
        description="全局 LLM 调用并发数（含翻译）",
    )
    timeout_sec: int = Field(
        60,
        ge=10,
        le=300,
        description="单块 LLM 调用超时（秒，含翻译）",
    )


class LLMCorrectionConfig(BaseModel):
    """阶段 7.5：LLM 纠错"""

    enabled: bool = False  # Step 1 关闭，Step 2 开启
    model_name: str = "qwen3.6-35b-a3b-thinking"
    temperature: float = Field(0.1, ge=0.0, le=2.0)
    batch_size: int = Field(5, ge=1)
    protected_terms: list[str] = Field(
        default_factory=list,
        description="白名单术语，禁止修改",
    )
    keep_original: bool = True  # 保留原始文本用于审计


class LanguageConfig(BaseModel):
    """全局语言配置"""

    source: str = Field(
        "zh",
        min_length=2,
        max_length=10,
        description="源语言：ISO 639-1 代码（zh/en/ja/ko/th/...），不支持 auto",
    )

    @field_validator("source")
    @classmethod
    def source_not_auto(cls, v):
        if v == "auto":
            raise ValueError("language.source 不支持 'auto'。请指定具体语言代码，如 zh、en、ja、ko、th")
        return v


class PathConfig(BaseModel):
    """路径配置"""

    model_cache_dir: Path = Path("./models")
    outputs_root: Path = Path("./outputs")
    log_dir: Path = Path("./logs")
    meta_dir: Path = Path("./meta")  # meta.yaml 存放目录
    db_path: str = "data/pipeline.db"  # 数据库路径（原 storage.db_path）
    artifacts_root: str = "data/artifacts"  # 产物根目录（原 storage.artifacts_root）


class LoggingConfig(BaseModel):
    """日志配置"""

    level: str = "INFO"
    format: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    save_stage_outputs: bool = False  # 是否落盘每个阶段的中间结果


class StorageConfig(BaseModel):
    """Pipeline 存储配置"""

    json_inline_threshold_kb: int = Field(
        default=512,
        ge=64,
        le=10240,
        description="JSON 产物内联阈值（KB），超过则写文件+gzip",
    )
    keep_latest_only_in_outputs: bool = True  # v6: outputs/ 只展示最新版本
    archive_enabled: bool = True  # v6: 启用归档
    link_type: str = "none"  # v6: latest 链接类型 (auto|hardlink|junction|symlink|none)

    @field_validator("json_inline_threshold_kb")
    @classmethod
    def threshold_must_be_reasonable(cls, v):
        if v < 64:
            raise ValueError("json_inline_threshold_kb 最小值为 64KB")
        if v > 10240:
            raise ValueError("json_inline_threshold_kb 最大值为 10MB")
        return v

    @field_validator("link_type")
    @classmethod
    def valid_link_type(cls, v):
        valid = ("auto", "hardlink", "junction", "symlink", "none")
        if v not in valid:
            raise ValueError(f"link_type 必须是 {valid} 之一，当前: {v}")
        return v


class RetentionConfig(BaseModel):
    """数据保留策略配置"""

    enabled: bool = True  # 总开关
    cleanup_cron: str = "0 3 * * *"  # 清理调度表达式

    jobs_days: int = Field(90, ge=1, le=365)
    stage_runs_days: int = Field(90, ge=1)
    artifacts_days: int = Field(30, ge=1)
    logs_days: int = Field(30, ge=1)
    metrics_days: int = Field(90, ge=1)

    max_db_size_mb: int = Field(500, ge=100, le=10240)
    keep_failed_jobs_days: int = Field(180, ge=1, le=730)
    never_delete_tags: list[str] = Field(
        default_factory=lambda: ["important"],
        description="标记这些标签的 job 永不删除",
    )

    @field_validator("keep_failed_jobs_days")
    @classmethod
    def failed_must_be_longer(cls, v, info):
        data = info.data
        jobs_days = data.get("jobs_days", 90)
        if v < jobs_days:
            raise ValueError(f"keep_failed_jobs_days ({v}) 必须 >= jobs_days ({jobs_days})")
        return v

    @field_validator("max_db_size_mb")
    @classmethod
    def db_size_minimum(cls, v):
        if v < 100:
            raise ValueError("max_db_size_mb 最小值为 100MB")
        return v


class ReportTemplateConfig(BaseModel):
    """单个报告模板配置"""

    path: str  # Jinja2 模板文件路径
    description: str = ""  # 模板描述


class ReportTemplatesConfig(BaseModel):
    """报告模板配置"""

    default: str = "meeting"  # 默认模板名
    available: dict[str, ReportTemplateConfig] = Field(
        default_factory=dict,
    )

    @field_validator("available")
    @classmethod
    def default_must_exist(cls, v, info):
        default = info.data.get("default", "")
        if default and default not in v:
            raise ValueError(f"report_templates.default ('{default}') 必须在 available 中")
        return v


class PipelineTypeConfig(BaseModel):
    """单个 pipeline 类型的配置"""

    stages: list[str]
    template: str
    needs_topic_segmentation: bool = False
    needs_resolution: bool = False
    outputs: list[str] = Field(default_factory=list)
    # MOSS 集成新增
    deprecated: bool = False
    deprecated_reason: str = ""
    replacement: str = ""
    # asr 模式下，指定运行到哪个 stage（包含）为止；
    # 如果不设置，则默认运行到 minutes 之前的最后一个 stage
    # legacy key ``audio_to_text_target``（冻结基线快照）经 AliasChoices 容忍，出现时 warning
    asr_target: str | None = Field(
        default=None,
        validation_alias=AliasChoices("asr_target", "audio_to_text_target"),
    )

    @model_validator(mode="before")
    @classmethod
    def _warn_legacy_asr_target_key(cls, data: Any) -> Any:
        """容忍冻结基线中的 legacy key ``audio_to_text_target``（AliasChoices 接受），出现时 warning。"""
        if isinstance(data, dict) and data.get("audio_to_text_target") is not None:
            logger.warning(
                "PipelineTypeConfig: 检测到 legacy key 'audio_to_text_target'，按 'asr_target' 解析（建议迁移）"
            )
        return data


# ============================================================
# AB 测试配置（占位结构）
# ============================================================


class DualProduceFlow(BaseModel):
    """双产出流配置"""

    name: str
    pipeline_type: str


class ComparisonConfig(BaseModel):
    """对比诊断配置"""

    enabled: bool = False
    llm_judge: bool = False


class DualProduceConfig(BaseModel):
    """双产出模式配置"""

    enabled: bool = False
    flows: list[DualProduceFlow] = Field(default_factory=list)
    comparison: ComparisonConfig = Field(default_factory=ComparisonConfig)


class CanaryConfig(BaseModel):
    """金丝雀发布配置"""

    enabled: bool = False
    control: str = "meeting_moss_v2"
    treatment: str = "meeting_moss_v2"
    treatment_ratio: float = Field(0.1, ge=0.0, le=1.0)
    route_by: str = "content_hash"


class TimelineLLMConfig(BaseModel):
    """Timeline LLM 摘要配置"""

    chunk_duration_min: int = Field(
        60,
        ge=10,
        le=240,
        description="每块目标时长（分钟），按时间切块",
    )
    max_tokens_per_chunk: int = Field(
        15000,
        ge=2000,
        le=100000,
        description="每块 token 上限，超过则递归二分",
    )
    max_workers: int = Field(
        4,
        ge=1,
        le=8,
        description="并发 LLM 调用数",
    )
    timeout_sec: int = Field(
        60,
        ge=10,
        le=300,
        description="单块 LLM 调用超时（秒）",
    )


class TimelineConfig(BaseModel):
    """Timeline 产物配置"""

    # 基础开关
    enabled: bool = True  # 是否生成 timeline.md

    # 窗口控制
    window_sec: float = Field(300.0, gt=0.0)  # 窗口大小（秒）
    max_windows: int = Field(20, ge=3, le=100)  # 窗口数上限，超限自动放大 window_sec
    dominant_min_ratio: float = Field(0.6, ge=0.0, le=1.0)  # 主导 speaker 判定阈值

    # 摘要模式
    summary_mode: str = Field("llm", pattern="^(llm|rule|none)$")  # llm / rule / none
    summary_max_chars: int = Field(50, ge=20, le=200)  # LLM 模式：摘要最大字符数
    summary_max_sentences: int = Field(5, ge=1, le=20)  # rule 模式：取前 N 句

    # 时间格式
    time_format: str = Field("relative", pattern="^(relative|absolute|both)$")  # relative / absolute / both

    # LLM 子配置
    llm: TimelineLLMConfig = Field(default_factory=TimelineLLMConfig)  # type: ignore[reportArgumentType]


class TranslationConfig(BaseModel):
    """字幕翻译配置"""

    enabled: bool = True
    target_language: str = Field("zh", min_length=2, max_length=10)


class SubtitlesConfig(BaseModel):
    """字幕配置"""

    enabled: bool = True
    translation: TranslationConfig = Field(default_factory=TranslationConfig)  # type: ignore[reportArgumentType]


class CampplusEmbeddingConfig(BaseModel):
    """CAM++ 声纹嵌入配置（ONNX Runtime）。

    使用本地 ONNX 模型文件，不依赖 ModelScope pipeline API。
    输入：16kHz 单声道 float32 音频
    输出：192 维 L2 归一化 embedding
    """

    model_path: str | None = "./models/speech_campplus_sv_zh-cn_16k/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
    embedding_dim: int = Field(192, ge=64, le=1024)
    device: str = "cpu"  # cpu / cuda


class Redimnet2EmbeddingConfig(BaseModel):
    """ReDimNet2 B6 ONNX 声纹提取配置"""

    model_path: str | None = None  # None = 不校验路径（由实际使用时指定）
    embedding_dim: int = Field(192, ge=64, le=1024)
    device: str = "cpu"  # cpu / cuda


class Eres2netEmbeddingConfig(BaseModel):
    """ERes2Net 声纹嵌入配置（3D-Speaker）

    ERes2Net 对远场/短语音的区分度优于 CAM++，
    特别适合会议场景的说话人识别。
    """

    model_name: str = "speech_eres2net_base_sv_zh-cn_3dspeaker_16k-common"
    model_path: str | None = None  # ONNX 模型路径（优先使用本地文件）
    embedding_dim: int = Field(512, ge=64, le=1024)
    device: str = "cpu"  # cpu / cuda


class OverlapRemovalConfig(BaseModel):
    """声纹提取去重叠参数。

    当 ``enabled=True`` 时，在 ``segment_embedding_extractor`` 阶段：
    - 对每个 segment 减去同 chunk 其他 speaker 的时间区间
    - 只使用独占区间提取声纹 embedding
    - 独占时长不足时跳过该 speaker（quality="skip_overlap"）
    """

    enabled: bool = Field(default=True, description="是否启用去重叠")
    min_clean_duration: float = Field(
        default=0.3, ge=0.0, le=10.0, description="单个独占区间最小时长（秒），低于此值不参与拼接"
    )


class EmbeddingConfig(BaseModel):
    """声纹嵌入服务配置（支持 campplus / redimnet2 / eres2net）

    新决策树参数（Phase 4 新增）：
    - ``min_segment_duration``: 最短有效片段时长（< 此值标记为 short，不提取 embedding）
    - ``independent_segment_min_duration``: 独立段阈值（>= 此长度的 clean 区间视为独立段）
    - ``direct_extract_min`` / ``direct_extract_max``: 普通路径直接提取范围
    - ``split_target_duration``: > max 时拼接后的切分目标时长
    - ``silence_pad_ms``: 拼接时插入的静音缓冲（毫秒）
    - ``rule3_min_independent``: 规则 3 最少独立段数
    - ``rule3_span_ratio``: 规则 3 时间跨度要求（占 chunk_dur 比例）

    去重叠参数：
    - ``overlap_removal``: 同 chunk 内 speaker 重叠区间的剔除配置
    """

    service: str = Field(default="redimnet2", description="嵌入服务类型: campplus | redimnet2 | eres2net")
    model_name: str = Field(default="redimnet2", description="激活的声纹模型名（用于缓存变体指纹）")
    campplus: CampplusEmbeddingConfig = Field(default_factory=CampplusEmbeddingConfig)  # type: ignore[reportArgumentType]
    redimnet2: Redimnet2EmbeddingConfig = Field(default_factory=Redimnet2EmbeddingConfig)  # type: ignore[reportArgumentType]
    eres2net: Eres2netEmbeddingConfig = Field(default_factory=Eres2netEmbeddingConfig)  # type: ignore[reportArgumentType]

    # ---- 新决策树参数（Phase 4 新增） ----
    min_segment_duration: float = Field(
        3.0, ge=0.5, le=10.0, description="最短有效片段时长（秒），< 此值标记为 short（不提取 embedding）"
    )
    independent_segment_min_duration: float = Field(
        6.0, ge=3.0, le=30.0, description="独立段阈值（秒），>= 此长度的 clean 区间视为独立段"
    )
    direct_extract_min: float = Field(6.0, ge=3.0, le=20.0, description="普通路径直接提取下限（秒）")
    direct_extract_max: float = Field(8.0, ge=5.0, le=30.0, description="普通路径直接提取上限（秒）")
    split_target_duration: float = Field(
        8.0, ge=3.0, le=30.0, description="> direct_extract_max 时拼接后的切分目标时长（秒）"
    )
    silence_pad_ms: int = Field(100, ge=0, le=1000, description="拼接时插入的静音缓冲（毫秒）")
    rule3_min_independent: int = Field(3, ge=2, le=10, description="规则 3 最少独立段数")
    rule3_span_ratio: float = Field(0.5, ge=0.1, le=1.0, description="规则 3 时间跨度要求（占 chunk_dur 比例）")

    # ---- 去重叠参数 ----
    overlap_removal: OverlapRemovalConfig = Field(default_factory=OverlapRemovalConfig)

    @field_validator("service")
    @classmethod
    def service_in_choices(cls, v):
        if v not in ("campplus", "redimnet2", "eres2net"):
            raise ValueError("embedding.service 必须为 'campplus'、'redimnet2' 或 'eres2net'")
        return v


class SplitConfig(BaseModel):
    """三级降级切分参数配置"""

    target_len: float = Field(
        240.0, ge=10.0, description="目标窗口长度（秒）— 240s 确保不超过 MOSS 32768 token 上下文预算"
    )
    min_len: float = Field(120.0, ge=1.0, description="单段最小长度（秒）")
    max_len: float = Field(240.0, ge=10.0, description="单段最大长度（秒）")
    search_window: float = Field(60.0, ge=1.0, description="搜索窗口半径（秒）")
    prefer_silence_dur: float = Field(3.0, ge=0.5, description="优先静音时长（一级降级，秒）")
    fallback_silence_dur: float = Field(2.0, ge=0.5, description="退回静音时长（二级降级，秒）")
    hard_overlap: float = Field(3.0, ge=0.0, description="硬切重叠长度（秒）")

    @model_validator(mode="after")
    def validate_lengths(self) -> "SplitConfig":
        """Pydantic BaseModel 不会自动调用 __post_init__，用 model_validator 保证约束生效。"""
        if self.target_len < self.min_len:
            raise ValueError(f"split.target_len ({self.target_len}) 必须 >= split.min_len ({self.min_len})")
        if self.max_len < self.min_len:
            raise ValueError(f"split.max_len ({self.max_len}) 必须 >= split.min_len ({self.min_len})")
        if self.max_len > self.target_len:
            raise ValueError(f"split.max_len ({self.max_len}) 不应超过 split.target_len ({self.target_len})")
        if self.hard_overlap >= self.min_len:
            raise ValueError(f"split.hard_overlap ({self.hard_overlap}) 必须 < split.min_len ({self.min_len})")
        return self


class BridgeConfig(BaseModel):
    """桥接缓存与校验参数配置。

    用于在切分点处比较左右窗口的声纹相似度，辅助 cluster_mapping 修正。

    默认 enabled=false：当前生产音频以 VAD 静音切分为主，
    静音窗口的 embedding 不可靠，merge/split 会引入错误。
    hardcut 场景建议开启。
    """

    # ── 开关 ──────────────────────────────────────────────
    enabled: bool = Field(False, description="总开关。false=仅生成诊断输出，不修改 cluster_mapping")
    compute_when_disabled: bool = Field(
        False,
        description="enabled=false 时是否仍计算 bridge 诊断缓存（默认 false，避免无意义的声纹嵌入计算）",
    )
    reliability_guard_enabled: bool = Field(
        True,
        description="是否启用 VAD 可靠性判断。true=语音占比低于阈值时标记为不可靠",
    )

    # ── 桥接窗口 ──────────────────────────────────────────
    window: float = Field(5.0, ge=1.0, description="桥接窗口长度（两侧各 N 秒，秒）")
    min_speech_dur: float = Field(2.0, ge=0.5, description="桥接片段最小有效语音时长（秒）")

    # ── 相似度阈值（bridge_validation 使用） ──────────────
    bridge_sim_merge_threshold: float = Field(
        0.75, ge=0.0, le=1.0, description="bridge_sim >= 此值 → 认为同说话人（merge 信号）"
    )
    bridge_sim_split_threshold: float = Field(
        0.60, ge=0.0, le=1.0, description="bridge_sim < 此值 → 认为不同说话人（split 信号）"
    )
    cluster_sim_merge_threshold: float = Field(
        0.60, ge=0.0, le=1.0, description="cluster_sim >= 此值 → 认为同说话人（merge 信号）"
    )
    cluster_sim_split_threshold: float = Field(
        0.75, ge=0.0, le=1.0, description="cluster_sim >= 此值 → 认为同说话人（split 信号）"
    )

    # ── VAD 可靠性判断 ────────────────────────────────────
    min_voice_ratio: float = Field(0.3, ge=0.0, le=1.0, description="窗口内语音占比 < 此值 → quality=low（不可靠）")

    @field_validator("window")
    @classmethod
    def window_ge_min_speech(cls, v):
        return v


class Layer2ModelOverrideConfig(BaseModel):
    """per_model 覆盖配置：按 embedding.service 覆盖 layer2_cahc 参数。

    未指定的字段沿用 layer2_cahc 通用默认值。
    """

    threshold: float | None = Field(None, ge=0.0, le=1.0, description="高置信 item 合并阈值")
    min_merge_consistency: float | None = Field(None, ge=0.0, le=1.0, description="merge 后一致性阈值")
    global_post_merge_similarity: float | None = Field(
        None, ge=0.0, le=1.0, description="全局 post-merge 跨 chunk 高相似度阈值"
    )
    low_conf_threshold: float | None = Field(None, ge=0.0, le=1.0, description="低置信 item 分配阈值")


class Layer2CAHCConfig(BaseModel):
    """第2层 cAHC 全局聚类参数

    Args:
        threshold: 合并阈值（余弦相似度，>= 此值则合并）
        linkage: 聚类 linkage 方式 — "centroid"（质心，旧版）/ "average"（平均 linkage，推荐）
        min_merge_consistency: merge 后一致性阈值（< 此值则阻止合并）
        max_cluster_size_frac: 单簇最大占比（> 此值则阻止合并，防巨型混合簇）
        cannot_link: 不可链接约束 — "same_chunk" / "none"
        low_conf_threshold: 低置信 item 分配阈值（更宽松）
        global_post_merge_similarity: 全局 post-merge 跨 chunk 高相似度阈值
        per_model: 按 embedding.service 覆盖的 per-model 参数
    """

    threshold: float = Field(0.62, ge=0.0, le=1.0, description="高置信 item 合并阈值（余弦相似度，>= 此值则合并）")
    linkage: str = Field(
        "average",
        description="聚类 linkage 方式: centroid（质心，旧版）| average（平均 linkage，推荐）",
    )
    min_merge_consistency: float = Field(0.55, ge=0.0, le=1.0, description="merge 后一致性阈值（< 此值则阻止合并）")
    max_cluster_size_frac: float = Field(
        0.5, ge=0.0, le=1.0, description="单簇最大占比（> 此值则阻止合并，防巨型混合簇）"
    )
    cannot_link: str = Field("same_chunk", description="不可链接约束: same_chunk | none")
    low_conf_threshold: float = Field(0.55, ge=0.0, le=1.0, description="低置信 item 分配阈值（余弦距离，更宽松）")
    global_post_merge_similarity: float = Field(
        0.75, ge=0.0, le=1.0, description="全局 post-merge 跨 chunk 高相似度阈值"
    )
    global_same_chunk_center_override: float = Field(
        0.85,
        ge=0.0,
        le=1.0,
        description="全局 post-merge 中心相似度同 chunk 覆盖阈值（解决 ReDimNet2 等高方差嵌入的 same_chunk 过度阻塞）",
    )
    expected_speaker_count: int | None = Field(
        None, ge=1, description="预期参会人数（后处理软约束：只合并碎片簇，不合并主簇）"
    )
    # 碎片簇判定阈值（layer2 后处理用）；final_merge_dedup 另有 output.fragment_duration_threshold。
    fragment_duration_threshold: float = Field(
        10.0, ge=0.0, description="layer2 碎片簇时长阈值（秒），< 此值视为碎片（与 output 段同名字段用途不同）"
    )
    # === 碎片合并配置 ===
    fragment_merge_duration_threshold: float = Field(3.0, ge=0.0, description="碎片判定阈值：总时长 < 此值视为碎片")
    fragment_same_chunk_threshold: float = Field(
        0.85, ge=0.0, le=1.0, description="碎片同 chunk 合并阈值：同 chunk 的两个碎片需 >= 此相似度才合并"
    )
    fragment_merge_similarity_threshold: float = Field(
        0.80, ge=0.0, le=1.0, description="碎片后合并相似度阈值：碎片与主簇合并需 >= 此相似度"
    )
    # 时间兼容容忍度由 split.hard_overlap 统一派生，不再单独配置（见 Layer2ClusterStage.run）。
    min_low_conf_assignment_similarity: float = Field(
        default=0.30, ge=0.0, le=1.0, description="low_conf 分配相似度下限（< 此值不分配）"
    )
    # === per_model 模型专属覆盖 ===
    per_model: dict[str, Layer2ModelOverrideConfig] = Field(
        default_factory=dict,
        description="按 embedding.service 覆盖的 layer2_cahc 参数",
    )


class OutputConfig(BaseModel):
    """最终拼接/去重阶段的输出配置"""

    # === 碎片簇合并 ===
    fragment_duration_threshold: float = 10.0  # 碎片簇时长阈值（秒），< 此时长视为碎片可被合并


class RunConfig(BaseModel):
    """管线运行默认值配置"""

    default_mode: str = Field("full", description="默认管道模式（full | asr | report | srt）")
    default_pipeline_type: str = Field(
        "meeting_moss_v2", description="默认 pipeline 类型（需存在于 pipeline_types 中）"
    )
    force: bool = Field(False, description="默认是否强制重新处理")


class ABTestConfig(BaseModel):
    """AB 测试总配置"""

    dual_produce: DualProduceConfig = Field(default_factory=DualProduceConfig)  # type: ignore[reportArgumentType]
    canary: CanaryConfig = Field(default_factory=lambda: CanaryConfig())  # type: ignore[reportCallIssue]


# ============================================================
# 质量指标配置
# ============================================================


class QualityThresholds(BaseModel):
    """质量指标健康阈值。

    Attributes:
        span_coverage_min: 首尾跨度覆盖最小值。
        sum_coverage_min: 时长累加覆盖最小值。
        sum_coverage_max: 时长累加覆盖最大值（> 0.80 说明段过多或存在重叠）。
        silhouette_min: silhouette_score 最小值（sklearn 可选）。
        max_cluster_ratio_max: 最大 cluster 占比上限。
        confusion_proxy_inconsistency_max: 簇内不一致性上限（> 阈值告警）。
        same_speaker_overlap_max: 同 speaker 重叠对最大允许数（默认 0）。
    """

    span_coverage_min: float = Field(default=0.95, ge=0.0, le=1.0)
    sum_coverage_min: float = Field(default=0.40, ge=0.0, le=2.0)
    sum_coverage_max: float = Field(default=0.80, ge=0.0, le=2.0)
    silhouette_min: float = Field(default=0.30, ge=0.0, le=1.0)
    max_cluster_ratio_max: float = Field(default=0.50, ge=0.0, le=1.0)
    confusion_proxy_inconsistency_max: float = Field(default=0.40, ge=0.0, le=1.0)
    same_speaker_overlap_max: int = Field(default=0, ge=0)

    def resolve(self, dataset: str | None = None) -> "QualityThresholds":
        """按数据集返回覆盖后的阈值。

        当前 overrides 机制预留（尚未实现字段级覆盖）。
        未来将使用 Pydantic ``model_dump(exclude_unset=True)`` 实现
        字段级覆盖。

        Args:
            dataset: 数据集名称（如 alimeeting_far）

        Returns:
            覆盖后的 QualityThresholds 实例
        """
        # TODO: 实现 overrides 字段级覆盖
        # 当前：dataset 参数已接收，overrides 在 QualityConfig.resolve() 中处理
        return self


class QualityBaselineConfig(BaseModel):
    """基线对比配置。

    Attributes:
        enabled: 是否启用基线对比。
        path: 基线文件路径（quality_baseline.json）。
        tolerance: 退化容忍度（相对值）。
    """

    enabled: bool = False
    path: Path | None = None
    tolerance: float = Field(default=0.10, ge=0.0, le=1.0)


class QualityConfig(BaseModel):
    """质量指标配置。

    Attributes:
        thresholds: 质量指标健康阈值。
        baseline: 基线对比配置。
        overrides: 按数据集覆盖的阈值。
        verbose_stdout: 是否 stdout 输出告警。
    """

    thresholds: QualityThresholds = Field(default_factory=QualityThresholds)
    baseline: QualityBaselineConfig = Field(default_factory=QualityBaselineConfig)
    overrides: dict[str, QualityThresholds] = Field(default_factory=dict)
    verbose_stdout: bool = False

    def resolve(self, dataset: str | None = None) -> QualityThresholds:
        """按数据集返回覆盖后的阈值。

        覆盖语义：overrides 中存储的是完整的 QualityThresholds 实例，
        匹配时**整体替换**（非字段级合并）。未来如需字段级覆盖，
        可使用 ``model_construct(**{**base.model_dump(), **override.model_dump(exclude_unset=True)})``。

        Args:
            dataset: 数据集名称（如 alimeeting_far）

        Returns:
            覆盖后的 QualityThresholds 实例
        """
        if dataset and dataset in self.overrides:
            return self.overrides[dataset]
        return self.thresholds


# ============================================================
# 顶层配置
# ============================================================


class AppConfig(BaseModel):
    """整个 pipeline 的配置根节点"""

    # All fields have default_factory, so __init__ accepts zero args.
    # Override to satisfy type checkers that can't infer this from Pydantic fields.
    def __init__(self, **data) -> None:
        super().__init__(**data)

    audio: AudioConfig = Field(default_factory=lambda: AudioConfig())  # type: ignore[reportCallIssue]
    language: LanguageConfig = Field(default_factory=LanguageConfig)  # type: ignore[reportArgumentType]
    denoise: DenoiseConfig = Field(default_factory=lambda: DenoiseConfig())  # type: ignore[reportCallIssue]
    silero_vad: SileroVADConfig = Field(default_factory=lambda: SileroVADConfig())  # type: ignore[reportCallIssue]
    performance: PerformanceConfig = Field(default_factory=lambda: PerformanceConfig())  # type: ignore[reportCallIssue]
    moss: MOSSConfig = Field(default_factory=lambda: MOSSConfig())  # type: ignore[reportCallIssue]
    merge_adjacent_segments: MergeAdjacentSegmentsConfig = Field(  # type: ignore[reportCallIssue]
        default_factory=lambda: MergeAdjacentSegmentsConfig(),
    )
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)  # type: ignore[reportArgumentType]
    split: SplitConfig = Field(default_factory=SplitConfig)  # type: ignore[reportArgumentType]
    bridge: BridgeConfig = Field(default_factory=BridgeConfig)  # type: ignore[reportArgumentType]
    layer2_cahc: Layer2CAHCConfig = Field(default_factory=Layer2CAHCConfig)  # type: ignore[reportArgumentType]
    output: OutputConfig = Field(default_factory=OutputConfig)  # type: ignore[reportArgumentType]
    llm: LLMConfig = Field(default_factory=lambda: LLMConfig())  # type: ignore[reportCallIssue]
    paths: PathConfig = Field(default_factory=lambda: PathConfig())  # type: ignore[reportCallIssue]
    logging: LoggingConfig = Field(default_factory=lambda: LoggingConfig())  # type: ignore[reportCallIssue]
    storage: StorageConfig = Field(default_factory=lambda: StorageConfig())  # type: ignore[reportCallIssue]
    retention: RetentionConfig = Field(default_factory=lambda: RetentionConfig())  # type: ignore[reportCallIssue]
    ab_test: ABTestConfig = Field(default_factory=ABTestConfig)  # type: ignore[reportArgumentType]
    timeline: TimelineConfig = Field(default_factory=TimelineConfig)  # type: ignore[reportArgumentType]
    subtitles: SubtitlesConfig = Field(default_factory=SubtitlesConfig)  # type: ignore[reportArgumentType]
    report_templates: ReportTemplatesConfig = Field(
        default_factory=lambda: ReportTemplatesConfig(
            default="meeting",
            available={
                "meeting": ReportTemplateConfig(
                    path="meeting.md.j2",
                    description="默认会议纪要",
                ),
            },
        ),
    )
    run: RunConfig = Field(default_factory=RunConfig)  # type: ignore[reportCallIssue]
    quality: QualityConfig = Field(default_factory=QualityConfig)  # type: ignore[reportArgumentType]
    pipeline_types: dict[str, PipelineTypeConfig] = Field(
        default_factory=lambda: {
            # --- MOSS-TD 跨 chunk 说话人一致性管线（唯一主管线） ---
            "meeting_moss_v2": PipelineTypeConfig(
                stages=[
                    "denoise",
                    "vad_silence_derivation",
                    "three_level_split",
                    "bridge_cache_builder",
                    "moss_raw",
                    "merge_adjacent_segments",
                    "segment_embedding_extractor",
                    "layer2_cluster",
                    "bridge_validation",
                    "final_merge_dedup",
                    "correction",
                    "minutes",
                ],
                template="meeting_minutes.md.j2",
                needs_topic_segmentation=True,
                needs_resolution=True,
                outputs=[
                    "raw_transcript",
                    "transcript",
                    "summary",
                    "report",
                    "segments",
                    "metrics",
                    "audit_trail",
                    "id_mapping_trace",
                ],
            ),
        },
    )


# ============================================================
# 加载函数
# ============================================================


def _resolve_relative_paths(raw: dict, base_dir: Path) -> dict:
    """将 YAML 中的相对路径（``./`` 开头）解析为基于 config.yaml 所在目录的绝对路径。

    递归遍历 dict 和 list，将所有以 ``./`` 开头的字符串替换为
    ``base_dir / raw.lstrip('./')`` 的绝对路径。

    Args:
        raw: YAML 解析后的原始字典
        base_dir: config.yaml 所在目录

    Returns:
        路径已解析的新字典（不修改原字典）
    """
    if isinstance(raw, dict):
        return {k: _resolve_relative_paths(v, base_dir) for k, v in raw.items()}
    if isinstance(raw, list):
        return [_resolve_relative_paths(item, base_dir) for item in raw]
    if isinstance(raw, str) and raw.startswith("./"):
        return str((base_dir / raw.lstrip("./")).resolve())
    return raw


def load_config(config_path: str | Path = "config.yaml") -> AppConfig:
    """
    从 YAML 加载配置，用 Pydantic 校验。

    优先级：环境变量 > YAML > 默认值
    （环境变量覆盖逻辑可按需扩展）

    注意：YAML 中所有 ``./`` 开头的相对路径会被自动解析为
    基于 ``config.yaml`` 所在目录的绝对路径，
    确保 MOSS 等服务在不同 cwd 下也能正确加载模型。
    """
    # 支持 MEETING_MINUTES_CONFIG 环境变量覆盖默认 config 路径
    if isinstance(config_path, str) and config_path == "config.yaml":
        env_path = os.environ.get("MEETING_MINUTES_CONFIG")
        if env_path:
            config_path = env_path
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path.resolve()}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if isinstance(raw, dict):
        unknown_sections = sorted(set(raw) - set(AppConfig.model_fields))
        if unknown_sections:
            logger.warning(
                "load_config: 忽略未识别的顶层配置段（可能是历史遗留/拼写错误）: %s",
                unknown_sections,
            )

    # 将 ./models/...、./external/... 等相对路径解析为绝对路径
    base_dir = path.parent.resolve()
    resolved = _resolve_relative_paths(raw, base_dir)

    cfg = AppConfig(**resolved)
    _validate_startup_config(cfg)
    _validate_pipeline_types(cfg)

    import logging

    _log = logging.getLogger(__name__)
    _log.info(
        "load_config: loaded %s -> embedding.service=%s model_name=%s outputs_root=%s db_path=%s",
        path,
        cfg.embedding.service,
        getattr(cfg.embedding, "model_name", "?"),
        cfg.paths.outputs_root,
        cfg.paths.db_path,
    )
    return cfg


def _validate_startup_config(cfg: AppConfig) -> None:
    """启动时校验新增配置块的一致性。

    校验规则：
    1. embedding.service 必须为 campplus、redimnet2 或 eres2net
    2. 若 service == campplus，embedding.campplus.model_path 必须存在
    3. 若 service == redimnet2，embedding.redimnet2.model_path 必须存在
    4. 若 service == eres2net，embedding.eres2net.model_path 必须存在
    5. split.target_len >= split.min_len
    6. bridge.window >= bridge.min_speech_dur
    """
    # 1. embedding.service 校验
    emb_svc = cfg.embedding.service
    if emb_svc not in ("campplus", "redimnet2", "eres2net"):
        raise ValueError(f"embedding.service 必须为 'campplus'、'redimnet2' 或 'eres2net'，当前: {emb_svc}")

    # 1b. ERes2Net 模型路径校验
    if emb_svc == "eres2net":
        eres_path = cfg.embedding.eres2net.model_path
        if eres_path is not None and not Path(eres_path).exists():
            raise FileNotFoundError(
                f"embedding.eres2net.model_path 不存在: {eres_path}。请确认模型已下载或修改 config.yaml 中的路径。"
            )

    # 2. 模型路径存在性校验（仅当 model_path 非 None 且路径不存在时检查）
    #    注意：当 config.yaml 被复制到 temp 目录时，./models/... 相对路径
    #    会被解析到 temp 目录下不存在的位置，此时跳过校验
    if emb_svc == "campplus":
        model_path = cfg.embedding.campplus.model_path
        if model_path is not None and not Path(model_path).exists():
            raise FileNotFoundError(
                f"embedding.campplus.model_path 不存在: {model_path}。请确认模型已下载或修改 config.yaml 中的路径。"
            )
    elif emb_svc == "redimnet2":
        model_path = cfg.embedding.redimnet2.model_path
        if model_path is not None and not Path(model_path).exists():
            raise FileNotFoundError(
                f"embedding.redimnet2.model_path 不存在: {model_path}。请确认模型已下载或修改 config.yaml 中的路径。"
            )

    # 3. split 长度约束由 SplitConfig 的 model_validator 校验

    # 4. bridge.window >= bridge.min_speech_dur
    if cfg.bridge.window < cfg.bridge.min_speech_dur:
        raise ValueError(
            f"bridge.window ({cfg.bridge.window}) 必须 >= bridge.min_speech_dur ({cfg.bridge.min_speech_dur})"
        )


def _validate_pipeline_types(cfg: AppConfig) -> None:
    """校验 pipeline_types 引用的 stage 都存在于注册表"""
    from meeting_minutes_agent.orchestration.stage_registry import STAGE_REGISTRY

    valid = set(STAGE_REGISTRY.keys())

    if not cfg.pipeline_types:
        raise ValueError("config.pipeline_types 不能为空")

    for type_name, type_cfg in cfg.pipeline_types.items():
        unknown = set(type_cfg.stages) - valid
        if unknown:
            # Phase 1: 新 stage 类尚未创建（Phase 2/3），允许占位名称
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


# ============================================================
# 单例（可选，方便全局访问）
# ============================================================

_config: AppConfig | None = None


def get_config(config_path: str | Path = "config.yaml", reload: bool = False) -> AppConfig:
    """获取全局配置单例

    注意：当 ``config_path`` 为默认值 ``config.yaml`` 时，
    优先使用 ``MEETING_MINUTES_CONFIG`` 环境变量指定的路径。
    """
    global _config
    import logging

    _log = logging.getLogger(__name__)
    if _config is None or reload:
        _config = load_config(config_path)
        _log.info(
            "get_config: FRESH load path=%s -> embedding.service=%s model_name=%s outputs_root=%s",
            config_path,
            _config.embedding.service,
            getattr(_config.embedding, "model_name", "?"),
            _config.paths.outputs_root,
        )
    else:
        _log.warning(
            "get_config: SINGLETON CACHE HIT - requested path=%s IGNORED, "
            "reusing previously loaded config (embedding.service=%s outputs_root=%s)",
            config_path,
            _config.embedding.service,
            _config.paths.outputs_root,
        )
    return _config


# ============================================================
# per_model layer2_cahc 配置解析
# ============================================================


def resolve_layer2_config(app_config: AppConfig) -> dict[str, Any]:
    """合并 layer2_cahc 通用默认值 + per_model 覆盖。

    优先级: per_model[service]（历史经验） > 通用默认值

    Args:
        app_config: 完整 AppConfig 实例

    Returns:
        合并后的 dict，键名与 Layer2CAHCConfig 字段一致，
        可直接用于 Layer2ClusterStage 的 getattr 访问。
    """
    service = app_config.embedding.service
    # 通用默认值：排除 per_model 字段（外部 dict 不需要嵌套）
    base: dict[str, Any] = dict(app_config.layer2_cahc.model_dump(exclude={"per_model"}))

    overrides = app_config.layer2_cahc.per_model.get(service)

    if overrides is None:
        logger.info(
            "layer2_cahc.per_model 中没有 '%s' 的配置，使用通用默认值",
            service,
        )
        resolved = base
    else:
        override_dict: dict[str, Any] = overrides.model_dump(exclude_none=True)
        if override_dict:
            resolved = {**base, **override_dict}
            logger.info(
                "layer2_cahc resolved for service=%s: 覆盖 %s",
                service,
                sorted(override_dict.keys()),
            )
        else:
            resolved = base
            logger.info(
                "layer2_cahc.per_model[%s] 存在但所有字段为 None，使用通用默认值",
                service,
            )

    logger.info(
        "layer2_cahc resolved for service=%s: threshold=%s, "
        "min_merge_consistency=%s, global_post_merge_similarity=%s, "
        "low_conf_threshold=%s",
        service,
        resolved["threshold"],
        resolved["min_merge_consistency"],
        resolved["global_post_merge_similarity"],
        resolved["low_conf_threshold"],
    )
    return resolved
