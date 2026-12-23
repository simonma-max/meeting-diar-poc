"""
Pipeline 编排器（精简版）

按顺序调用各阶段，组装 MeetingResult。

数据流：
AudioInput -> denoise -> vad_silence_derivation -> three_level_split
    -> bridge_cache_builder -> moss_raw -> merge_adjacent_segments
    -> segment_embedding_extractor -> layer2_cluster
    -> bridge_validation -> final_merge_dedup
    -> correction -> minutes
    -> MeetingResult -> 产物落盘

追踪：
- 每个阶段执行记录到 SQLite（开始/结束/状态/耗时/输入输出指纹）
- 产物智能存储（小 JSON 入库 / 大产物走文件）
- 缓存命中检测：相同 audio_hash + config_hash + upstream_sig 跳过已执行阶段
- 断点续传：异常中断后自动恢复（cleanup_stale）
- 版本递增：--force 创建新版本 job（_v1, _v2...）

拆分后职责：
- pipeline.py: 编排器（run, run_dict, 结果组装, 产物落盘）
- orchestration/job_manager.py: Job 生命周期管理
- orchestration/stage_runner.py: 单阶段执行（缓存→执行→追踪→结果提取）
- orchestration/stage_registry.py: 阶段名字 → 类 + 配置段映射
- utils/metrics.py: 指标计算
- writers/lock.py: 文件锁封装
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import yaml

from meeting_minutes_agent.utils.performance import PerformanceTracker

if TYPE_CHECKING:
    from meeting_minutes_agent.storage.db import PipelineStore

from meeting_minutes_agent.config import AppConfig
from meeting_minutes_agent.orchestration.job_manager import JobManager
from meeting_minutes_agent.orchestration.stage_registry import STAGE_REGISTRY
from meeting_minutes_agent.orchestration.stage_runner import StageRunner
from meeting_minutes_agent.report_generator import ReportGenerator
from meeting_minutes_agent.schemas import AudioInput, MeetingMinutes, MeetingResult, SessionData
from meeting_minutes_agent.services.llm_service import LLMService
from meeting_minutes_agent.stages.common.correction import CorrectionStage
from meeting_minutes_agent.stages.common.denoise import DenoiseStage
from meeting_minutes_agent.stages.common.minutes import MinutesStage, TemplateRenderer
from meeting_minutes_agent.utils.ab_comparison import generate_ab_comparison
from meeting_minutes_agent.utils.audio_io import load_audio
from meeting_minutes_agent.utils.canary import route_canary
from meeting_minutes_agent.utils.hash_utils import (
    compute_content_hash,
    compute_file_hash,
)
from meeting_minutes_agent.utils.logging import get_logger
from meeting_minutes_agent.utils.media_utils import (
    extract_audio,
    is_audio,
    is_video,
    normalize_video,
)
from meeting_minutes_agent.utils.meeting_dir import (
    resolve_meeting_dir as resolve_meeting_dir_path,
)
from meeting_minutes_agent.utils.metrics import compute_metrics
from meeting_minutes_agent.utils.stage_trace import StageTrace
from meeting_minutes_agent.writers.lock import MeetingLock
from meeting_minutes_agent.writers.writer import OutputWriter, sanitize

# HAS_STORE 标记 DB store 是否可用（PipelineStore 已在 TYPE_CHECKING 中导入）
try:
    import meeting_minutes_agent.storage.db  # noqa: F401

    HAS_STORE = True
except ImportError:
    HAS_STORE = False

try:
    from meeting_minutes_agent.storage.speaker_store import SpeakerStore

    HAS_SPEAKER_STORE = True
except ImportError:
    HAS_SPEAKER_STORE = False

logger = get_logger(__name__)

# ================================================================
# AB 测试：StageSpec + stage_key 计算
# ================================================================

PIPELINE_VERSION: str = "v2.1.0"


@dataclasses.dataclass(frozen=True)
class StageSpec:
    """声明式阶段规格。

    Args:
        name: 阶段名（如 "segment_embedding_extractor"），与 STAGE_REGISTRY 键一致
        dir_name: 产物目录名（如 "05_embeddings"）
        depends_on: 上游阶段名列表
        variant_keys: 指纹随哪些配置键变化（空 = 共享；["embedding_model"] = 变体分叉）
        config_keys: 影响本阶段输出的配置键列表
        outputs: 本阶段产出的文件名列表
    """

    name: str
    dir_name: str
    depends_on: tuple[str, ...] = ()
    variant_keys: tuple[str, ...] = ()
    config_keys: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()


# meeting_moss_v2 管线 11 个阶段的声明式规格
# layer1_repair 和 local_speaker_embedding 已移除（Phase 4 重构）
STAGES: list[StageSpec] = [
    StageSpec(
        name="denoise",
        dir_name="00_denoise",
        depends_on=(),
        variant_keys=(),
        config_keys=(
            "denoise.enabled",
            "denoise.ab_test_enabled",
            "denoise.service_url",
            "denoise.timeout_sec",
            "denoise.fallback_to_original",
        ),
        outputs=("denoised.wav",),
    ),
    StageSpec(
        name="vad_silence_derivation",
        dir_name="01_vad",
        depends_on=("denoise",),
        variant_keys=(),
        config_keys=(
            "silero_vad.main_threshold",
            "silero_vad.min_speech_duration_ms",
            "silero_vad.min_silence_duration_ms",
        ),
        outputs=("vad_silence_points.json",),
    ),
    StageSpec(
        name="three_level_split",
        dir_name="02_split",
        depends_on=("vad_silence_derivation",),
        variant_keys=(),
        config_keys=(
            "split.target_len",
            "split.min_len",
            "split.max_len",
            "split.search_window",
            "split.prefer_silence_dur",
            "split.fallback_silence_dur",
            "split.hard_overlap",
            "silero_vad.min_silence_duration_ms",
        ),
        outputs=("split_points.json", "chunks.json"),
    ),
    StageSpec(
        name="bridge_cache_builder",
        dir_name="03_bridge",
        depends_on=("three_level_split",),
        variant_keys=(),
        config_keys=(
            "bridge.enabled",
            "bridge.compute_when_disabled",
            "bridge.window",
            "bridge.min_speech_dur",
            "bridge.min_voice_ratio",
            "bridge.reliability_guard_enabled",
        ),
        outputs=("bridge_cache.json",),
    ),
    StageSpec(
        name="moss_raw",
        dir_name="04_moss_raw",
        depends_on=("bridge_cache_builder",),
        variant_keys=("asr_model",),
        config_keys=(
            "moss.cli_path",
            "moss.model_path",
            "moss.backend",
            "moss.device",
            "moss.timeout_sec",
            "moss.n_ctx",
        ),
        outputs=("moss_raw_manifest.json",),
    ),
    StageSpec(
        name="merge_adjacent_segments",
        dir_name="04_merge_adjacent",
        depends_on=("moss_raw",),
        variant_keys=(),
        config_keys=("merge_adjacent_segments.max_gap", "merge_adjacent_segments.max_merged_duration"),
        outputs=("merged_segments.json",),
    ),
    StageSpec(
        name="segment_embedding_extractor",
        dir_name="05_embeddings",
        depends_on=("merge_adjacent_segments",),
        variant_keys=("embedding_model",),
        config_keys=(
            "embedding.service",
            "embedding.min_segment_duration",
            "embedding.independent_segment_min_duration",
            "embedding.direct_extract_min",
            "embedding.direct_extract_max",
            "embedding.split_target_duration",
            "embedding.silence_pad_ms",
            "embedding.rule3_min_independent",
            "embedding.rule3_span_ratio",
            "embedding.overlap_removal.enabled",
        ),
        outputs=(
            "local_speaker_aggregated.json",
            "short_speakers.json",
            "local_speaker_embeddings.npz",
            "local_speaker_index.json",
            "segment_embeddings.npz",
            "overlap_removal_debug.json",
        ),
    ),
    StageSpec(
        name="layer2_cluster",
        dir_name="06_layer2_cluster",
        depends_on=("segment_embedding_extractor",),
        variant_keys=("embedding_model",),
        config_keys=(
            "layer2_cahc.threshold",
            "layer2_cahc.linkage",
            "layer2_cahc.min_merge_consistency",
            "layer2_cahc.max_cluster_size_frac",
            "layer2_cahc.cannot_link",
            "layer2_cahc.low_conf_threshold",
            "layer2_cahc.global_post_merge_similarity",
            "layer2_cahc.expected_speaker_count",
            "layer2_cahc.fragment_duration_threshold",
            "layer2_cahc.fragment_merge_duration_threshold",
            "layer2_cahc.fragment_same_chunk_threshold",
            "layer2_cahc.fragment_merge_similarity_threshold",
            "layer2_cahc.min_low_conf_assignment_similarity",
            "embedding.service",
            "split.hard_overlap",
        ),
        outputs=("global_speaker_mapping.json", "global_clusters.json"),
    ),
    StageSpec(
        name="bridge_validation",
        dir_name="07_bridge_validation",
        depends_on=("layer2_cluster",),
        variant_keys=("embedding_model",),
        config_keys=(
            "bridge.enabled",
            "bridge.reliability_guard_enabled",
            "bridge.min_voice_ratio",
            "bridge.bridge_sim_merge_threshold",
            "bridge.bridge_sim_split_threshold",
            "bridge.cluster_sim_merge_threshold",
            "bridge.cluster_sim_split_threshold",
        ),
        outputs=("bridge_conflicts.json",),
    ),
    StageSpec(
        name="final_merge_dedup",
        dir_name="08_final",
        depends_on=("bridge_validation",),
        variant_keys=("embedding_model",),
        config_keys=(
            "output.fragment_duration_threshold",
            "bridge.enabled",
            "merge_adjacent_segments.max_gap",
            "layer2_cahc.fragment_merge_similarity_threshold",
        ),
        outputs=("final_transcript.json", "id_mapping_trace.json"),
    ),
    StageSpec(
        name="correction",
        dir_name="internal",
        depends_on=("final_merge_dedup",),
        variant_keys=("embedding_model",),
        config_keys=("llm.base_url", "llm.model_name", "llm.correction_enabled"),
        outputs=(),
    ),
    StageSpec(
        name="minutes",
        dir_name="internal",
        depends_on=("correction",),
        variant_keys=("embedding_model",),
        config_keys=("llm.base_url", "llm.model_name", "llm.minutes_enabled", "llm.stage8"),
        outputs=(),
    ),
]


def audio_hash(path: str | Path) -> str:
    """音频文件轻量指纹：(size, 前 1MB SHA-256)。

    避免读全 wav（可能几百 MB），用 (size, mtime) 或 sha1 前 1MB。

    Args:
        path: 音频文件路径

    Returns:
        16 hex char 指纹，格式 ``{size_hex}-{sha256[:16]}``
    """
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256()
    with p.open("rb") as f:
        h.update(f.read(1_048_576))  # 1 MB
    return f"{size:x}-{h.hexdigest()[:16]}"


def stage_key(spec: StageSpec, cfg: AppConfig, upstream_keys: dict[str, str], audio_hash_val: str) -> str:
    """计算阶段指纹。

    Args:
        spec: 阶段规格
        cfg: 全局配置
        upstream_keys: 上游阶段指纹 {stage_name: key}
        audio_hash_val: 音频文件轻量指纹

    Returns:
        12 hex char 指纹
    """
    payload: dict[str, Any] = {
        "stage": spec.name,
        "pipeline_ver": PIPELINE_VERSION,
        "config": _extract_config(cfg, spec.config_keys),
        "variant": {k: cfg.embedding.model_name if k == "embedding_model" else None for k in spec.variant_keys},
        "upstream": {d: upstream_keys[d] for d in spec.depends_on},
        "audio": audio_hash_val if not spec.depends_on else None,
    }
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def _extract_config(cfg: AppConfig, keys: tuple[str, ...]) -> dict[str, Any]:
    """从 AppConfig 提取指定配置键。

    支持点号分隔的嵌套键，如 ``"layer2_cahc.threshold"``。

    Args:
        cfg: 全局配置
        keys: 配置键列表，如 ``("layer2_cahc.threshold", "split.target_len")``

    Returns:
        {key_path: value}
    """
    result: dict[str, Any] = {}
    for key_path in keys:
        parts = key_path.split(".")
        obj: Any = cfg
        for part in parts:
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None:
            result[key_path] = obj
    return result


def reset_from_stage(
    session: SessionData,
    from_stage: str,
    stage_names: list[str],
    store: PipelineStore | None = None,
    job_key: str | None = None,
) -> SessionData:
    """从 ``from_stage`` 起重跑：清除下游 stage 完成状态并失效 DB stage_runs（--restart-from）。

    清除 ``session.stage_completed`` 中 ``from_stage`` 及之后所有 stage 并保存会话快照；
    若提供 store 与 job_key，同时删除对应 stage_runs 记录，使下游 stage 下次执行时
    重新计算 input_hash 并真实执行（而非缓存命中）。

    Args:
        session: 会话状态（单一真相源）
        from_stage: 起始 stage 功能名（含）
        stage_names: pipeline 完整 stage 功能名列表
        store: PipelineStore（可选，用于删除下游 stage_runs）
        job_key: job 标识（store 非空时用于定位 stage_runs）

    Returns:
        更新后的 session（stage_completed 已清除下游 stage）

    Raises:
        ValueError: ``from_stage`` 不在 ``stage_names`` 中
    """
    if from_stage not in stage_names:
        raise ValueError(f"Unknown stage: {from_stage}")
    downstream = stage_names[stage_names.index(from_stage) :]
    session.stage_completed -= set(downstream)
    session.save_snapshot()
    if store is not None and job_key:
        store.delete_stage_runs(job_key, downstream)
    logger.info("Restart from %s: cleared stages %s", from_stage, downstream)
    return session


class MeetingPipeline:
    """会议纪要 Pipeline 编排器"""

    def __init__(
        self,
        config: AppConfig,
        store: PipelineStore | None = None,
    ):
        self.cfg = config
        self.store = store
        self._audio_hash: str | None = None
        self._content_hash: str | None = None
        self._audio_path: str | None = None
        self.meta_input: dict | None = None
        self._meeting_dir: Path | None = None
        self._job_key: str | None = None
        self._skip_stages: set[str] = set()

        # 初始化 LLM 服务
        self.llm_service = LLMService(
            base_url=config.llm.base_url,
            model_name=config.llm.model_name,
            timeout_sec=config.llm.timeout_sec,
            max_retries=1,  # 最多重试 1 次，避免 LLM 服务不可用时无限挂起
        )

        # 声纹匹配基础设施（保留接口，当前管线不使用）
        self.speaker_store: SpeakerStore | None = None  # type: ignore[assignment]
        if self.store is not None and HAS_SPEAKER_STORE:
            self.speaker_store = SpeakerStore(self.store.conn)  # type: ignore[arg-type]

        # 初始化各阶段（模型在 __init__ 加载）
        _correction = CorrectionStage(config.llm, self.llm_service)
        _minutes = MinutesStage(config.llm, self.llm_service)
        self.stages = {
            "stage0": DenoiseStage(config.denoise),
            "stage7_5": _correction,
            "stage8": _minutes,
            # 别名：pipeline chain 中使用 stage_key（correction/minutes），
            # 但预实例化 dict 用内部名（stage7_5/stage8）
            "correction": _correction,
            "minutes": _minutes,
        }

        # 子模块
        self.job_manager = JobManager(store, config) if store else None
        self.stage_runner = StageRunner(config, store, self.stages)

        logger.info("Pipeline initialized with config: %s", config)

    # ================================================================
    # 公开接口
    # ================================================================

    # 第二段 stage 集合（用于 _filter_report_stages）
    # 包含新旧两种命名：correction/stage7_5、minutes/stage8
    REPORT_STAGES: ClassVar[set[str]] = {"correction", "minutes", "stage7_5", "stage8"}

    @property
    def meeting_dir(self) -> Path | None:
        """当前 meeting 的输出目录。

        Returns:
            Path，或 None（如果 pipeline 还没跑）
        """
        return self._meeting_dir

    def run(
        self,
        audio: AudioInput | str,
        meta_input: dict | None = None,
        speaker_map: dict | None = None,
        force: bool = False,
        skip_stages: set[str] | None = None,
        pipeline_type: str | None = None,
        # 两段式新增参数
        mode: str = "full",
        template: str | None = None,
        index: int | None = None,
        job_key: str | None = None,
        target_language: str | None = None,
        title: str | None = None,
        restart_from: str | None = None,
    ) -> MeetingResult:
        """
        运行 Pipeline。

        Args:
            audio: 音频文件路径或 AudioInput 对象
            meta_input: 外部传入的元信息
            speaker_map: speaker_id -> 真实姓名映射
            force: 是否强制重新处理
            skip_stages: 要跳过的阶段 key 集合
            pipeline_type: 指定 pipeline 类型
            mode: 运行模式
                - "full": 完整链路（默认，向后兼容）
                - "asr": 只跑第一段（音频→文字）
                - "report": 只跑第二段（文字→报告）
                - "srt": 独立生成 SRT 字幕（视频/音频 → SRT）
            template: 报告模板名（只在 report 有效，默认用 config 默认模板）
            index: transcription 序号（1=最新，只在 report 有效）
            job_key: 精确 job_key（只在 report 有效）
            target_language: 字幕翻译目标语言（如 "zh"、"en"，只在 srt 有效）

        Returns:
            完整的 MeetingResult
        """
        # 1. 参数校验
        self._validate_mode_args(mode, force, job_key, template)

        # 1. 分发
        if mode == "full":
            return self._run_full(
                audio,
                meta_input,
                speaker_map,
                force,
                skip_stages,
                pipeline_type,
                template,
                restart_from,
            )
        elif mode == "asr":
            return self._run_asr(audio, meta_input, force, skip_stages, pipeline_type, restart_from)
        elif mode == "report":
            return self._run_report(job_key, template, index, audio, meta_input, skip_stages)
        elif mode == "srt":
            return self._run_srt(audio, meta_input, force, skip_stages, target_language, title)
        else:
            raise ValueError(f"未知 mode: {mode}，可选: full, asr, report, srt")

    def _validate_mode_args(
        self,
        mode: str,
        force: bool,
        job_key: str | None,
        template: str | None,
    ) -> None:
        """参数校验"""
        if force and mode == "report":
            raise ValueError(f"--force 在 {mode} 模式下无效")

        if template:
            available = self.cfg.report_templates.available
            if template not in available:
                options = "\n".join(f"  - {k}     ({v.description})" for k, v in available.items())
                raise ValueError(f"模板 '{template}' 不存在。\n可用模板：\n{options}")

    def _run_full(
        self,
        audio: AudioInput | str,
        meta_input: dict | None,
        speaker_map: dict | None,
        force: bool,
        skip_stages: set[str] | None,
        pipeline_type: str | None,
        template: str | None,
        restart_from: str | None = None,
    ) -> MeetingResult:
        """完整链路模式：音频→文字→报告（一次事务）"""
        # 1. AB Test 分发（如果 pipeline_type 未指定）
        if pipeline_type is not None:
            return self._run_single(
                audio, meta_input, speaker_map, force, skip_stages, pipeline_type, restart_from=restart_from
            )

        ab_cfg = self.cfg.ab_test
        if ab_cfg.dual_produce.enabled:
            return self._run_dual_produce(audio, meta_input, force, skip_stages)

        resolved_type = self._resolve_pipeline_type(
            self._content_hash if hasattr(self, "_content_hash") else None,
            ab_cfg,
        )
        return self._run_single(
            audio, meta_input, speaker_map, force, skip_stages, resolved_type, restart_from=restart_from
        )

    def setup_pipeline_run(
        self,
        audio_path: Path | str,
        meta_input: dict | None,
        *,
        force: bool = False,
        pipeline_type: str = "meeting_moss_v2",
    ) -> tuple[str, Path, SessionData]:
        """建立一次 pipeline 运行：创建/获取 job_key + 解析 meeting_dir + 载入会话状态。

        ``force=True`` 时新建会话（跳过快照载入）；否则尝试从 meeting_dir 载入
        已有快照（断点续传），不存在则新建。

        Args:
            audio_path: 音频文件路径
            meta_input: 会议元数据
            force: 是否强制重跑（新建会话）
            pipeline_type: pipeline 类型

        Returns:
            (job_key, meeting_dir, session)
        """
        assert self.job_manager is not None
        job_key = self.job_manager.setup_job(str(audio_path), meta_input, force=force, pipeline_type=pipeline_type)
        self._job_key = job_key
        _audio_stem = Path(audio_path).stem
        meeting_dir = resolve_meeting_dir_path(_audio_stem, job_key, self.cfg.paths.outputs_root)
        if force:
            session = SessionData(job_key=job_key, meeting_dir=meeting_dir, audio_path=Path(audio_path))
        else:
            loaded = SessionData.load_snapshot(meeting_dir)
            session = (
                loaded
                if loaded is not None
                else SessionData(job_key=job_key, meeting_dir=meeting_dir, audio_path=Path(audio_path))
            )
        return job_key, meeting_dir, session

    def _run_asr(
        self,
        audio: AudioInput | str,
        meta_input: dict | None,
        force: bool,
        skip_stages: set[str] | None,
        pipeline_type: str | None,
        restart_from: str | None = None,
    ) -> MeetingResult:
        """只跑第一段：音频→文字，产出 transcription + transcript.md"""
        # 确定 pipeline_type
        if pipeline_type is None:
            pipeline_type = (
                self.cfg.ab_test.dual_produce.flows[0].pipeline_type
                if self.cfg.ab_test.dual_produce.flows
                else "meeting_moss_v2"
            )

        # 1. 准备 context（复用 _run_single 的前半部分）
        audio, audio_path = self._load_audio(audio)
        self._audio_hash = compute_file_hash(audio_path)
        self._content_hash = compute_content_hash(audio_path)
        self._audio_path = audio_path
        self.meta_input = meta_input
        self._skip_stages = set(skip_stages) if skip_stages else set()
        self._global_start = time.time()

        logger.info("Pipeline asr start (type=%s): %s", pipeline_type, audio_path)

        # 2. Job 管理 + 会话状态（单一真相源）
        job_key: str | None = None
        meeting_dir: Path | None = None
        session: SessionData | None = None
        trace: StageTrace | None = None
        if self.store is not None:
            job_key, meeting_dir, session = self.setup_pipeline_run(
                audio_path, meta_input, force=force, pipeline_type=pipeline_type
            )
            internal_dir = meeting_dir / "internal"
            trace = StageTrace(internal_dir)
            self.stage_runner.trace = trace

        # 3. 构造 context
        context: dict[str, Any] = {
            "job_key": job_key,
            "audio": audio,
            "audio_path": audio_path,
            "audio_stem": Path(audio_path).stem,
            "audio_hash": self._audio_hash,
            "meta": meta_input or {},
            "speaker_map": None,
            "speaker_store": self.speaker_store,
            "meeting_dir": meeting_dir,
            "_session": session,
            "_stage_name_map": {k: v[0] for k, v in STAGE_REGISTRY.items()},
            "_pipeline_type": pipeline_type,
            "force": force,
        }

        # 3.5. --restart-from：清除 from_stage 及下游 stage 完成状态 + DB stage_runs
        if restart_from and session is not None:
            _type_cfg = self.cfg.pipeline_types.get(pipeline_type)
            if _type_cfg is None:
                logger.warning("--restart-from=%s 忽略：未知 pipeline_type=%s", restart_from, pipeline_type)
            else:
                session = reset_from_stage(session, restart_from, _type_cfg.stages, store=self.store, job_key=job_key)

        # 4. 跑第一段（audio→文字）：运行到 pipeline 中 minutes 之前的最后一个 stage
        # meeting_moss_v2:  ... → final_merge_dedup → correction → minutes → 结束于 final_merge_dedup
        type_cfg = self.cfg.pipeline_types.get(pipeline_type)
        asr_target: str | None = None
        if type_cfg:
            asr_target = getattr(type_cfg, "asr_target", None)
        if asr_target:
            _target_stage = asr_target
        elif type_cfg:
            _target_stage = type_cfg.stages[-1]  # minutes
            for _i, _s in enumerate(type_cfg.stages):
                if _s == _target_stage and _i > 0:
                    _target_stage = type_cfg.stages[_i - 1]
                    break
        else:
            _target_stage = "binding"
        try:
            self._run_stages_until(context, pipeline_type, _target_stage)
        except Exception as e:
            if job_key and self.job_manager:
                self.job_manager.fail_job(job_key, str(e))
            raise

        # 5. 缓存命中时，从 DB transcription 恢复 sentences / transcribed_segments
        self._restore_context_from_transcription(context, job_key)

        # 5.5. 如果 sentences 仍为空且有 sentence_info（上游阶段返回 raw dicts），转换为 Sentence
        if not context.get("sentences"):
            _sentence_info = context.get("sentence_info")
            if _sentence_info:
                from meeting_minutes_agent.schemas import Sentence

                context["sentences"] = [
                    Sentence(
                        speaker_id=str(item.get("spk", "")),
                        start=float(item.get("start", 0)),
                        end=float(item.get("end", 0)),
                        text=str(item.get("text", "")),
                    )
                    for item in _sentence_info
                ]

        # 6. 写 transcription 到 DB
        self._save_transcription(context)

        # 7. 写所有不依赖 LLM 的产物
        self._write_transcript_only(context)

        # 6.5 写 00_meta/ 元数据目录
        total_time = time.time() - self._global_start
        self._write_meta(meeting_dir, context, total_time)

        # 7. 组装结果
        result = self._build_result(context)

        # 8. 完成 job
        if job_key and self.job_manager:
            self.job_manager.finish_job(job_key)

        # 同步 meeting_dir 到实例属性（供 main.py 质量报告使用）
        self._meeting_dir = meeting_dir

        if trace is not None:
            trace.path.parent.mkdir(parents=True, exist_ok=True)
            trace.flush()

        logger.info(
            "Pipeline asr complete (type=%s): %.2fs total",
            pipeline_type,
            total_time,
        )
        return result

    def _run_report(
        self,
        job_key: str | None,
        template: str | None,
        index: int | None,
        audio: AudioInput | str,
        meta_input: dict | None,
        skip_stages: set[str] | None,
    ) -> MeetingResult:
        """只跑第二段：从 DB 读 transcription，生成报告"""
        store = self.store
        if not store:
            raise RuntimeError("--mode report 需要启用 DB store")

        # 1. 解析 job_key
        if job_key is None:
            content_hash = compute_content_hash(audio) if isinstance(audio, str) else None
            if content_hash:
                records = store.list_transcriptions_by_audio(content_hash)
                if not records:
                    raise ValueError(f"音频 {audio} 没有 transcription 记录，请先跑 --mode asr")
                if index is not None:
                    if index < 1 or index > len(records):
                        raise ValueError(f"--index 超出范围 [1, {len(records)}]")
                    job_key = records[index - 1]["job_key"]
                else:
                    job_key = records[0]["job_key"]
            else:
                raise ValueError("report 模式需要提供 audio_path 或 job_key")

        assert job_key is not None

        # 2. 读 transcription
        record = store.get_transcription(job_key)
        if not record:
            raise ValueError(f"job {job_key} 没有 transcription 数据")

        # 3. 从 DB 加载到 context
        pipeline_type = record["pipeline_type"]
        sentences_raw = json.loads(record["sentences_json"])
        # 反序列化：DB 中为 dict 列表，下游 stage 需要 Sentence 对象
        sentences = self.stage_runner._reconstruct_sentences(sentences_raw)
        speaker_map_raw = json.loads(record["speaker_map_json"] or "{}")
        meta = json.loads(record["meta_json"])

        meeting_dir = self._resolve_meeting_dir(record)

        # 4. 过滤第二段 stage
        type_cfg = self.cfg.pipeline_types[pipeline_type]
        report_stages = self._filter_report_stages(type_cfg.stages)
        if not report_stages:
            raise ValueError(f"pipeline_type {pipeline_type} 没有第二段 stage")

        # 5. 构造 context
        self._skip_stages = set(skip_stages) if skip_stages else set()
        self._global_start = time.time()
        self.meta_input = meta_input

        job_row = store.get_job(job_key)
        context: dict[str, Any] = {
            "job_key": job_key,
            "sentences": sentences,
            "speaker_map": speaker_map_raw if speaker_map_raw else None,
            "meta": meta,
            "audio_stem": job_row["audio_stem"] if job_row else None,
            "meeting_dir": meeting_dir,
            "_stage_name_map": {k: v[0] for k, v in STAGE_REGISTRY.items()},
            "_pipeline_type": pipeline_type,
        }

        # 6. 跑第二段
        try:
            self._run_report_stages(context, report_stages)
        except Exception as e:
            if self.job_manager:
                self.job_manager.fail_job(job_key, str(e))
            raise

        # 7. 写 report
        self._write_report(context, template)

        # 8. 组装结果
        result = self._build_result(context)

        # 9. 完成 job
        if self.job_manager:
            self.job_manager.finish_job(job_key)

        total_time = time.time() - self._global_start
        logger.info(
            "Pipeline report complete (type=%s): %.2fs total",
            pipeline_type,
            total_time,
        )
        return result

    def _run_srt(
        self,
        audio: AudioInput | str,
        meta_input: dict | None,
        force: bool,
        skip_stages: set[str] | None,
        target_language: str | None,
        title: str | None = None,
    ) -> MeetingResult:
        """独立生成 SRT 字幕（视频/音频 → SRT）

        流程（对齐 SRT 产物落盘规范）：
        1. 输入校验（视频继续，音频需 --force）
        2. 规范化媒体（视频转 mp4）
        3. 提取音频（16kHz 单声道）
        4. 计算 content_hash（基于提取的音频）
        5. 查找已有 transcription（复用或首次）
        6. 纠错（避免重复）
        7. 生成 SRT（output/subtitles/）
        8. 返回 MeetingResult

        Args:
            audio: 输入视频或音频文件路径
            meta_input: 元信息
            force: 是否强制重新处理
            skip_stages: 要跳过的阶段
            target_language: 翻译目标语言
            title: transcription 标题（可选，默认用文件名）

        Returns:
            MeetingResult（包含 sentences）
        """
        store = self.store
        if not store:
            raise RuntimeError("--mode srt 需要启用 DB store")
        assert self.job_manager is not None

        # 1. 输入校验：音频需要 --force
        audio_path_str = audio if isinstance(audio, str) else str(audio)
        input_path = Path(audio_path_str)
        if is_audio(input_path) and not force:
            raise ValueError(
                f"音频文件 {input_path} 需要 --force 参数才能生成 SRT。音频输入视为非标准流程，请确认是否继续。"
            )
        if is_audio(input_path):
            logger.warning("音频输入生成 SRT：请确认音频格式与采样率符合要求")

        # 2. 准备临时工作目录
        import shutil
        import tempfile

        work_dir = Path(tempfile.mkdtemp(prefix="srt_"))
        try:
            # 3. 媒体处理
            process_path: Path = input_path
            if is_video(input_path):
                process_path = Path(normalize_video(input_path, work_dir))
                logger.info("Video normalized: %s", process_path)

            # 4. 提取音频
            wav_path = extract_audio(process_path, work_dir)
            logger.info("Audio extracted: %s", wav_path)

            # 5. 加载音频 + 计算哈希
            audio_obj, _ = self._load_audio(str(wav_path))
            self._audio_hash = compute_file_hash(str(wav_path))
            self._content_hash = compute_content_hash(str(wav_path))
            self._audio_path = str(wav_path)
            self.meta_input = meta_input
            self._skip_stages = set(skip_stages) if skip_stages else set()
            self._global_start = time.time()

            # 6. 确定标题
            if title:
                meta_title = title
            else:
                meta_title = input_path.stem

            # 7. Job 管理（基础，用于记录）
            base_meta: dict[str, Any] = {"title": meta_title}
            job_key = self.job_manager.setup_job(
                str(wav_path),
                base_meta,
                force=force,
                pipeline_type="media_srt",
            )
            self._job_key = job_key

            # ============ 场景分流：复用 vs 首次 ============

            # 8. 查找已有 transcription（按 content_hash，不区分 pipeline_type）
            existing = store.list_transcriptions_by_audio(self._content_hash)
            if existing and not force:
                # ===== 场景 A：复用已有 transcription =====
                latest_record = existing[0]
                logger.info("场景 A：复用已有 transcription: %s", latest_record["job_key"])
                sentences_raw = json.loads(latest_record["sentences_json"])
                sentences = self.stage_runner._reconstruct_sentences(sentences_raw)
                meta = json.loads(latest_record["meta_json"])
                speaker_map = json.loads(latest_record["speaker_map_json"] or "{}") or {}
                pipeline_type = latest_record["pipeline_type"]

                # 复用已有 meeting_dir
                meeting_dir = self._resolve_meeting_dir(latest_record)
                internal_dir = meeting_dir / "internal"
                trace = StageTrace(internal_dir)
                self.stage_runner.trace = trace

                # 纠错检查
                correction_enabled = self.cfg.llm.correction_enabled if self.cfg.llm is not None else False
                if correction_enabled and sentences:
                    has_correction = any(s.text_original for s in sentences)
                    if not has_correction:
                        logger.info("场景 A：补跑纠错（未纠错过）")
                        CorrectionStage(self.cfg.llm, self.llm_service).run(sentences)
                    else:
                        logger.info("场景 A：已有纠错记录，跳过纠错")
            else:
                # ===== 场景 B/C：首次生成（或 --force 重跑） =====
                pipeline_type = "media_srt"

                # 计算 media_srt 的 job_key（含 --force 版本号）
                job_key = self._resolve_job_key_for_media_srt(self._content_hash or "", force, store)
                self._job_key = job_key

                # 推导 meeting_dir
                _srt_audio_stem = Path(wav_path).stem
                meeting_dir = resolve_meeting_dir_path(_srt_audio_stem, job_key, self.cfg.paths.outputs_root)
                internal_dir = meeting_dir / "internal"
                internal_dir.mkdir(parents=True, exist_ok=True)
                trace = StageTrace(internal_dir)
                self.stage_runner.trace = trace

                # 保存音频到 input/audio.wav
                final_audio = meeting_dir / "input" / "audio.wav"
                final_audio.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(wav_path), str(final_audio))
                logger.info("Audio saved: %s", final_audio)

                # 自动生成 meta.yaml（只含 type + title）
                meta_yaml = {
                    "type": "media_srt",
                    "title": meta_title,
                }
                meta_yaml_path = meeting_dir / "meta.yaml"
                import yaml as pyyaml

                meta_yaml_path.write_text(
                    pyyaml.dump(meta_yaml, allow_unicode=True, default_flow_style=False),
                    encoding="utf-8",
                )
                logger.info("meta.yaml auto-generated: %s", meta_yaml_path)

                # 跑 asr（至 correction）
                context_prep: dict[str, Any] = {
                    "job_key": job_key,
                    "audio": audio_obj,
                    "audio_path": str(wav_path),
                    "audio_hash": self._audio_hash,
                    "meta": base_meta,
                    "speaker_map": None,
                    "speaker_store": self.speaker_store,
                    "meeting_dir": meeting_dir,
                    "_stage_name_map": {k: v[0] for k, v in STAGE_REGISTRY.items()},
                    "_pipeline_type": pipeline_type,
                    "force": force,
                }

                try:
                    # 使用 meeting_moss_v2 作为实际执行的 pipeline type（media_srt 仅用于 job_key）
                    self._run_stages_until(context_prep, "meeting_moss_v2", "correction")
                except Exception as e:
                    if job_key and self.job_manager:
                        self.job_manager.fail_job(job_key, str(e))
                    raise

                self._save_transcription(context_prep)

                # 如果 sentences 仍为空且有 sentence_info，转换为 Sentence
                if not context_prep.get("sentences"):
                    _si = context_prep.get("sentence_info")
                    if _si:
                        from meeting_minutes_agent.schemas import Sentence

                        context_prep["sentences"] = [
                            Sentence(
                                speaker_id=str(item.get("spk", "")),
                                start=float(item.get("start", 0)),
                                end=float(item.get("end", 0)),
                                text=str(item.get("text", "")),
                            )
                            for item in _si
                        ]
                sentences = context_prep.get("sentences", [])
                meta = context_prep.get("meta", base_meta)
                speaker_map = context_prep.get("speaker_map") or {}

                # 纠错（避免重复）
                correction_enabled = self.cfg.llm.correction_enabled if self.cfg.llm is not None else False
                if correction_enabled and sentences:
                    has_correction = any(s.text_original for s in sentences)
                    if not has_correction:
                        logger.info("场景 B/C：补跑纠错（未纠错过）")
                        CorrectionStage(self.cfg.llm, self.llm_service).run(sentences)
                    else:
                        logger.info("场景 B/C：已有纠错记录，跳过纠错")

            # 9. 构造 context
            context: dict[str, Any] = {
                "job_key": job_key,
                "sentences": sentences,
                "speaker_map": speaker_map,
                "meta": meta,
                "meeting_dir": meeting_dir,
                "_stage_name_map": {k: v[0] for k, v in STAGE_REGISTRY.items()},
                "_pipeline_type": pipeline_type,
            }

            # 10. 写 SRT 字幕
            self._write_subtitles(context, target_language=target_language)

            # 11. 组装结果
            result = self._build_result(context)

            # 12. 完成 job
            self.job_manager.finish_job(job_key)
            trace.flush()

            total_time = time.time() - self._global_start
            logger.info(
                "Pipeline srt complete: %.2fs total, %d sentences",
                total_time,
                len(sentences),
            )
            return result
        finally:
            # 清理临时文件
            shutil.rmtree(work_dir, ignore_errors=True)

    def _filter_report_stages(self, stages: list[str]) -> list[str]:
        """从完整 stage 列表里过滤出第二段的 stage"""
        return [s for s in stages if s in self.REPORT_STAGES]

    def _restore_context_from_transcription(self, context: dict, job_key: str | None) -> None:
        """恢复 ASR 模式下的 sentences / transcribed_segments。

        ASR 模式在 final_merge_dedup 处终止，correction 不执行，因此没有任何 stage
        设置 context["sentences"] / context["transcribed_segments"]。final_merge_dedup
        的产物落在 session.final_segments（list[Sentence]，本次 run 的单一事实来源）。
        本方法在缺失时从 final_segments 派生，保证 _save_transcription 与 _build_result
        读到正确句数。

        优先级：session.final_segments（本次 run 产物）> DB transcription（缓存命中 / 历史 run）。
        """
        # 1. 恢复 sentences（仅当缺失时）
        sentences = context.get("sentences")
        if not sentences:
            # 优先：session.final_segments（final_merge_dedup 产物，list[Sentence]）
            session = context.get("_session")
            session_final = getattr(session, "final_segments", None) if session is not None else None
            if session_final:
                sentences = list(session_final)
                context["sentences"] = sentences
                logger.info(
                    "Restored %d sentences from session.final_segments (ASR mode, correction skipped)",
                    len(sentences),
                )
            elif self.store and job_key:
                # 回退：DB transcription（缓存命中 / 历史 run）
                # 用 content_hash 查找最新 transcription（兼容 versioned job_key）
                audio_hash = context.get("audio_hash", "")
                existing = self.store.list_transcriptions_by_audio(audio_hash)
                if existing:
                    record = existing[0]  # 按 created_at DESC 排序，取最新
                    sentences_raw = json.loads(record["sentences_json"])
                    sentences = self.stage_runner._reconstruct_sentences(sentences_raw)
                    if sentences:
                        context["sentences"] = sentences
                        logger.info(
                            "Restored %d sentences from DB transcription (cache-hit fallback, job_key=%s)",
                            len(sentences),
                            record["job_key"],
                        )
            if not sentences:
                sentences = []

        # 2. 重建 transcribed_segments（从 sentences 派生，而非从未设置的 final_transcript）
        if not context.get("transcribed_segments"):
            sentences = context.get("sentences") or []
            if sentences:
                from meeting_minutes_agent.schemas import Sentence, TranscribedSegment

                segments: list[TranscribedSegment] = []
                for s in sentences:
                    if isinstance(s, Sentence):
                        segments.append(
                            TranscribedSegment(
                                speaker_id=s.speaker_id,
                                start=s.start,
                                end=s.end,
                                text=s.text or "",
                                language=None,
                                confidence=s.confidence,
                            )
                        )
                    else:
                        segments.append(
                            TranscribedSegment(
                                speaker_id=s.get("global_speaker") or s.get("speaker_id"),
                                start=s.get("start"),
                                end=s.get("end"),
                                text=s.get("text", "") or "",
                                language=s.get("language"),
                                confidence=s.get("confidence"),
                            )
                        )
                context["transcribed_segments"] = segments
                logger.info(
                    "Reconstructed %d transcribed_segments from sentences",
                    len(segments),
                )

    def _save_transcription(self, context: dict) -> None:
        """写 transcription 到 DB（在 binding 阶段后调用）"""
        if not self.store:
            return

        job_key = context["job_key"]
        sentences = context.get("sentences", [])
        speaker_map = context.get("speaker_map") or {}
        meta = context.get("meta", {})
        pipeline_type = context.get("_pipeline_type", "meeting_moss_v2")

        # 解析 audio_version 从 job_key
        parts = job_key.split("_v")
        audio_version = 0
        if len(parts) > 1:
            try:
                audio_version = int(parts[1])
            except ValueError:
                audio_version = 0

        self.store.save_transcription(
            job_key=job_key,
            audio_content_hash=self._content_hash or "",
            pipeline_type=pipeline_type,
            audio_version=audio_version,
            sentences=sentences,
            speaker_map=speaker_map,
            meta=meta,
        )
        logger.info(
            "Transcription saved: %s (%d sentences)",
            job_key,
            len(sentences),
        )

    def _resolve_meeting_dir(self, record: dict) -> Path:
        """从 transcription record 推导 meeting_dir（audio_stem + job_key，扁平布局）"""
        job_key = record["job_key"]
        row = self.store.get_job(job_key) if self.store else None
        audio_stem = (row["audio_stem"] if row else None) or "未命名会议"
        return resolve_meeting_dir_path(audio_stem, job_key, self.cfg.paths.outputs_root)

    def _resolve_job_key_for_media_srt(self, content_hash: str, force: bool, store: PipelineStore) -> str:
        """计算 media_srt 的 job_key（含 --force 版本号递增）

        Args:
            content_hash: 音频 content_hash（8 字符 hex）
            force: 是否强制新建版本
            store: 持久化存储（保证非 None）

        Returns:
            job_key，如 abc12345_media_srt 或 abc12345_media_srt_v1
        """
        existing = store.find_jobs_by_content_hash(content_hash, pipeline_type="media_srt")

        if not existing:
            version = 0
        elif not force:
            # 非 force，复用最新
            latest = max(existing, key=lambda j: j["audio_version"])
            return latest["job_key"]
        else:
            # force，新建下一版
            version = max(j["audio_version"] for j in existing) + 1

        job_key = f"{content_hash}_media_srt"
        if version > 0:
            job_key += f"_v{version}"
        return job_key

    def _run_stages_until(
        self,
        context: dict,
        pipeline_type: str,
        target_stage: str,
    ) -> None:
        """从 config 读取 stages 列表，执行到 target_stage（包含）"""
        doc_type = pipeline_type

        if doc_type not in self.cfg.pipeline_types:
            raise ValueError(f"未知的 pipeline 类型: {doc_type}")

        type_cfg = self.cfg.pipeline_types[doc_type]
        reached_target = False

        # 初始化阶段执行追踪列表（与 _run_stages 一致）
        stage_executions: list[dict[str, Any]] = []
        context["_stage_executions"] = stage_executions

        # 将完整配置放入 context，供需要 embedding 等顶层配置的 stage 使用
        context["_config"] = self.cfg

        for stage_key in type_cfg.stages:
            if stage_key in self._skip_stages:
                logger.info("跳过阶段: %s", stage_key)
                stage_executions.append(
                    {
                        "stage_key": stage_key,
                        "status": "skipped",
                        "duration_ms": 0,
                    }
                )
                continue

            # denoise 禁用时跳过（避免缓存 artifact 中 AudioInput 被序列化为 dict）
            if stage_key == "denoise":
                denoise_cfg = getattr(self.cfg, "denoise", None)
                if denoise_cfg and not getattr(denoise_cfg, "enabled", False):
                    logger.info("跳过阶段: %s (disabled)", stage_key)
                    stage_executions.append(
                        {
                            "stage_key": stage_key,
                            "status": "skipped",
                            "duration_ms": 0,
                        }
                    )
                    continue

            # 到达 target 后停止（若 target 被 skip，则标记 reached 但不 break，继续执行后续 stage）
            if stage_key == target_stage:
                reached_target = True
                if target_stage in self._skip_stages:
                    logger.info(
                        "目标阶段 %s 在 skip_stages 中，标记已到达但不执行，继续后续阶段",
                        target_stage,
                    )
                    continue
                # 执行 target stage
                stage_name, _, config_key = STAGE_REGISTRY[stage_key]
                config_section = self._get_config_section(config_key)
                context["_current_stage_key"] = stage_key
                self.stage_runner.run_stage(
                    context=context,
                    stage_key=stage_key,
                    stage_name=stage_name,
                    config_section=config_section,
                )
                self._record_stage_success(stage_executions, stage_key, stage_name)
                logger.info("到达目标阶段: %s，第一段完成", target_stage)
                break

            # 执行 target 之前的 stage
            stage_name, _, config_key = STAGE_REGISTRY[stage_key]
            config_section = self._get_config_section(config_key)
            context["_current_stage_key"] = stage_key
            self.stage_runner.run_stage(
                context=context,
                stage_key=stage_key,
                stage_name=stage_name,
                config_section=config_section,
            )
            self._record_stage_success(stage_executions, stage_key, stage_name)

        if not reached_target:
            # 若 target_stage 在 pipeline stages 中但被 skip，也算有效
            if pipeline_type and pipeline_type in self.cfg.pipeline_types:
                stage_keys_in_pipeline = self.cfg.pipeline_types[pipeline_type].stages
                if target_stage in stage_keys_in_pipeline and target_stage in self._skip_stages:
                    logger.info("目标阶段 %s 在 pipeline 中但被 skip，视为有效", target_stage)
                    reached_target = True
            if not reached_target:
                raise ValueError(f"target_stage '{target_stage}' 不在 pipeline stages 中")

    @staticmethod
    def _record_stage_success(
        stage_executions: list[dict[str, Any]],
        stage_key: str,
        stage_name: str,
        duration_ms: int = 0,
    ) -> None:
        """追加 success 追踪记录（若 stage_runner 已记录 cache_hit 则跳过，避免重复计数）。"""
        if (
            stage_executions
            and stage_executions[-1].get("stage_key") == stage_key
            and stage_executions[-1].get("status") == "cache_hit"
        ):
            return
        stage_executions.append(
            {
                "stage_key": stage_key,
                "stage_name": stage_name,
                "status": "success",
                "duration_ms": duration_ms,
            }
        )

    def _run_report_stages(
        self,
        context: dict,
        report_stages: list[str],
    ) -> None:
        """跑第二段 stage（correction + minutes）"""
        for stage_key in report_stages:
            if stage_key in self._skip_stages:
                logger.info("跳过阶段: %s", stage_key)
                continue

            stage_name, _, config_key = STAGE_REGISTRY[stage_key]
            config_section = self._get_config_section(config_key)
            context["_current_stage_key"] = stage_key
            self.stage_runner.run_stage(
                context=context,
                stage_key=stage_key,
                stage_name=stage_name,
                config_section=config_section,
            )

    def _write_transcript_only(self, context: dict) -> None:
        """写入所有不依赖 LLM 的产物（transcript.md / raw_transcript.md / segments.json / metrics.json）。

        与 _finalize 中的 write_transcript() 保持一致，不写 report / summary / timeline。
        """
        sentences = context.get("sentences", [])
        if not sentences:
            return

        meeting_dir = context.get("meeting_dir")
        if not meeting_dir:
            return

        vad_segments = context.get("vad_segments", [])
        speaker_segments = context.get("speaker_segments", [])
        attributed_segments = context.get("attributed_segments", [])
        transcribed_segments = context.get("transcribed_segments", [])

        metrics = compute_metrics(
            context,
            vad_segments,
            speaker_segments,
            attributed_segments,
            transcribed_segments,
            sentences,
        )

        writer = OutputWriter(self.cfg.paths.outputs_root)
        writer.write_transcript(
            meeting_dir=meeting_dir,
            sentences=sentences,
            transcribed_segments=transcribed_segments,
            metrics=metrics,
            audio_stem=context.get("audio_stem"),
        )

    def _write_report(
        self,
        context: dict,
        template: str | None,
    ) -> None:
        """写 report.md（第二段完成后）"""
        sentences = context.get("sentences", [])
        meeting_dir = context.get("meeting_dir")
        if not meeting_dir:
            return

        # 获取 report markdown（stage8 已产出）
        report = context.get("report")
        if not report:
            # 如果没有 report 对象，用 transcript 代替
            from meeting_minutes_agent.utils.transcript_renderer import (
                render_transcript,
            )

            markdown = render_transcript(sentences, {"title": context.get("audio_stem") or "会议记录"})
        else:
            renderer = TemplateRenderer()
            markdown = renderer.render(report)

        # 确定模板名
        template_key = template or self.cfg.report_templates.default

        # 写入 reports/{template_key}/{title}_report.md
        title = sanitize(context.get("audio_stem") or "未命名会议")
        writer = OutputWriter(self.cfg.paths.outputs_root)
        writer.write_report(
            meeting_dir=meeting_dir,
            template_key=template_key,
            markdown=markdown,
            title=title,
        )

    def _write_subtitles(
        self,
        context: dict,
        target_language: str | None = None,
    ) -> None:
        """写 SRT 字幕文件（对齐 SRT 产物落盘规范）

        生成文件：
        - original.srt — 原文（总是生成）
        - {target}.srt — 翻译（translation.enabled=true 时）
        - bilingual.srt — 双语（translation.enabled=true 时）

        Args:
            context: Pipeline 上下文，包含 sentences、meta、meeting_dir
            target_language: 目标语言代码（如 "zh"），仅 translation 需要
        """
        # 1. 检查 subtitles.enabled
        if not self.cfg.subtitles.enabled:
            logger.info("Subtitles disabled in config, skipping")
            return

        sentences = context.get("sentences", [])
        if not sentences:
            logger.info("No sentences available for subtitle generation")
            return

        meeting_dir = context.get("meeting_dir")
        if not meeting_dir:
            logger.info("No meeting_dir in context, skipping subtitle output")
            return

        # 2. 确定翻译目标语言
        tgt_lang = target_language or self.cfg.subtitles.translation.target_language
        translation_enabled = self.cfg.subtitles.translation.enabled

        # 3. 渲染原文字幕（original.srt）— 总是生成
        from meeting_minutes_agent.utils.srt_renderer import render_srt

        original_srt = render_srt(sentences, mode="monolingual")
        subtitle_dir = meeting_dir / "output" / "subtitles"
        subtitle_dir.mkdir(parents=True, exist_ok=True)
        (subtitle_dir / "original.srt").write_text(original_srt, encoding="utf-8")
        logger.info("original.srt written: %s", subtitle_dir / "original.srt")

        # 4. 如果翻译未开启，直接返回
        if not translation_enabled:
            return

        # 5. 执行翻译（源语言用 config.language.source）
        src_lang = self.cfg.language.source
        if src_lang == "auto":
            logger.info("源语言为 auto，跳过翻译（translate_batch 需要显式源语言）")
            return
        logger.info("Using source language from config: %s", src_lang)

        from meeting_minutes_agent.services.translate_service import (
            translate_batch,
        )

        max_workers = self.cfg.llm.max_workers
        timeout_sec = self.cfg.llm.timeout_sec
        translate_batch(
            sentences,
            source_language=src_lang,
            target_language=tgt_lang,
            llm_service=self.llm_service,
            max_workers=max_workers,
            timeout_sec=timeout_sec,
        )

        # 6. 翻译字幕（{target}.srt）
        translated_srt = render_srt(sentences, mode="monolingual")
        (subtitle_dir / f"{tgt_lang}.srt").write_text(translated_srt, encoding="utf-8")
        logger.info("%s.srt written: %s", tgt_lang, subtitle_dir / f"{tgt_lang}.srt")

        # 7. 双语字幕（bilingual.srt）
        bilingual_srt = render_srt(sentences, mode="bilingual")
        (subtitle_dir / "bilingual.srt").write_text(bilingual_srt, encoding="utf-8")
        logger.info("bilingual.srt written: %s", subtitle_dir / "bilingual.srt")

    def run_dict(
        self,
        audio_path: str,
        meta_input: dict | None = None,
        speaker_map: dict | None = None,
        force: bool = False,
        skip_stages: set[str] | None = None,
        pipeline_type: str | None = None,
        restart_from: str | None = None,
    ) -> dict[str, Any]:
        """
        运行 Pipeline 并返回字典格式结果（供 API 使用）。

        内部直接调用 _run_single，跳过 AB Test 分发逻辑。

        Args:
            audio_path: 音频文件路径
            meta_input: 外部传入的元信息
            speaker_map: speaker_id -> 真实姓名映射
            force: 是否强制重新处理（递增版本）
            skip_stages: 要跳过的阶段 key 集合
            pipeline_type: 指定 pipeline 类型（如 "meeting_moss_v2"）。
                若为 None，使用 dual_produce 第一个 flow 的类型。
            restart_from: 从指定阶段名重跑（清掉该阶段及下游缓存）

        Returns:
            字典格式的结果
        """
        if pipeline_type is None:
            pipeline_type = (
                self.cfg.ab_test.dual_produce.flows[0].pipeline_type
                if self.cfg.ab_test.dual_produce.flows
                else "meeting_moss_v2"
            )
        result = self._run_single(
            audio_path,
            meta_input=meta_input,
            speaker_map=speaker_map,
            force=force,
            skip_stages=skip_stages,
            pipeline_type=pipeline_type,
            restart_from=restart_from,
        )

        # 转换为可序列化的字典
        data: dict[str, Any] = {
            "vad_segments": [
                {
                    "start": s.start,
                    "end": s.end,
                    "source": s.source,
                    "confidence": s.confidence,
                }
                for s in result.vad_segments
            ],
            "speaker_segments": [
                {"speaker_id": s.speaker_id, "start": s.start, "end": s.end} for s in result.speaker_segments
            ],
            "attributed_segments": [
                {
                    "speaker_id": s.speaker_id,
                    "start": s.start,
                    "end": s.end,
                    "is_short_fragment": s.is_short_fragment,
                    "assigned_by_rule": s.assigned_by_rule,
                }
                for s in result.attributed_segments
            ],
            "transcribed_segments": [
                {
                    "speaker_id": s.speaker_id,
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    "language": s.language,
                    "confidence": s.confidence,
                }
                for s in result.transcribed_segments
            ],
            "sentences": [
                {
                    "speaker_id": s.speaker_id,
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    "segment_ids": s.segment_ids,
                }
                for s in result.sentences
            ],
            "markdown": result.markdown,
        }

        # 结构化报告
        if result.report:
            data["report"] = {
                "meta": {
                    "title": result.report.meta.title,
                    "datetime": result.report.meta.datetime,
                    "location": result.report.meta.location,
                    "attendees_present": result.report.meta.attendees_present,
                    "attendees_absent": result.report.meta.attendees_absent,
                    "attendees_non_voting": result.report.meta.attendees_non_voting,
                    "host": result.report.meta.host,
                    "recorder": result.report.meta.recorder,
                    "reviewers": result.report.meta.reviewers,
                    "topics": result.report.meta.topics,
                },
                "topics": [
                    {
                        "title": tb.title,
                        "introduction": tb.introduction,
                        "resolution": tb.resolution,
                        "opinions": [{"speaker": op.speaker, "text": op.text} for op in tb.opinions],
                    }
                    for tb in result.report.topics
                ],
            }

        data["summary"] = result.summary

        return data

    # ================================================================
    # AB Test 路由
    # ================================================================

    @staticmethod
    def _resolve_pipeline_type(
        content_hash: str | None,
        ab_cfg,
    ) -> str:
        """
        解析 pipeline 类型。

        优先级：
        1. canary enabled → route_canary()
        2. 默认 "meeting_moss_v2"

        Args:
            content_hash: 音频内容哈希
            ab_cfg: ABTestConfig

        Returns:
            pipeline_type 字符串
        """
        # 1. canary 路由
        canary_cfg = ab_cfg.canary
        if canary_cfg.enabled and content_hash:
            resolved = route_canary(
                content_hash=content_hash,
                canary_cfg=canary_cfg,
            )
            logger.info(
                "Canary routed to: %s (ratio=%.0f%%)",
                resolved,
                canary_cfg.treatment_ratio * 100,
            )
            return resolved

        # 2. 默认
        logger.info("Pipeline type resolved to default: meeting_moss_v2")
        return "meeting_moss_v2"

    # ================================================================
    # 单/双产出模式
    # ================================================================

    def _run_dual_produce(
        self,
        audio: AudioInput | str,
        meta_input: dict | None,
        force: bool,
        skip_stages: set[str] | None,
    ) -> MeetingResult:
        """
        双产出模式：按 flows 配置逐个运行，生成对比报告。

        串行执行说明：
        各链路独立运行，当前实现为串行逐个运行。
        优化方案（共享前置阶段 + 分支并行）留给生产环境，dev 阶段可接受。

        Args:
            audio: 音频输入
            meta_input: 元信息
            force: 是否强制重跑
            skip_stages: 要跳过的阶段

        Returns:
            第一个 flow 的 MeetingResult
        """
        flows = self.cfg.ab_test.dual_produce.flows
        results: dict[str, MeetingResult] = {}

        for flow in flows:
            flow_name = flow.name
            flow_type = flow.pipeline_type
            logger.info("Dual produce: running flow '%s' (type=%s)", flow_name, flow_type)

            result = self._run_single(audio, meta_input, None, force, skip_stages, flow_type)
            results[flow_name] = result

        # 生成对比报告
        if self.cfg.ab_test.dual_produce.comparison.enabled:
            audio_path_str = audio.path if isinstance(audio, AudioInput) else str(audio)
            self._write_comparison_report(results, Path(audio_path_str).stem)

        # 返回第一个 flow 的结果
        first_flow = flows[0].name if flows else "unknown"
        return results.get(first_flow, next(iter(results.values())))

    def _write_comparison_report(self, results: dict[str, MeetingResult], audio_stem: str) -> None:
        """
        生成 A/B 对比报告。

        Args:
            results: {flow_name: MeetingResult}
            audio_stem: 音频文件名 stem（报告文件名用，与 meta 无关）
        """
        outputs_root = Path(self.cfg.paths.outputs_root)
        safe_stem = self._safe_title(audio_stem)
        content_hash = self._content_hash or "unknown"

        # 对比报告输出路径（扁平布局，与 meta 无关）
        comparison_path = outputs_root / f"{safe_stem}_{content_hash}_ab_comparison.md"
        comparison_path.parent.mkdir(parents=True, exist_ok=True)

        generate_ab_comparison(results, comparison_path)
        logger.info("A/B comparison report written: %s", comparison_path)

    @staticmethod
    def _safe_title(title: str) -> str:
        """简化版文件名安全标题"""
        import re

        # 保留中文、英文、数字、下划线、连字符
        safe = re.sub(r"[^\w一-鿿\-]", "_", title)
        return safe[:50] or "meeting"

    def _run_single(
        self,
        audio: AudioInput | str,
        meta_input: dict | None,
        speaker_map: dict | None,
        force: bool,
        skip_stages: set[str] | None,
        pipeline_type: str,
        restart_from: str | None = None,
    ) -> MeetingResult:
        """
        运行单个 pipeline flow。

        Args:
            audio: 音频输入
            meta_input: 元信息
            speaker_map: 说话人映射
            force: 是否强制重跑
            skip_stages: 要跳过的阶段
            pipeline_type: pipeline 类型（如 "meeting_moss_v2"）

        Returns:
            MeetingResult
        """
        self._skip_stages = set(skip_stages) if skip_stages else set()
        self._global_start = time.time()
        logger.info("Pipeline start (type=%s): %s (force=%s)", pipeline_type, audio, force)

        # 0.5. 性能追踪
        self._perf = PerformanceTracker()
        self._perf.start()

        # 1. 加载音频
        audio, audio_path = self._load_audio(audio)
        self._audio_hash = compute_file_hash(audio_path)
        self._content_hash = compute_content_hash(audio_path)
        self._audio_path = audio_path
        self.meta_input = meta_input

        logger.info(
            "Audio loaded: duration=%.2fs, sr=%d, samples=%d",
            audio.duration,
            audio.sample_rate,
            len(audio.waveform),
        )

        # 2. Job 管理 + 会话状态（单一真相源）
        job_key: str | None = None
        meeting_dir: Path | None = None
        session: SessionData | None = None
        trace: StageTrace | None = None
        if self.store is not None:
            job_key, meeting_dir, session = self.setup_pipeline_run(
                audio_path, meta_input, force=force, pipeline_type=pipeline_type
            )
            internal_dir = meeting_dir / "internal"
            trace = StageTrace(internal_dir)
            self.stage_runner.trace = trace

        # 3. 构造 context
        # 提取 model_scope（用于 AB 测试缓存隔离）
        model_scope = ""
        if hasattr(self.cfg, "embedding") and hasattr(self.cfg.embedding, "service"):
            model_scope = str(self.cfg.embedding.service)

        context: dict[str, Any] = {
            "job_key": job_key,
            "audio": audio,
            "audio_path": audio_path,
            "audio_stem": Path(audio_path).stem,
            "audio_hash": self._audio_hash,
            "meta": meta_input or {},
            "speaker_map": speaker_map,
            "speaker_store": self.speaker_store,
            "meeting_dir": meeting_dir,
            "_session": session,
            "model_scope": model_scope,
            "force": force,
            "_stage_name_map": {k: v[0] for k, v in STAGE_REGISTRY.items()},
            "_pipeline_type": pipeline_type,
            "_config": self.cfg,
        }

        # 3.5. --restart-from：清除 from_stage 及下游 stage 完成状态 + DB stage_runs
        if restart_from and session is not None:
            _type_cfg = self.cfg.pipeline_types.get(pipeline_type)
            if _type_cfg is None:
                logger.warning("--restart-from=%s 忽略：未知 pipeline_type=%s", restart_from, pipeline_type)
            else:
                session = reset_from_stage(session, restart_from, _type_cfg.stages, store=self.store, job_key=job_key)

        # 4. 执行阶段
        try:
            self._run_stages(context, pipeline_type)
        except Exception as e:
            if job_key and self.job_manager:
                self.job_manager.fail_job(job_key, str(e))
            raise

        # 4.3. 如果 sentences 仍为空且有 sentence_info（上游阶段返回 raw dicts），转换为 Sentence
        if not context.get("sentences"):
            _sentence_info = context.get("sentence_info")
            if _sentence_info:
                from meeting_minutes_agent.schemas import Sentence

                context["sentences"] = [
                    Sentence(
                        speaker_id=str(item.get("spk", "")),
                        start=float(item.get("start", 0)),
                        end=float(item.get("end", 0)),
                        text=str(item.get("text", "")),
                    )
                    for item in _sentence_info
                ]

        # 4.5 写 transcription 到 DB（保证 full / asr 行为一致）
        self._save_transcription(context)

        # 5. 组装结果
        result = self._build_result(context)

        # 6. 产物落盘
        self._finalize(context, result, audio_path, meta_input)

        # 7. 写入 stage trace
        if trace is not None:
            trace.flush()

        # 8. 完成 job
        if job_key and self.job_manager:
            self.job_manager.finish_job(job_key)

        total_time = time.time() - self._global_start
        logger.info("Pipeline complete (type=%s): %.2fs total", pipeline_type, total_time)

        # 性能指标落盘
        self._perf.stop()
        if meeting_dir is not None:
            perf_path = meeting_dir / "09_audit" / "performance_metrics.json"
            self._perf.save(perf_path)
            logger.info("Performance metrics saved to %s", perf_path)

        return result

    # ================================================================
    # 阶段执行
    # ================================================================

    def _run_stages(
        self,
        context: dict[str, Any],
        pipeline_type: str,
    ) -> None:
        """从 config 读取 stages 列表，循环执行（跳过配置中的阶段）

        Args:
            context: 阶段间共享上下文
            pipeline_type: pipeline 类型（如 "meeting_moss_v2"）
        """
        doc_type = pipeline_type

        if doc_type not in self.cfg.pipeline_types:
            raise ValueError(f"未知的 pipeline 类型: {doc_type}")

        type_cfg = self.cfg.pipeline_types[doc_type]

        # 初始化阶段执行追踪列表
        stage_executions: list[dict[str, Any]] = []
        context["_stage_executions"] = stage_executions

        # 将完整配置放入 context，供需要 embedding 等顶层配置的 stage 使用
        context["_config"] = self.cfg

        for stage_key in type_cfg.stages:
            if stage_key in self._skip_stages:
                logger.info("跳过阶段: %s", stage_key)
                stage_executions.append(
                    {
                        "stage_key": stage_key,
                        "status": "skipped",
                        "duration_ms": 0,
                    }
                )
                continue
            # denoise 禁用时跳过（避免缓存 artifact 中 AudioInput 被序列化为 dict）
            if stage_key == "denoise":
                denoise_cfg = getattr(self.cfg, "denoise", None)
                if denoise_cfg and not getattr(denoise_cfg, "enabled", False):
                    logger.info("跳过阶段: %s (disabled)", stage_key)
                    stage_executions.append(
                        {
                            "stage_key": stage_key,
                            "status": "skipped",
                            "duration_ms": 0,
                        }
                    )
                    continue
            stage_name, _cls_key, config_key = STAGE_REGISTRY[stage_key]
            config_section = self._get_config_section(config_key)
            context["_current_stage_key"] = stage_key

            # 性能追踪：包装阶段执行
            with self._perf.stage(stage_key):
                start = time.time()
                try:
                    self.stage_runner.run_stage(
                        context=context,
                        stage_key=stage_key,
                        stage_name=stage_name,
                        config_section=config_section,
                    )
                    duration_ms = int((time.time() - start) * 1000)
                    self._record_stage_success(stage_executions, stage_key, stage_name, duration_ms)
                except Exception as e:
                    duration_ms = int((time.time() - start) * 1000)
                    stage_executions.append(
                        {
                            "stage_key": stage_key,
                            "stage_name": stage_name,
                            "status": "failed",
                            "duration_ms": duration_ms,
                            "error": str(e),
                        }
                    )
                    raise

    # ================================================================
    # 辅助方法
    # ================================================================

    def _get_config_section(self, config_key: str) -> Any:
        """获取配置段

        支持特殊标记 ``__full__`` 表示传入全量配置（用于需要多个配置段的 stage）。

        特殊处理：``layer2_cahc`` 会合并 per_model[embedding.service] 覆盖。

        Args:
            config_key: 配置段名称（或 ``__full__``）

        Returns:
            配置段对象（或全量配置）
        """
        if config_key == "__full__":
            return self.cfg  # type: ignore[return-value]
        if config_key == "layer2_cahc":
            from meeting_minutes_agent.config import resolve_layer2_config

            resolved = resolve_layer2_config(self.cfg)
            # 返回 SimpleNamespace 以兼容 getattr 访问
            from types import SimpleNamespace

            return SimpleNamespace(**resolved)
        return getattr(self.cfg, config_key)

    @staticmethod
    def _load_audio(audio: AudioInput | str) -> tuple[AudioInput, str]:
        if isinstance(audio, str):
            loaded = load_audio(audio, target_sr=16000, channels=1)
            return loaded, audio
        return audio, audio.path

    def _build_speaker_map(
        self,
        external_map: dict | None,
        speaker_matches: dict,
    ) -> dict | None:
        """构建 speaker_id -> display_name 映射"""

        def _display_name(info) -> str:
            """兼容 SpeakerMatchInfo 对象、dict 和字符串"""
            if isinstance(info, str):
                return info
            if isinstance(info, dict):
                return info.get("display_name", str(info))
            return info.display_name

        from_55 = {str(spk_id): _display_name(info) for spk_id, info in speaker_matches.items()}
        # 确保 external_map 的 key 也是 str
        if external_map:
            external_map = {str(k): str(v) for k, v in external_map.items()}
        if external_map and from_55:
            merged = {**from_55, **external_map}
            return merged if merged else None
        return external_map or from_55 or None

    def _build_result(self, context: dict) -> MeetingResult:
        """组装 MeetingResult

        支持两种场景：
        - full / report：context 中有 report，渲染 markdown
        - asr：context 中无 report，report/markdown 为空
        """
        report = context.get("report")
        markdown = ""
        if report is not None:
            renderer = TemplateRenderer()
            markdown = renderer.render(report)
            report.markdown = markdown

        # Phase 6：从 SessionData 读真实计数（moss_v2 不填充 legacy context 键）
        session = context.get("_session")
        summary: dict[str, Any] = {}
        if session is not None:
            speakers = sorted({s.speaker_id for s in session.final_segments if s.speaker_id})
            summary = {
                "vad_segments": len(session.speech_segments),
                "chunks": len(session.chunks),
                "attributed_segments": len(session.final_segments),
                "sentences": len(session.sentences),
                "speakers": speakers,
                "n_clusters": session.global_speaker_count,
            }

        return MeetingResult(
            vad_segments=context.get("vad_segments", []),
            speaker_segments=context.get("speaker_segments", []),
            attributed_segments=context.get("attributed_segments", []),
            transcribed_segments=context.get("transcribed_segments", []),
            sentences=context.get("sentences", []),
            minutes=MeetingMinutes(summary=""),
            audio=context.get("audio"),
            report=report,
            markdown=markdown,
            summary=summary,
        )

    def _finalize(
        self,
        context: dict,
        result: MeetingResult,
        audio_path: str,
        meta_input: dict | None,
    ) -> Path:
        """产物落盘

        流程：
        1. 解析会议目录（优先用 context 中已有的）
        2. 准备基础结构：meta.yaml + input/meeting.wav
        3. 委托 ReportGenerator 写入所有产物（transcript + meta + report）
        4. 记录指标到 DB
        """
        # 始终创建 writer（用于 prepare_meeting_dir）
        writer = OutputWriter(self.cfg.paths.outputs_root)

        # 优先使用 context 中已计算的 meeting_dir（供 MOSS 等阶段使用）
        meeting_dir = context.get("meeting_dir")
        if meeting_dir is None:
            # 回退：直接推导（无 DB 场景或旧调用方）
            job_key_fallback = context.get("job_key")
            _finalize_audio_stem = Path(audio_path).stem
            if job_key_fallback:
                meeting_dir = resolve_meeting_dir_path(
                    _finalize_audio_stem, job_key_fallback, self.cfg.paths.outputs_root
                )
            else:
                # 回退：使用 content_hash 推导 meeting_dir
                content_hash = self._content_hash or "unknown"
                meeting_dir = resolve_meeting_dir_path(
                    _finalize_audio_stem,
                    f"{_finalize_audio_stem}_{content_hash}",
                    self.cfg.paths.outputs_root,
                )
        self._meeting_dir = meeting_dir

        # 准备基础结构：meta.yaml + input/meeting.wav
        writer.prepare_meeting_dir(
            meeting_dir=meeting_dir,
            audio_path=audio_path,
            meta_input=meta_input,
        )

        vad_segments = context.get("vad_segments", [])
        speaker_segments = context.get("speaker_segments", [])
        attributed_segments = context.get("attributed_segments", [])
        transcribed_segments = context.get("transcribed_segments", [])
        sentences = context.get("sentences", [])

        # 计算指标
        metrics = compute_metrics(
            context,
            vad_segments,
            speaker_segments,
            attributed_segments,
            transcribed_segments,
            sentences,
        )

        # 产物落盘（带锁保护）
        with MeetingLock(meeting_dir).acquire():
            # Build display map (speaker_id -> display name)
            speaker_map = context.get("speaker_map") or {}

            # 委托 ReportGenerator 写入所有产物
            try:
                self._write_via_report_generator(
                    context,
                    result,
                    meeting_dir,
                    sentences,
                    speaker_map,
                    meta_input,
                )
            except Exception as e:
                logger.warning("ReportGenerator 写入失败，降级为旧方法: %s", e)
                # 降级：使用旧 OutputWriter 方法
                if sentences:
                    writer.write_transcript(
                        meeting_dir=meeting_dir,
                        sentences=sentences,
                        transcribed_segments=transcribed_segments,
                        metrics=metrics,
                        audio_stem=context.get("audio_stem"),
                    )
                if result.report is not None:
                    result.report.markdown = result.markdown
                    writer.write_all_outputs(
                        meeting_dir=meeting_dir,
                        report=result.report,
                        sentences=sentences,
                        meta_input=meta_input,
                        audio_stem=context.get("audio_stem"),
                        speaker_map=speaker_map,
                        timeline_cfg=getattr(self.cfg, "timeline", None),
                        llm_service=self.llm_service,
                    )

        # 记录指标到 DB
        if self.store is not None:
            for name, value in metrics.items():
                self.store.metric(context.get("job_id", ""), "stage8_minutes", name, value)

        total_time = time.time() - self._global_start
        topic_count = len(result.report.topics) if result.report is not None else 0
        logger.info(
            "Pipeline complete: %.2fs total, %d vad, %d spk, %d attributed, %d transcribed, %d sentences, %d topics",
            total_time,
            len(vad_segments),
            len(speaker_segments),
            len(attributed_segments),
            len(transcribed_segments),
            len(sentences),
            topic_count,
        )

        return meeting_dir

    def _write_via_report_generator(
        self,
        context: dict,
        result: MeetingResult,
        meeting_dir: Path,
        sentences: list,
        speaker_map: dict,
        meta_input: dict | None,
    ) -> None:
        """通过 ReportGenerator 写入所有产物。

        这是 _finalize() 的新实现，替代旧的 OutputWriter 直接写入。

        Args:
            context: Pipeline 上下文
            result: Pipeline 结果
            meeting_dir: 会议输出目录
            sentences: 句子列表
            speaker_map: 说话人映射
            meta_input: 会议元数据
        """
        # 准备 ReportGenerator 所需的上下文
        report_context = dict(context)
        report_context["final_segments"] = sentences
        report_context["speaker_map"] = speaker_map
        report_context["cfg"] = self.cfg
        report_context["config"] = self.cfg

        # 创建 ReportGenerator
        rg = ReportGenerator.from_context(
            report_context,
            store=self.store,
            llm_service=self.llm_service,
            audio_path=self._audio_path,
            audio_hash=self._audio_hash,
            stage_executions=context.get("_stage_executions", []),
            template=getattr(self.cfg, "report_templates", {}).get("default", "meeting")
            if isinstance(getattr(self.cfg, "report_templates", None), dict)
            else None,
        )

        # 写入所有产物
        rg.write_all()

        # 如果 result.report 存在，额外写入 LLM report
        if result.report is not None and hasattr(result.report, "markdown"):
            from meeting_minutes_agent.writers.writer import OutputWriter

            writer = OutputWriter(self.cfg.paths.outputs_root)
            writer.write_all_outputs(
                meeting_dir=meeting_dir,
                report=result.report,
                sentences=sentences,
                meta_input=meta_input,
                audio_stem=context.get("audio_stem"),
                speaker_map=speaker_map,
                timeline_cfg=getattr(self.cfg, "timeline", None),
                llm_service=self.llm_service,
            )

    def _write_meta(
        self,
        meeting_dir: Path | None,
        context: dict,
        total_time: float,
    ) -> None:
        """写入 00_meta/ 元数据目录

        .. deprecated::
            已废弃，使用 :meth:`ReportGenerator.write_meta` 替代。
            保留此方法仅为向后兼容。

        包含:
        - pipeline_config.yaml: 当前 pipeline 配置
        - run_manifest.json: 运行元数据（时间、阶段、状态）
        - stage_summary.json: 各阶段摘要（状态、耗时、关键指标）

        Args:
            meeting_dir: 会议目录路径（None 时跳过写入）
            context: Pipeline 上下文
            total_time: 总耗时（秒）
        """
        import warnings

        warnings.warn(
            "_write_meta() 已废弃，使用 ReportGenerator.write_meta() 替代",
            DeprecationWarning,
            stacklevel=2,
        )
        if meeting_dir is None:
            return

        meta_dir = meeting_dir / "00_meta"
        meta_dir.mkdir(parents=True, exist_ok=True)

        # 1. pipeline_config.yaml
        config_dict = self.cfg.model_dump(mode="json", by_alias=True)
        config_yaml = yaml.safe_dump(config_dict, allow_unicode=True, default_flow_style=False)
        logger.info(
            "[meta] writing pipeline_config.yaml, embedding.service=%s",
            self.cfg.embedding.service,
        )
        (meta_dir / "pipeline_config.yaml").write_text(config_yaml, encoding="utf-8")

        # 2. run_manifest.json
        pipeline_type = context.get("_pipeline_type", "unknown")
        job_key = context.get("job_key") or ""
        stage_executions = context.get("_stage_executions", [])

        # 计算各阶段汇总
        success_count = sum(1 for s in stage_executions if s.get("status") == "success")
        failed_count = sum(1 for s in stage_executions if s.get("status") == "failed")
        skipped_count = sum(1 for s in stage_executions if s.get("status") == "skipped")
        cache_hit_count = sum(1 for s in stage_executions if s.get("status") == "cache_hit")
        total_duration_ms = sum(s.get("duration_ms", 0) for s in stage_executions)

        manifest = {
            "start_time": self._global_start,
            "end_time": time.time(),
            "total_duration_sec": round(total_time, 3),
            "total_duration_ms": total_duration_ms,
            "pipeline_type": pipeline_type,
            "job_key": job_key,
            "force": bool(context.get("force", False)),
            "audio_path": self._audio_path or "",
            "audio_hash": self._audio_hash or "",
            "stages_executed": len(stage_executions),
            "stages_success": success_count,
            "stages_failed": failed_count,
            "stages_skipped": skipped_count,
            "stages_cache_hit": cache_hit_count,
            "status": "failed" if failed_count > 0 else "success",
        }
        (meta_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # 3. stage_summary.json
        stage_summaries: list[dict[str, Any]] = []
        for entry in stage_executions:
            summary: dict[str, Any] = {
                "stage_key": entry["stage_key"],
                "status": entry.get("status", "unknown"),
                "duration_ms": entry.get("duration_ms", 0),
            }
            if "stage_name" in entry:
                summary["stage_name"] = entry["stage_name"]
            if entry.get("error"):
                summary["error"] = entry["error"]
            stage_summaries.append(summary)

        (meta_dir / "stage_summary.json").write_text(
            json.dumps(stage_summaries, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        logger.info(
            "00_meta/ written: %d stages (%d ok, %d fail, %d skip)",
            len(stage_executions),
            success_count,
            failed_count,
            skipped_count,
        )
