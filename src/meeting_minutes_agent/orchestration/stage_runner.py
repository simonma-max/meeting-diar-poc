"""单阶段执行：缓存判断 -> 执行 -> 追踪 -> 提取结果"""

from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from meeting_minutes_agent.schemas.moss_td_types import (
    BridgeCache,
    Cluster,
    ClusterItem,
    SilenceSegment,
    SplitPoint,
)
from meeting_minutes_agent.schemas.schemas import Sentence
from meeting_minutes_agent.schemas.session import SessionData
from meeting_minutes_agent.utils.config_hash import hash_config_section
from meeting_minutes_agent.utils.hash_utils import compute_output_hash
from meeting_minutes_agent.utils.logging import get_logger
from meeting_minutes_agent.utils.stage_trace import StageTrace

if TYPE_CHECKING:
    from meeting_minutes_agent.pipeline import StageSpec

logger = get_logger(__name__)


def _write_json(path: Path, data: Any) -> None:
    """Write JSON with UTF-8 encoding + indent.

    Args:
        path: 输出文件路径
        data: 序列化数据
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def _copy_npz_best_effort(emb_dir: Path, source_dir: str | None) -> None:
    """跨 job 缓存命中时 best-effort 复制 05_embeddings/ 下的 npz（A-lite）。

    segment_embedding_extractor 的 2 个 npz（local_speaker_embeddings.npz /
    segment_embeddings.npz）无法从 artifact 重建（嵌入被字符串化）。跨 job 命中时
    源 job 的输出目录仍在磁盘，best-effort 复制过来；缺失仅 warning——下游
    quality_reporter 读到缺失会优雅降级（不阻断缓存命中主流程）。

    Args:
        emb_dir: 目标 05_embeddings 目录（当前 meeting_dir/05_embeddings）
        source_dir: 源 job 输出目录（None 或与目标同目录时跳过）
    """
    if source_dir is None:
        return
    src_emb_dir = Path(source_dir) / "05_embeddings"
    if not src_emb_dir.is_dir() or src_emb_dir.resolve() == emb_dir.resolve():
        return
    for name in ("local_speaker_embeddings.npz", "segment_embeddings.npz"):
        src = src_emb_dir / name
        dst = emb_dir / name
        if dst.exists():
            continue
        if not src.exists():
            logger.warning("StageRunner: source npz missing on cache hit: %s", src)
            continue
        try:
            emb_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            logger.info("StageRunner: copied npz %s -> %s", src, dst)
        except Exception as exc:
            logger.warning("StageRunner: copy npz %s failed: %s", src, exc)


def _summarize_value(val: Any) -> str:
    """生成 context 值的简短摘要（用于 stage 入参/出参审计日志）。

    只记录类型与规模，不记录内容，避免日志膨胀：
    - ndarray -> ``ndarray(32, 192)``
    - list/tuple/set -> ``list:32``
    - dict -> ``dict:7``
    - str -> ``str:128``
    - 其他 -> 类型名
    """
    if val is None:
        return "None"
    shape = getattr(val, "shape", None)
    if shape is not None:
        return f"ndarray{tuple(shape)}"
    if isinstance(val, (list, tuple, set)):
        return f"{type(val).__name__}:{len(val)}"
    if isinstance(val, dict):
        return f"dict:{len(val)}"
    if isinstance(val, str):
        return f"str:{len(val)}"
    return type(val).__name__


# 每个 stage 依赖的上游产物（用于 input_hash）
# v3.0：与 session 实际读取字段对齐（context key 由 STAGE_OUTPUTS 回填）
UPSTREAM_DEPS: dict[str, list[str]] = {
    # --- Common 管线 ---
    "denoise": [],
    "correction": ["final_segments"],
    "minutes": ["sentences"],
    # --- MOSS-TD 管线 ---
    "vad_silence_derivation": [],
    "three_level_split": ["silence_segments"],
    "bridge_cache_builder": ["split_points", "speech_segments"],
    "moss_raw": ["chunks"],
    "merge_adjacent_segments": ["chunks"],
    "segment_embedding_extractor": ["chunks"],
    "layer2_cluster": ["local_speaker_aggregated"],
    "bridge_validation": ["cluster_mapping", "bridge_caches"],
    "final_merge_dedup": ["chunks", "cluster_mapping", "bridge_conflicts"],
}

# 阶段结果映射到 context key（与 stage.io.output_fields 保持一致）
# None 表示多键 dict 直接展开（如 final_merge_dedup）
# list[str] 表示多键 dict 展开为指定 keys（如 three_level_split → split_points + chunks）
STAGE_OUTPUTS: dict[str, str | list[str] | None] = {
    # --- Common 管线 ---
    "denoise": ["audio_path", "audio_duration", "audio_sample_rate"],
    "correction": "sentences",
    "minutes": "report",
    # --- MOSS-TD 管线 ---
    "vad_silence_derivation": ["silence_segments", "speech_segments"],
    "three_level_split": ["split_points", "chunks"],
    "bridge_cache_builder": "bridge_caches",
    "moss_raw": "chunks",
    "merge_adjacent_segments": ["chunks", "merge_stats"],
    "segment_embedding_extractor": [
        "local_speaker_aggregated",
        "short_speakers",
        "speaker_index",
        "overlap_debug_records",
        "segment_embeddings_npz_path",
    ],
    "layer2_cluster": ["cluster_mapping", "clusters", "global_speaker_count", "short_speakers"],
    "bridge_validation": ["cluster_mapping", "bridge_conflicts"],
    "final_merge_dedup": ["final_segments", "coverage", "split_ratio"],
}


class StageRunner:
    def __init__(self, config, store, stages_dict, trace=None):
        self.cfg = config
        self.store = store
        self.stages = stages_dict  # {stage_key: stage_instance}
        self._stage_class_cache: dict[str, type] = {}
        self.trace = trace  # StageTrace | None

    # ----------------------------------------------------------
    # 主入口
    # ----------------------------------------------------------
    def run_stage(
        self,
        context: dict,
        stage_key: str,
        stage_name: str,
        config_section,
    ) -> None:
        """执行单个阶段，结果写入 context（v3.0：session 统一物化路径）"""
        job_key = context.get("job_key")
        audio_hash = context.get("audio_hash", "")

        logger.info(
            "StageRunner: stage=%s key=%s job_key=%s force=%s",
            stage_name,
            stage_key,
            job_key,
            context.get("force", False),
        )

        # 1. Stage 0 特殊缓存：denoise_skipped
        if job_key and self.store and stage_key == "denoise":
            if getattr(self.cfg.denoise, "cache_skipped", False):
                if self._check_denoise_skipped(job_key, audio_hash, config_section, stage_key):
                    audio_path = context.get("audio_path", "")
                    audio = self._load_original_audio(audio_path)
                    context["audio"] = audio
                    # 同步 session 音频状态（与 denoise adapter 对齐，供下游 stage 读取）
                    session = self._get_session(context)
                    session.audio_path = Path(audio.path)
                    session.audio_duration = audio.duration
                    session.audio_sample_rate = audio.sample_rate
                    logger.info("StageRunner: stage=%s flow=DENOISE_SKIPPED_CACHE", stage_name)
                    return

        # 2. 尝试缓存命中（input_hash 精确匹配）
        if job_key and self.store:
            cached = self._try_cache_hit(
                job_key, stage_key, stage_name, audio_hash, config_section, context, full_cfg=self.cfg
            )
            if cached is not None:
                cached_result, source_dir = cached
                context.update(cached_result)
                session = self._get_session(context)
                stage = self._resolve_stage(stage_key, stage_name, config_section)
                self._populate_session(session, stage_key, cached_result)
                self._materialize_from_session(stage, stage_key, session, source_dir=source_dir)
                self._sync_session_to_context(session, context, stage_key)
                logger.info(
                    "StageRunner: stage=%s flow=CACHE_HIT (restored %d context keys: %s)",
                    stage_name,
                    len(cached_result),
                    sorted(cached_result.keys()),
                )
                # 追加缓存命中追踪记录（仅当调用方已初始化追踪列表）
                stage_executions = context.get("_stage_executions")
                if stage_executions is not None:
                    stage_executions.append(
                        {
                            "stage_key": stage_key,
                            "status": "cache_hit",
                            "duration_ms": 0,
                        }
                    )
                return

        # 3. 执行
        result = self._execute(context, stage_name, stage_key, config_section)
        self._update_context(context, stage_key, result)

        # 4. 物化磁盘产物（N2：由 session 派生；失败不破坏 session）
        session = self._get_session(context)
        stage = self._resolve_stage(stage_key, stage_name, config_section)
        self._materialize_from_session(stage, stage_key, session)
        self._sync_session_to_context(session, context, stage_key)

        # 5. 记录追踪（每阶段产物统计）
        if self.trace is not None:
            self._record_trace(self.trace, stage_name, result)

    # ----------------------------------------------------------
    # 缓存
    # ----------------------------------------------------------
    # 阶段 5+：需要 embedding.service 区分缓存（声纹提取及下游阶段）
    # bridge_cache_builder 也使用 embedding service，需要模型隔离
    _STAGES_REQUIRING_EMBEDDING_SERVICE: set[str] = {
        "bridge_cache_builder",
        "segment_embedding_extractor",
        "layer2_cluster",
        "bridge_validation",
        "final_merge_dedup",
    }

    def _try_cache_hit(
        self,
        job_key: str,
        stage_key: str,
        stage_name: str,
        audio_hash: str,
        config_section,
        context: dict,
        full_cfg=None,
    ) -> tuple[dict, str | None] | None:
        input_hash = self._compute_input_hash(stage_key, audio_hash, config_section, context, full_cfg=full_cfg)
        model_scope = self._extract_model_scope(context, config_section)

        cached_run = self.store.get_successful_stage(job_key, stage_name, input_hash)
        if not cached_run:
            # 跨 job 查找（AB compare 跨模型共享缓存，按 model_scope 过滤）
            # 当 force=True 时跳过跨 job 查找，避免重新运行仍命中旧 job 的缓存
            # 导致阶段逻辑不执行、产物文件不写入磁盘
            if not context.get("force", False):
                cached_run = self.store.get_successful_stage_any_job(stage_name, input_hash, model_scope=model_scope)
        if not cached_run:
            logger.info(
                "Cache MISS: %s job_key=%s (input_hash=%s... model_scope=%s force=%s)",
                stage_name,
                job_key,
                input_hash[:16],
                model_scope or "-",
                context.get("force", False),
            )
            return None

        logger.info("Cache HIT: %s job_key=%s (input_hash=%s...)", stage_name, job_key, input_hash[:16])
        self.store.log(job_key, stage_name, "INFO", f"Cache hit: {stage_name}")
        self.store.metric(job_key, stage_name, "cache_hit", 1.0)

        artifact = self.store.load_artifact(job_key, stage_name)
        if artifact is None:
            # 跨 job 查找产物（AB compare 跨模型共享缓存，按 model_scope 过滤）
            artifact = self.store.load_artifact_any_job(stage_name, model_scope=model_scope)
        if artifact is not None:
            # 缓存命中时物化磁盘产物：跨 job / 跨模型命中时 context 已恢复但磁盘未落盘，
            # 下游从磁盘读上游产物的 stage（bridge_validation / final_merge_dedup）会降级
            # （n_clusters=0、本地 S01 而非全局 G01）。见 .claude/memory/bug-fixes.md 2026-10-23 P0。
            # 源 job 输出目录：跨 job 命中时用于 best-effort 复制 artifact 无法重建的 npz（A-lite）。
            # 防御式解析：job_key 缺失 / get_output_dir 异常 → None，不阻断缓存命中主流程。
            source_output_dir = self._resolve_source_output_dir(cached_run)
            result = self._extract_result(stage_key, artifact)
            # 物化（materialize_to_disk + A-lite npz 复制）与领域对象重建
            # 统一由 run_stage 的 _populate_session / _materialize_from_session 处理。
            return result, source_output_dir
        return None

    def _compute_input_hash(
        self,
        stage_key: str,
        audio_hash: str,
        config_section,
        context: dict,
        full_cfg=None,
    ) -> str:
        """
        input_hash 格式：
        - ASR 阶段: audio_hash : config_hash : upstream_sig[:embedding_service]
        - Report 阶段: report : llm_config_hash : sentences_hash

        ASR 阶段加入 upstream_sig 避免上游产物变了但缓存误命中的一致性风险。
        对于阶段 5+，追加 embedding.service 避免不同声纹模型的缓存冲突。

        Args:
            stage_key: 阶段键
            audio_hash: 音频哈希
            config_section: 阶段配置段
            context: Pipeline 上下文
            full_cfg: 完整 AppConfig（用于提取 embedding.service）

        Returns:
            input_hash 字符串
        """
        # Report 阶段使用专用格式
        if stage_key in ("correction", "minutes"):
            llm_config_hash = hash_config_section(config_section)
            sentences = context.get("final_segments", [])
            sentences_hash = hash_config_section(sentences) if sentences else "no_sentences"
            return f"report:{llm_config_hash}:{sentences_hash}"

        config_hash = hash_config_section(config_section)

        # 阶段 5+ 需要 embedding.service 区分缓存
        emb_service = ""
        if stage_key in self._STAGES_REQUIRING_EMBEDDING_SERVICE:
            if full_cfg is not None and hasattr(full_cfg, "embedding"):
                emb_service = str(getattr(full_cfg.embedding, "service", ""))
            if emb_service:
                config_hash = f"{config_hash}:{emb_service}"

        upstream_sig = self._upstream_signature(stage_key, context)
        input_hash = f"{audio_hash}:{config_hash}:{upstream_sig}"
        logger.info(
            "input_hash[%s] = %s... (emb_service=%s)",
            stage_key,
            input_hash[:24],
            emb_service or "-",
        )
        return input_hash

    @staticmethod
    def _extract_model_scope(context: dict, config_section) -> str:
        """提取 model_scope（声纹模型范围）。

        用于 AB 测试：跨模型的缓存隔离和产物过滤。

        Args:
            context: Pipeline 上下文
            config_section: 当前阶段的配置段

        Returns:
            model_scope 字符串（如 "campplus"、"redimnet2"），空字符串表示共享
        """
        # 优先从 context 获取（AB 测试场景显式设置）
        model_scope = context.get("model_scope", "")
        if model_scope:
            return model_scope

        # 从配置段获取 embedding.service（阶段 5+ 需要）
        if hasattr(config_section, "service"):
            return str(config_section.service)

        # 兼容：从全局 embedding 配置获取
        if hasattr(config_section, "embedding") and hasattr(config_section.embedding, "service"):
            return str(config_section.embedding.service)

        return ""

    @staticmethod
    def _upstream_signature(stage_key: str, context: dict) -> str:
        """上游产物指纹"""
        keys = UPSTREAM_DEPS.get(stage_key, [])
        if not keys:
            return "none"
        sig_parts = []
        for k in keys:
            val = context.get(k)
            if val is not None:
                sig_parts.append(compute_output_hash(val))
        if not sig_parts:
            return "none"
        combined = "|".join(sig_parts)
        return compute_output_hash(combined)[:16]

    # ----------------------------------------------------------
    # 执行
    # ----------------------------------------------------------
    def _execute(
        self,
        context: dict,
        stage_name: str,
        stage_key: str,
        config_section,
    ) -> Any:
        job_key = context.get("job_key")
        start = time.time()
        run_id = None

        stage = self.stages.get(stage_key)
        if stage is None:
            # 未预实例化的阶段从 STAGE_REGISTRY 动态实例化，
            stage = self._lazy_instantiate(stage_key, stage_name, config_section)

        model_scope = ""
        input_hash = ""
        if job_key and self.store:
            model_scope = self._extract_model_scope(context, config_section)
            input_hash = self._compute_input_hash(
                stage_key, context.get("audio_hash", ""), config_section, context, full_cfg=self.cfg
            )
            run_id = self.store.start_stage(job_key, stage_name, input_hash, model_scope=model_scope)
            self.store.log(job_key, stage_name, "INFO", f"Stage started: {stage_name}")

        try:
            # 入参摘要（UPSTREAM_DEPS 声明的上游 context keys）
            dep_keys = UPSTREAM_DEPS.get(stage_key, [])
            input_digest = ", ".join(f"{k}={_summarize_value(context.get(k))}" for k in dep_keys) or "none"
            logger.info(
                "Stage %s START (input_hash=%s... model_scope=%s) inputs: %s",
                stage_name,
                input_hash[:16] or "-",
                model_scope or "-",
                input_digest,
            )
            session = self._get_session(context)
            result = self._execute_stage(stage, session, context, config_section)
            duration_ms = int((time.time() - start) * 1000)

            # 保存产物（UPSERT 语义，由 db.py 保证）
            if job_key and self.store:
                try:
                    self.store.save_artifact(job_key, stage_name, result, model_scope=model_scope)
                    output_hash = compute_output_hash(result)
                    self.store.finish_stage(run_id, "success", output_hash=output_hash)
                    self.store.metric(job_key, stage_name, "duration_ms", duration_ms)
                    self.store.metric(job_key, stage_name, "cache_hit", 0.0)
                except Exception as e:
                    logger.warning("Save artifact failed for %s: %s", stage_name, e)
                    self.store.finish_stage(run_id, "success", error=str(e))

            logger.info(
                "Stage %s DONE in %.2fs outputs: %s",
                stage_name,
                duration_ms / 1000,
                self._summarize_stage_output(stage_key, result),
            )
            return result

        except Exception as e:
            duration_ms = int((time.time() - start) * 1000)
            logger.error(
                "Stage %s failed after %.2fs: %s",
                stage_name,
                duration_ms / 1000,
                e,
                exc_info=True,
            )
            if job_key and self.store:
                self.store.finish_stage(run_id, "failed", error=str(e))
                self.store.log(job_key, stage_name, "ERROR", f"Stage failed: {e}")
            raise

    def _get_session(self, context: dict) -> SessionData:
        """获取（或懒建）pipeline 会话状态。

        context 中已有 ``_session`` 时直接返回；否则从 context 键懒建
        最小 SessionData 并回写 ``context["_session"]``（缺失容忍）。

        Args:
            context: pipeline context

        Returns:
            SessionData 实例
        """
        session = context.get("_session")
        if isinstance(session, SessionData):
            return session

        audio = context.get("audio")
        session = SessionData(
            job_key=str(context.get("job_key") or ""),
            meeting_dir=Path(context["meeting_dir"]) if context.get("meeting_dir") else None,
            audio_path=Path(context["audio_path"]) if context.get("audio_path") else None,
            audio_duration=float(getattr(audio, "duration", 0.0) or 0.0),
            audio_sample_rate=int(getattr(audio, "sample_rate", 0) or 0) or 16000,
            pipeline_type=str(context.get("_pipeline_type") or "meeting_moss_v2"),
        )
        context["_session"] = session
        return session

    def _sync_session_from_context(self, session: SessionData, context: dict) -> None:
        """执行前把 context 中 session 缺失的关键字段同步进去（仅填空，不覆盖）。

        覆盖字段：audio_path / audio_duration / audio_sample_rate /
        meeting_dir / job_key / pipeline_type；report 模式下
        ``context["sentences"]`` → ``session.final_segments``（session 为空时）。

        Args:
            session: 会话状态（就地修改）
            context: pipeline context
        """
        audio = context.get("audio")
        if session.audio_path is None:
            if context.get("audio_path"):
                session.audio_path = Path(context["audio_path"])
            elif audio is not None and getattr(audio, "path", None):
                session.audio_path = Path(audio.path)
        if session.audio_duration <= 0.0 and audio is not None:
            session.audio_duration = float(getattr(audio, "duration", 0.0) or 0.0)
        if not session.audio_sample_rate and audio is not None:
            session.audio_sample_rate = int(getattr(audio, "sample_rate", 0) or 0) or 16000
        if session.meeting_dir is None and context.get("meeting_dir"):
            session.meeting_dir = Path(context["meeting_dir"])
        if not session.job_key and context.get("job_key"):
            session.job_key = str(context["job_key"])
        context_pipeline_type = context.get("_pipeline_type")
        if context_pipeline_type and session.pipeline_type != context_pipeline_type:
            session.pipeline_type = str(context_pipeline_type)
        if not session.final_segments:
            context_sentences = context.get("sentences")
            if context_sentences:
                session.final_segments = list(context_sentences)

    def _execute_stage(self, stage: Any, session: SessionData, context: dict, config_section) -> Any:
        """执行单个 stage（按契约分派）。

        moss_td 契约（有 materialize_to_disk）：同步 session → stage.run(session, cfg)
        → 从 session 提取输出字段构成 artifact dict。
        common 契约（denoise/correction/minutes）：特化签名，
        由 _run_common_stage 适配并写回 context（红线 5）。

        Args:
            stage: stage 实例
            session: 会话状态
            context: pipeline context（common stage 读写附加 key）
            config_section: 对应 stage 配置段

        Returns:
            artifact dict（供 save_artifact / _summarize_stage_output）
        """
        if hasattr(stage, "materialize_to_disk"):
            self._sync_session_from_context(session, context)
            result_session = stage.run(session, self.cfg)
            return self._extract_session_result(stage, result_session)
        return self._run_common_stage(stage, session, context, config_section)

    def _run_common_stage(self, stage: Any, session: SessionData, context: dict, config_section) -> Any:
        """common 三 stage 适配器（特化签名，红线 4）。

        结果同时写回 session 与 context（红线 5：_build_result 读
        context["report"] / context["audio"]）。

        Args:
            stage: DenoiseStage / CorrectionStage / MinutesStage 实例
            session: 会话状态
            context: pipeline context
            config_section: 对应 stage 配置段

        Returns:
            artifact dict

        Raises:
            TypeError: stage 不属于 common 三 stage
        """
        from meeting_minutes_agent.stages.common.correction import CorrectionStage
        from meeting_minutes_agent.stages.common.denoise import DenoiseStage
        from meeting_minutes_agent.stages.common.minutes import MinutesStage

        if isinstance(stage, DenoiseStage):
            audio = context.get("audio")
            if audio is None and session.audio_path is not None:
                audio = self._load_original_audio(str(session.audio_path))
            if audio is None:
                raise ValueError("denoise stage requires audio (context['audio'] or session.audio_path)")
            result = stage.run(audio)
            session.audio_path = Path(result.path)
            session.audio_duration = result.duration
            session.audio_sample_rate = result.sample_rate
            context["audio"] = result
            return {
                "audio_path": str(result.path),
                "audio_duration": result.duration,
                "audio_sample_rate": result.sample_rate,
            }

        if isinstance(stage, CorrectionStage):
            sentences = session.final_segments or context.get("sentences") or []
            session.sentences = stage.run(sentences=sentences, job_id=session.job_key or None)
            context["sentences"] = session.sentences
            return {"sentences": [s.to_dict() for s in session.sentences]}

        if isinstance(stage, MinutesStage):
            session.report = stage.run(
                sentences=session.sentences or context.get("sentences", []),
                meta_input=context.get("meta") or {},
                audio_stem=context.get("audio_stem"),
                speaker_map=self._merge_speaker_map(context.get("speaker_map"), context.get("speaker_matches", {})),
                job_id=session.job_key,
                store=context.get("speaker_store"),
                internal_dir=Path(session.meeting_dir) / "internal" if session.meeting_dir else None,
                session=session,
            )
            context["report"] = session.report
            # artifact 存纯 dict（MeetingReport 无 to_dict，asdict 递归转；
            # 与旧 artifact 形态对齐，_populate_session 手工重建）
            return {"report": asdict(session.report)}

        raise TypeError(f"Unsupported common stage type: {type(stage).__name__}")

    def _extract_session_result(self, stage: Any, session: SessionData) -> dict:
        """从 session 提取 stage.io.output_fields 声明的输出字段，构成 artifact dict。

        域对象递归 to_dict 序列化为 JSON 安全形态；Path 转 str。
        裸 NDArray 字段（如 segment_embeddings）不在 output_fields 中，不处理。

        Args:
            stage: stage 实例（moss_td 契约，含 io.output_fields 声明）
            session: stage 执行后的会话状态

        Returns:
            artifact dict（供 save_artifact / _summarize_stage_output）
        """
        output_fields = getattr(getattr(stage, "io", None), "output_fields", ())
        return {field: self._serialize_session_value(getattr(session, field)) for field in output_fields}

    @classmethod
    def _serialize_session_value(cls, value: Any) -> Any:
        """递归序列化 session 字段值为 JSON 安全形态。

        Path → str；域对象（BridgeCache / Cluster / ClusterItem / Sentence /
        SplitPoint / SilenceSegment）→ to_dict()；list / dict 递归；其余原样返回。
        """
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (BridgeCache, Cluster, ClusterItem, Sentence, SplitPoint, SilenceSegment)):
            return value.to_dict()
        if isinstance(value, list):
            return [cls._serialize_session_value(v) for v in value]
        if isinstance(value, dict):
            return {k: cls._serialize_session_value(v) for k, v in value.items()}
        return value

    def _populate_session(self, session: SessionData, stage_key: str, cached_dict: dict) -> None:
        """缓存命中时按 stage_key 把 artifact dict 的域对象字段重建进 session。

        逐项 try/except 防御旧 artifact 中 stringified ndarray
        （嵌入为字符串 → 该项跳过或降级，warning 日志）。

        Args:
            session: 会话状态（就地修改）
            stage_key: stage 键
            cached_dict: _try_cache_hit 返回的 artifact dict
        """
        if not cached_dict:
            return

        if stage_key == "denoise":
            if cached_dict.get("audio_path"):
                session.audio_path = Path(cached_dict["audio_path"])
            session.audio_duration = float(cached_dict.get("audio_duration") or session.audio_duration)
            session.audio_sample_rate = int(cached_dict.get("audio_sample_rate") or session.audio_sample_rate)

        elif stage_key == "vad_silence_derivation":
            session.silence_segments = [SilenceSegment.from_dict(d) for d in cached_dict.get("silence_segments") or []]
            session.speech_segments = list(cached_dict.get("speech_segments") or [])

        elif stage_key == "three_level_split":
            session.chunks = list(cached_dict.get("chunks") or [])
            session.split_points = self._reconstruct_split_points(cached_dict.get("split_points") or [])

        elif stage_key == "bridge_cache_builder":
            bridges = self._rebuild_bridge_caches(cached_dict.get("bridge_caches") or [])
            session.bridge_caches = bridges
            # 生产 run() 把 bridge 就地挂到 sp.bridge；materialize_to_disk 读 sp.bridge，
            # 缓存命中路径必须同样挂回（split_idx == SplitPoint.idx，见 _build_bridge_cache）
            bridge_by_idx = {b.split_idx: b for b in bridges}
            for sp in session.split_points:
                if isinstance(sp, SplitPoint) and sp.idx in bridge_by_idx:
                    sp.bridge = bridge_by_idx[sp.idx]

        elif stage_key == "moss_raw":
            session.chunks = list(cached_dict.get("chunks") or [])

        elif stage_key == "merge_adjacent_segments":
            session.chunks = list(cached_dict.get("chunks") or [])
            session.merge_stats = dict(cached_dict.get("merge_stats") or {})

        elif stage_key == "segment_embedding_extractor":
            session.local_speaker_aggregated = dict(cached_dict.get("local_speaker_aggregated") or {})
            session.short_speakers = list(cached_dict.get("short_speakers") or [])
            session.speaker_index = dict(cached_dict.get("speaker_index") or {})
            session.overlap_debug_records = list(cached_dict.get("overlap_debug_records") or [])
            if cached_dict.get("segment_embeddings_npz_path"):
                session.segment_embeddings_npz_path = Path(cached_dict["segment_embeddings_npz_path"])

        elif stage_key == "layer2_cluster":
            session.cluster_mapping = dict(cached_dict.get("cluster_mapping") or {})
            session.clusters = self._rebuild_clusters(cached_dict.get("clusters") or [])
            session.global_speaker_count = int(cached_dict.get("global_speaker_count") or 0)
            session.short_speakers = list(cached_dict.get("short_speakers") or [])

        elif stage_key == "bridge_validation":
            session.cluster_mapping = dict(cached_dict.get("cluster_mapping") or {})
            session.bridge_conflicts = dict(cached_dict.get("bridge_conflicts") or {})

        elif stage_key == "final_merge_dedup":
            session.final_segments = self._reconstruct_sentences(cached_dict.get("final_segments") or [])
            session.coverage = dict(cached_dict.get("coverage") or {})
            session.split_ratio = dict(cached_dict.get("split_ratio") or {})

        elif stage_key == "correction":
            session.sentences = self._reconstruct_sentences(cached_dict.get("sentences") or [])

        elif stage_key == "minutes":
            report_dict = cached_dict.get("report")
            if isinstance(report_dict, dict):
                session.report = self._reconstruct_meeting_report(report_dict)

    @staticmethod
    def _rebuild_bridge_caches(raw: list[dict]) -> list[BridgeCache]:
        """重建 BridgeCache 列表（旧 artifact stringified ndarray 的项跳过 + warning）。"""
        result: list[BridgeCache] = []
        for d in raw:
            try:
                result.append(BridgeCache.from_dict(d))
            except Exception as e:
                logger.warning("Skipping unrecoverable BridgeCache (stringified ndarray?): %s", e)
        return result

    @staticmethod
    def _rebuild_clusters(raw: list[dict]) -> list[Cluster]:
        """重建 Cluster 列表（旧 artifact stringified ndarray 的簇跳过 + warning）。"""
        result: list[Cluster] = []
        for d in raw:
            try:
                result.append(Cluster.from_dict(d))
            except Exception as e:
                logger.warning("Skipping unrecoverable Cluster (stringified ndarray?): %s", e)
        return result

    def _materialize_from_session(
        self, stage: Any, stage_key: str, session: SessionData, source_dir: str | None = None
    ) -> None:
        """缓存命中 / 执行后物化磁盘产物（P4：失败仅 warning，不阻断主流程）。

        moss_td 契约 stage 调 ``stage.materialize_to_disk(session)``；
        common stage（无 materialize_to_disk）直接返回。
        跨 job 缓存命中（source_dir 非空）且 stage 为 segment_embedding_extractor 时，
        额外 best-effort 复制源目录 npz（A-lite）。

        Args:
            stage: stage 实例
            stage_key: stage 键（日志用；stage 实例无 name 属性）
            session: 会话状态
            source_dir: 源 job 输出目录（跨 job 缓存命中）；None 表示无需复制
        """
        if not hasattr(stage, "materialize_to_disk"):
            return
        try:
            stage.materialize_to_disk(session)
        except Exception:
            logger.warning("Failed to materialize disk outputs for %s", stage_key, exc_info=True)
            return
        if source_dir and stage_key == "segment_embedding_extractor" and session.meeting_dir:
            _copy_npz_best_effort(session.meeting_dir / "05_embeddings", source_dir)

    @staticmethod
    def _summarize_stage_output(stage_key: str, result: Any) -> str:
        """生成 stage 输出 context keys 的摘要（用于审计日志）。

        依据 STAGE_OUTPUTS 声明决定摘要哪些 key：
        - list[str] -> 指定 keys
        - None -> result dict 的全部 keys（多键展开阶段）
        - str -> 单 key 阶段；result 非 dict 时直接摘要 result 本身
        """
        outputs = STAGE_OUTPUTS.get(stage_key, stage_key)
        if outputs is None:
            keys = list(result.keys()) if isinstance(result, dict) else []
        elif isinstance(outputs, list):
            keys = outputs
        else:
            keys = [outputs]
        if not keys or not isinstance(result, dict):
            return _summarize_value(result)
        return ", ".join(f"{k}={_summarize_value(result.get(k))}" for k in keys)

    @staticmethod
    def _merge_speaker_map(
        external_map: dict | None,
        speaker_matches: dict,
    ) -> dict | None:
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

    # ----------------------------------------------------------
    # 输入/输出映射
    # ----------------------------------------------------------
    @staticmethod
    def _extract_result(stage_key: str, result: Any) -> dict:
        """阶段结果映射到 context key。

        - 单键 dict（如 correction -> {sentences: [...]}）-> 展开取内层值
        - 多键 dict + key=None -> 直接展开到 context
        - 多键 dict + key=list[str] -> 展开为指定 keys（如 three_level_split）
        - 多键 dict + key=字符串 -> 包裹到输出 key 下
        - 非 dict -> 按输出 key 包裹
        """
        raw_key = STAGE_OUTPUTS.get(stage_key, stage_key)
        # list[str] 表示多键 dict，展开为指定 keys
        if isinstance(raw_key, list) and isinstance(result, dict):
            expanded: dict[str, Any] = {}
            for k in raw_key:
                if k in result:
                    expanded[k] = result[k]
            # 如果有未列出的 keys，也一并展开
            for k, v in result.items():
                if k not in expanded:
                    expanded[k] = v
            return expanded
        # None key 表示多键 dict，直接展开（funasr_full 等）
        if raw_key is None and isinstance(result, dict) and len(result) > 1:
            return dict(result)
        # At this point, raw_key is guaranteed to be str
        assert isinstance(raw_key, str), f"expected str key, got {type(raw_key)}"
        if isinstance(result, dict):
            if raw_key in result and len(result) == 1:
                return {raw_key: result[raw_key]}
            if raw_key not in result:
                # 期望的输出 key 不在 dict 中（如 stage8 的 artifact 是
                # {"meta": ..., "topics": ..., "summary": ...}，不含 "report"），
                # 将整个 dict 包裹到输出 key 下
                return {raw_key: result}
            # key 在 dict 中但多键 -> 直接展开（理论上不应出现）
            return dict(result)
        return {raw_key: result}

    def _update_context(self, context: dict, stage_key: str, result: Any) -> None:
        context.update(self._extract_result(stage_key, result))

    def _record_trace(self, trace: StageTrace, stage_name: str, result: Any) -> None:
        """记录阶段产物统计到 StageTrace。

        遍历 result dict 的每个值，对非空 list 类型记录统计。
        """
        if not isinstance(result, dict):
            return
        for key, value in result.items():
            if isinstance(value, list) and value:
                trace_name = f"{stage_name}.{key}"
                # 推断 item_type
                first = value[0]
                if isinstance(first, dict):
                    item_type = first.get("item_type", "segment")
                else:
                    item_type = getattr(first, "item_type", "segment")
                trace.record(trace_name, value, item_type=item_type)

    def _resolve_stage(self, stage_key: str, stage_name: str, config_section) -> Any:
        """解析 stage 实例：优先 self.stages 预实例化，缺失时动态实例化。

        Args:
            stage_key: stage 键
            stage_name: stage 显示名
            config_section: 对应 stage 配置段

        Returns:
            stage 实例
        """
        instance = self.stages.get(stage_key)
        if instance is not None:
            return instance
        return self._lazy_instantiate(stage_key, stage_name, config_section)

    # ----------------------------------------------------------
    # 动态实例化（legacy/moss 占位阶段）
    # ----------------------------------------------------------
    def _lazy_instantiate(self, stage_key: str, stage_name: str, config_section) -> Any:
        """
        从 STAGE_REGISTRY 动态实例化 stage。

        对于未在 __init__ 预实例化的阶段（如 moss 链路），从注册表获取类并实例化。
        """
        from meeting_minutes_agent.orchestration.stage_registry import STAGE_REGISTRY

        if stage_key not in STAGE_REGISTRY:
            raise KeyError(
                f"Stage {stage_key!r} 未在 STAGE_REGISTRY 中注册。可用 keys: {sorted(STAGE_REGISTRY.keys())}"
            )

        _display_name, stage_cls, config_key = STAGE_REGISTRY[stage_key]

        # 缓存类引用，避免重复查找
        if stage_key not in self._stage_class_cache:
            self._stage_class_cache[stage_key] = stage_cls

        try:
            # 尝试用 config_section 实例化
            instance = stage_cls(config_section)
            logger.info(
                "Lazy instantiated stage %s from registry (cls=%s)",
                stage_name,
                stage_cls.__name__,
            )
            # 注册到 self.stages，后续直接使用
            self.stages[stage_key] = instance
            return instance
        except Exception as e:
            logger.warning(
                "Lazy instantiation failed for %s (cls=%s, config=%s): %s",
                stage_name,
                stage_cls.__name__,
                config_key,
                e,
            )
            raise

    # ----------------------------------------------------------
    # Stage 0 特殊缓存
    # ----------------------------------------------------------
    def _check_denoise_skipped(self, job_key: str, audio_hash: str, config_section, stage_key: str) -> bool:
        """检查 denoise 阶段的 denoise_skipped 缓存"""
        config_hash = hash_config_section(config_section)
        cache_key = f"denoise_skipped:{audio_hash}:{config_hash}"

        cached_run = self.store.get_successful_stage(job_key, "stage0_denoise", cache_key)
        if cached_run:
            logger.info(
                "Stage0 cache HIT: denoise_skipped (audio_hash=%s...)",
                audio_hash[:16] if audio_hash else "none",
            )
            self.store.log(job_key, "stage0_denoise", "INFO", "Cache hit: denoise_skipped")
            self.store.metric(job_key, "stage0_denoise", "cache_hit", 1.0)
            return True
        return False

    def _load_original_audio(self, audio_path: str):
        from meeting_minutes_agent.utils.audio_io import load_audio

        return load_audio(
            audio_path,
            target_sr=self.cfg.audio.target_sample_rate,
            channels=self.cfg.audio.channels,
        )

    # ----------------------------------------------------------
    # DAG Runner + Cache 层（AB 测试）
    # ----------------------------------------------------------

    def run_pipeline(
        self,
        audio_path: str,
        meeting_dir: Path,
        variant_overrides: dict[str, dict[str, Any]] | None = None,
        pipeline_type: str = "meeting_moss_v2",
    ) -> dict[str, dict[str, Any]]:
        """多变体并行运行管线（DAG Runner）。

        Args:
            audio_path: 音频文件路径
            meeting_dir: 会议输出目录
            variant_overrides: 变体覆盖 {variant_name: {config_key: value}}
            pipeline_type: pipeline 类型

        Returns:
            所有变体的运行结果 {variant_name: manifest}
        """
        from meeting_minutes_agent.pipeline import (
            PIPELINE_VERSION,
            STAGES,
            audio_hash,
            stage_key,
        )

        audio_hash_val = audio_hash(audio_path)
        # 加载音频（所有变体共享）
        audio = self._load_original_audio(audio_path)

        upstream_keys: dict[str, str] = {}
        results: dict[str, dict[str, Any]] = {}

        # 枚举变体：默认使用 cfg.embedding.model_name 作为单一变体
        variants = self._enumerate_variants(self.cfg, variant_overrides, pipeline_type)

        for variant_name, variant_cfg in variants:
            manifest: dict[str, Any] = {
                "meeting": meeting_dir.name,
                "variant": variant_name,
                "pipeline_type": pipeline_type,
                "pipeline_version": PIPELINE_VERSION,
                "stages": {},
            }

            # 每个变体维护独立 context（阶段间数据传递）
            context: dict[str, Any] = {
                "job_key": f"ab_test_{variant_name}",
                "meeting_dir": meeting_dir,
                "audio": audio,
                "meta": {},
                "sentences": [],
            }

            for spec in STAGES:
                # 计算 stage_key
                key = stage_key(spec, variant_cfg, upstream_keys, audio_hash_val)
                cache_path = meeting_dir / "_cache" / spec.dir_name / key

                # Cache hit 检测（.done 标记）
                done_flag = cache_path / ".done"
                if done_flag.exists():
                    logger.info("[cache hit] %s key=%s variant=%s", spec.name, key, variant_name)
                else:
                    logger.info("[run]       %s key=%s variant=%s", spec.name, key, variant_name)
                    cache_path.mkdir(parents=True, exist_ok=True)

                    # 解析上游依赖路径
                    upstream_dirs = self._cache_path_for_deps(spec, upstream_keys, meeting_dir)

                    # 运行阶段
                    result = self._run_single_stage(
                        spec.name,
                        variant_cfg,
                        upstream_dirs,
                        cache_path,
                        meeting_dir,
                        audio=context.get("audio"),
                        sentences=context.get("sentences", []),
                        meta=context.get("meta", {}),
                    )

                    # 将结果写入 context（供下游阶段使用）
                    self._store_result(context, spec.name, result)

                    # 标记 done
                    done_flag.touch()

                upstream_keys[spec.name] = key
                manifest["stages"][spec.name] = {
                    "key": key,
                    "cache_path": str(cache_path),
                    "dir_name": spec.dir_name,
                }

            # 建 run view
            run_dir = meeting_dir / "runs" / variant_name
            self.materialize_view(run_dir, manifest)
            _write_json(run_dir / "_run_manifest.json", manifest)

            results[variant_name] = manifest

        return results

    def _store_result(self, context: dict[str, Any], stage_name: str, result: Any) -> None:
        """将阶段结果存储到 context 中。

        根据 STAGE_OUTPUTS 映射，将阶段输出写入 context 的对应 key。

        Args:
            context: 当前运行 context
            stage_name: 阶段名
            result: 阶段输出
        """
        # 使用 STAGE_OUTPUTS 映射
        raw_output_key = STAGE_OUTPUTS.get(stage_name) or stage_name
        # STAGE_OUTPUTS values can be str | list[str]; only str is valid as dict key
        if isinstance(raw_output_key, list):
            # list key means multi-key dict — expand directly
            if isinstance(result, dict):
                context.update(result)
            return

        if isinstance(result, dict):
            # 单键 dict → 展开取内层值
            if len(result) == 1:
                inner_key = next(iter(result))
                context[inner_key] = result[inner_key]
            else:
                # 多键 dict → 按 output_key 存储
                if raw_output_key == stage_name:
                    # 无映射，直接展开
                    context.update(result)
                else:
                    context[raw_output_key] = result
        else:
            # 非 dict → 按 output_key 包裹
            context[raw_output_key] = result

    def _enumerate_variants(
        self,
        cfg: Any,
        variant_overrides: dict[str, dict[str, Any]] | None,
        pipeline_type: str,
    ) -> list[tuple[str, Any]]:
        """枚举变体配置列表。

        Args:
            cfg: 全局配置
            variant_overrides: 变体覆盖
            pipeline_type: pipeline 类型

        Returns:
            [(variant_name, variant_cfg), ...]
        """
        if variant_overrides:
            # 显式变体列表
            return [(name, self._apply_overrides(cfg, overrides)) for name, overrides in variant_overrides.items()]

        # 默认：使用 cfg.embedding.model_name 作为单一变体
        model_name = getattr(cfg.embedding, "model_name", "redimnet2")
        return [(model_name, cfg)]

    @staticmethod
    def _apply_overrides(cfg: Any, overrides: dict[str, Any]) -> Any:
        """应用变体覆盖到配置副本。"""
        from copy import deepcopy

        cfg_dict = deepcopy(cfg.model_dump(mode="json", by_alias=True))
        for key_path, value in overrides.items():
            parts = key_path.split(".")
            obj = cfg_dict
            for part in parts[:-1]:
                obj = obj.get(part, {})
            if isinstance(obj, dict) and parts[-1] in obj:
                obj[parts[-1]] = value
        # Reconstruct config using the same class as the original
        cfg_type = type(cfg)
        return cfg_type(**cfg_dict)

    def _cache_path_for_deps(
        self,
        spec: "StageSpec",
        upstream_keys: dict[str, str],
        meeting_dir: Path,
    ) -> dict[str, Path]:
        """解析上游依赖的 cache 路径。

        Args:
            spec: 当前阶段规格
            upstream_keys: 上游阶段指纹
            meeting_dir: 会议目录

        Returns:
            {stage_name: cache_path}
        """
        from meeting_minutes_agent.pipeline import STAGES as ALL_STAGES

        result: dict[str, Path] = {}
        for dep_name in spec.depends_on:
            dep_spec = next((s for s in ALL_STAGES if s.name == dep_name), None)
            if dep_spec is None:
                continue
            dep_key = upstream_keys.get(dep_name)
            if dep_key is None:
                continue
            dep_cache_path = meeting_dir / "_cache" / dep_spec.dir_name / dep_key
            result[dep_name] = dep_cache_path
        return result

    def _run_single_stage(
        self,
        stage_name: str,
        variant_cfg: Any,
        upstream_dirs: dict[str, Path],
        cache_path: Path,
        meeting_dir: Path,
        audio: Any = None,
        sentences: list[Any] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """运行单个阶段（DAG Runner 路径）。

        复用现有 run_stage 的输入提取逻辑，通过 context 传递数据。

        Args:
            stage_name: 阶段名（registry key，如 "moss_raw"）
            variant_cfg: 变体配置（AppConfig）
            upstream_dirs: 上游依赖 cache 路径
            cache_path: 当前阶段 cache 路径
            meeting_dir: 会议目录
            audio: 音频输入（AudioInput）
            sentences: 句子列表（用于 correction/minutes）
            meta: 会议元数据

        Returns:
            阶段结果 dict
        """
        from meeting_minutes_agent.orchestration.stage_registry import STAGE_REGISTRY

        # 找到对应的 registry entry
        registry_entry = None
        for key, (display_name, stage_cls, config_key) in STAGE_REGISTRY.items():
            if key == stage_name:
                registry_entry = (key, display_name, stage_cls, config_key)
                break

        if registry_entry is None:
            logger.warning("Stage %s not found in registry, skipping", stage_name)
            return {}

        _, _stage_display, stage_cls, config_key = registry_entry

        # 实例化阶段
        config_section = getattr(variant_cfg, config_key, None)
        stage_instance = stage_cls(config_section)

        # 构建 context（复用现有 run_stage 的 context 结构）
        context: dict[str, Any] = {
            "job_key": f"ab_test_{variant_cfg.embedding.model_name}",
            "meeting_dir": meeting_dir,
            "audio": audio,
            "meta": meta or {},
            "sentences": sentences or [],
            "upstream_dirs": upstream_dirs,
            "cache_path": cache_path,
        }

        # Session 分派（v3.0：_execute_stage 统一入口）
        session = self._get_session(context)
        start = time.time()
        try:
            result = self._execute_stage(stage_instance, session, context, config_section)
            logger.info(
                "DAG[%s]: %.2fs",
                stage_name,
                time.time() - start,
            )
            return result or {}
        except Exception as e:
            logger.error(
                "DAG[%s] failed after %.2fs: %s",
                stage_name,
                time.time() - start,
                e,
                exc_info=True,
            )
            raise

    def materialize_view(
        self,
        run_dir: Path,
        manifest: dict[str, Any],
    ) -> None:
        """创建 run view（symlink + manifest 兜底）。

        Args:
            run_dir: run view 目录
            manifest: 阶段 manifest 数据
        """
        run_dir.mkdir(parents=True, exist_ok=True)

        # 尝试 symlink
        has_symlink_priv = self._has_symlink_privilege()
        stages = manifest.get("stages", {})

        for stage_name, info in stages.items():
            stage_dir = info.get("dir_name", "")
            cache_path = Path(info.get("cache_path", ""))
            link_path = run_dir / stage_dir

            if link_path.exists() or link_path.is_symlink():
                link_path.unlink(missing_ok=True)

            if has_symlink_priv:
                try:
                    link_path.symlink_to(cache_path, target_is_directory=True)
                except OSError:
                    # symlink 失败，fallback 到 manifest
                    has_symlink_priv = False
                    break

        if not has_symlink_priv:
            # Manifest 兜底：记路径
            _write_json(run_dir / "_run_manifest.json", manifest)

    @staticmethod
    def _has_symlink_privilege() -> bool:
        """检查是否有创建 symlink 的权限。"""
        if sys.platform != "win32":
            return True
        # Windows: 检查是否有开发者模式或管理员权限
        try:
            import tempfile

            test_link = Path(tempfile.gettempdir()) / ".claude_symlink_test"
            test_target = Path(tempfile.gettempdir()) / ".claude_symlink_target"
            test_target.mkdir(exist_ok=True)
            try:
                test_link.symlink_to(test_target, target_is_directory=True)
                test_link.unlink()
                return True
            except OSError:
                return False
            finally:
                if test_link.exists():
                    test_link.unlink()
        except Exception:
            return False

    def _reconstruct_meeting_report(self, report_dict: dict[str, Any]) -> Any:
        """将缓存反序列化后的 dict 恢复为 MeetingReport 对象。

        委托给 MeetingReport.from_dict（单一还原实现，与 asdict 序列化对称）。
        缓存存储时 dataclass 被序列化为 dict，反序列化后失去对象类型，
        下游 _build_result / _write_report 访问 report.meta 会失败。

        Args:
            report_dict: 从缓存加载的 dict（含 meta, topics, summary, markdown）

        Returns:
            MeetingReport 对象
        """
        from meeting_minutes_agent.schemas import MeetingReport

        return MeetingReport.from_dict(report_dict)

    def _sync_session_to_context(self, session: SessionData, context: dict, stage_key: str) -> None:
        """用 session 上的 canonical 域对象回填 context，覆盖序列化 dict 形态。

        run_stage 的 context.update / _update_context 会把 artifact dict
        （Sentence.to_dict / MeetingReport 的 asdict 序列化）写回 context，
        覆盖 _run_common_stage / _populate_session 设置的域对象（Sentence /
        MeetingReport），导致下游 _finalize 的 compute_metrics / renderer 访问
        .start / .end / report.meta 时抛 AttributeError。此方法在 fresh /
        cache-hit 两条路径执行后，按阶段用 session 上的对象回填对应 context key，
        保证 context 中始终是域对象而非 dict。

        按阶段回填（避免无条件覆盖所有 key 引入陈旧数据）：
        - final_merge_dedup → context["final_segments"]
        - correction        → context["sentences"]
        - minutes           → context["report"]

        Args:
            session: 当前 SessionData（持有域对象）
            context: pipeline 上下文 dict
            stage_key: 阶段功能名
        """
        if stage_key == "final_merge_dedup":
            if session.final_segments:
                context["final_segments"] = session.final_segments
        elif stage_key == "correction":
            if session.sentences:
                context["sentences"] = session.sentences
        elif stage_key == "minutes":
            report = getattr(session, "report", None)
            if report is not None and not isinstance(report, dict):
                context["report"] = report

    @staticmethod
    def _reconstruct_sentences(sentences_dict: list[dict[str, Any]]) -> list:
        """将缓存反序列化后的 dict 列表恢复为 Sentence 对象（双形态兼容）。

        - 旧形态（含 speaker_id 字段）：按旧字段映射手工构造；
        - 新形态（Sentence.to_dict，含 global_speaker 字段）：Sentence.from_dict 还原。
        逐项 try/except：无法还原的项跳过（warning），不阻断整体恢复。

        Args:
            sentences_dict: 从缓存加载的 dict 列表

        Returns:
            Sentence 对象列表
        """

        result: list[Sentence] = []
        for d in sentences_dict:
            try:
                if "global_speaker" in d:
                    # 新形态（Sentence.to_dict）：from_dict 还原
                    result.append(Sentence.from_dict(d))
                else:
                    # 旧形态（speaker_id 字段）：按旧字段映射手工构造
                    result.append(
                        Sentence(
                            speaker_id=d.get("speaker_id"),
                            start=float(d["start"]),
                            end=float(d["end"]),
                            text=d.get("text", ""),
                            segment_ids=d.get("segment_ids", []),
                            text_original=d.get("text_original"),
                            correction_reason=d.get("correction_reason", ""),
                            match_score=d.get("match_score"),
                            match_method=d.get("match_method"),
                            display_name=d.get("display_name"),
                        )
                    )
            except Exception as e:
                logger.warning("Skipping unrecoverable Sentence: %s", e)
        return result

    def _reconstruct_split_points(self, split_points_dict: list[dict[str, Any]]) -> list:
        """将缓存反序列化后的 dict 列表恢复为 SplitPoint 对象（防御式）。

        逐项 try/except：旧 artifact 中 bridge 嵌入可能是 stringified ndarray，
        from_dict 失败时先降级为 bridge=None 重试；仍失败则跳过该项（warning）。

        Args:
            split_points_dict: 从缓存加载的 dict 列表

        Returns:
            SplitPoint 对象列表
        """
        result: list[SplitPoint] = []
        for d in split_points_dict:
            try:
                result.append(SplitPoint.from_dict(d))
            except Exception as e:
                if isinstance(d.get("bridge"), dict):
                    try:
                        result.append(SplitPoint.from_dict({**d, "bridge": None}))
                        logger.warning("SplitPoint bridge 不可还原（stringified ndarray?），降级为 bridge=None: %s", e)
                        continue
                    except Exception:
                        pass
                logger.warning("Skipping unrecoverable SplitPoint: %s", e)
        return result

    # ----------------------------------------------------------
    # 缓存命中时物化磁盘产物（跨 job / 跨模型命中兜底）
    # ----------------------------------------------------------
    def _resolve_source_output_dir(self, cached_run: Any) -> str | None:
        """跨 job 缓存命中时解析源 job 输出目录（A-lite，best-effort）。

        ``cached_run`` 生产环境为 ``sqlite3.Row``（``SELECT * FROM stage_runs``，
        含 ``job_key`` 列）；测试 mock 可能是缺 ``job_key`` 的 dict。任何缺失 /
        异常都返回 None（``_copy_npz_best_effort`` 内部据此跳过），绝不阻断
        缓存命中主流程。

        Args:
            cached_run: 命中的 stage_runs 行（sqlite3.Row 或 dict）

        Returns:
            源 job 输出目录路径字符串；无法解析时返回 None。
        """
        try:
            if "job_key" not in cached_run.keys():
                return None
            return self.store.get_output_dir(cached_run["job_key"])
        except Exception as exc:
            logger.warning("StageRunner: resolve source output dir failed: %s", exc)
            return None
