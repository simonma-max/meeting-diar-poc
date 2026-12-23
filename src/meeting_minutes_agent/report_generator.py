"""ReportGenerator — 独立于 Pipeline 的报告生成器。

职责：
- 从 pipeline context 构建（from_context）
- 从已有产物目录构建（from_artifacts）
- 生成 transcript、report、subtitles、meta 等产物

设计原则：
1. ReportGenerator 是纯编排器：不持有 pipeline 内部状态，只接受数据参数
2. from_artifacts 是核心新能力：从磁盘产物目录加载数据，不依赖 pipeline context
3. 内部走 StageRunner：correction / minutes 阶段仍通过 StageRunner 执行
4. 渲染函数保持纯函数：已有的 render_transcript 等保持不变
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from meeting_minutes_agent.config import AppConfig
    from meeting_minutes_agent.schemas import MeetingReport, Sentence
    from meeting_minutes_agent.services.llm_service import LLMService
    from meeting_minutes_agent.storage.db import PipelineStore

from meeting_minutes_agent.orchestration.stage_runner import StageRunner
from meeting_minutes_agent.utils.logging import get_logger
from meeting_minutes_agent.writers.writer import OutputWriter

logger = get_logger(__name__)


@dataclass
class ReportGenerator:
    """独立于 Pipeline 的报告生成器。

    Args:
        sentences: 转录句子列表
        speaker_map: 说话人映射
        cfg: 配置对象（可选，from_artifacts 可能缺失）
        store: 数据库存储（可选）
        llm_service: LLM 服务（可选）
        audio_path: 音频文件路径（可选）
        audio_hash: 音频哈希（可选）
        stage_executions: 阶段执行记录（可选）
        output_dir: 输出目录
        job_key: job 键（可选）
        job_type: job 类型（asr / report）
        template: 报告模板（可选）
        report: pipeline 已生成的 MeetingReport（可选；存在时 write_report 跳过 LLM 重跑直接写入）
    """

    sentences: list[Sentence | dict[str, Any]]
    speaker_map: dict[str, str]
    cfg: AppConfig | None = None
    store: PipelineStore | None = None
    llm_service: LLMService | None = None
    audio_path: str | None = None
    audio_hash: str | None = None
    stage_executions: list[dict[str, Any]] | None = None
    output_dir: Path | None = None
    job_key: str | None = None
    job_type: str = "asr"
    template: str | None = None
    report: MeetingReport | None = None

    # 内部状态
    _meta: dict[str, Any] = field(default_factory=dict)
    _metrics: dict[str, Any] = field(default_factory=dict)
    _stage_runner: StageRunner | None = field(default=None, repr=False)

    # ============================================================
    # 工厂方法
    # ============================================================

    @classmethod
    def from_context(
        cls,
        context: dict[str, Any],
        *,
        store: PipelineStore | None = None,
        llm_service: LLMService | None = None,
        audio_path: str | None = None,
        audio_hash: str | None = None,
        stage_executions: list[dict[str, Any]] | None = None,
        template: str | None = None,
    ) -> ReportGenerator:
        """从 pipeline context dict 构建 ReportGenerator。

        Args:
            context: pipeline 运行上下文
            store: 数据库存储
            llm_service: LLM 服务
            audio_path: 音频文件路径
            audio_hash: 音频哈希
            stage_executions: 阶段执行记录
            template: 报告模板

        Returns:
            ReportGenerator 实例
        """
        sentences = context.get("final_segments", [])
        speaker_map = context.get("speaker_map", {})
        cfg = context.get("cfg") or context.get("config")
        output_dir = context.get("meeting_dir")
        job_key = context.get("job_key")

        if not sentences:
            raise ValueError("context 中缺少 'final_segments'")

        # pipeline 跑完 minutes 阶段后 context["report"] 应为 MeetingReport 对象；
        # 若为 dict（旧缓存/序列化残留）则重建，避免 write_report 重跑 LLM
        report = context.get("report")
        if isinstance(report, dict):
            from meeting_minutes_agent.schemas import MeetingReport

            try:
                report = MeetingReport.from_dict(report)
            except Exception as e:
                logger.warning("context['report'] dict 重建失败，将重跑 LLM: %s", e)
                report = None

        return cls(
            sentences=sentences,
            speaker_map=speaker_map,
            cfg=cfg,
            store=store,
            llm_service=llm_service,
            audio_path=audio_path,
            audio_hash=audio_hash,
            stage_executions=stage_executions,
            output_dir=Path(output_dir) if output_dir else None,
            job_key=job_key,
            job_type=context.get("job_type", "asr"),
            template=template,
            report=report,
            _meta=dict(context.get("meta") or {}),
        )

    @classmethod
    def from_artifacts(
        cls,
        meeting_dir: Path,
        *,
        store: PipelineStore | None = None,
        cfg: AppConfig | None = None,
        llm_service: LLMService | None = None,
        audio_path: str | None = None,
        audio_hash: str | None = None,
        template: str | None = None,
    ) -> ReportGenerator:
        """从已有产物目录构建 ReportGenerator。

        核心新能力：不依赖 pipeline context，直接从磁盘加载数据。

        Args:
            meeting_dir: 产物目录路径
            store: 数据库存储
            cfg: 配置对象（可选，缺失时降级）
            llm_service: LLM 服务
            audio_path: 音频文件路径
            audio_hash: 音频哈希
            template: 报告模板

        Returns:
            ReportGenerator 实例

        Raises:
            FileNotFoundError: final_transcript.json 不存在
        """
        # 加载 final_transcript.json
        transcript_path = meeting_dir / "08_final" / "final_transcript.json"
        if not transcript_path.exists():
            raise FileNotFoundError(
                f"final_transcript.json 不存在: {transcript_path}. 请先运行 ASR pipeline 或提供有效的产物目录。"
            )

        transcript_data = json.loads(transcript_path.read_text(encoding="utf-8"))
        sentences = transcript_data.get("segments", [])
        if not sentences:
            raise ValueError(f"final_transcript.json 中缺少 'segments' 字段: {transcript_path}")

        # 加载 speaker_map
        speaker_map: dict[str, str] = {}
        speaker_agg_path = meeting_dir / "05_embeddings" / "local_speaker_aggregated.json"
        if speaker_agg_path.exists():
            speaker_agg = json.loads(speaker_agg_path.read_text(encoding="utf-8"))
            # 构建 speaker_map: local_speaker -> display_name
            for chunk_key, chunk_data in speaker_agg.items():
                for spk_label, spk_info in chunk_data.items():
                    if isinstance(spk_info, dict):
                        display_name = spk_info.get("display_name", spk_label)
                        speaker_map[spk_label] = display_name

        # 加载 quality_report.json
        metrics: dict[str, Any] = {}
        quality_path = meeting_dir / "09_audit" / "quality_report.json"
        if quality_path.exists():
            metrics = json.loads(quality_path.read_text(encoding="utf-8"))

        # 加载 pipeline_config.yaml
        if cfg is None:
            config_path = meeting_dir / "00_meta" / "pipeline_config.yaml"
            if config_path.exists():
                import yaml as yaml_lib

                cfg = yaml_lib.safe_load(config_path.read_text(encoding="utf-8"))

        return cls(
            sentences=sentences,
            speaker_map=speaker_map,
            cfg=cfg,
            store=store,
            llm_service=llm_service,
            audio_path=audio_path,
            audio_hash=audio_hash,
            output_dir=meeting_dir,
            job_type="report",
            template=template,
            _metrics=metrics,
        )

    # ============================================================
    # 写入方法
    # ============================================================

    def write_transcript(self) -> list[Path]:
        """生成 transcript 产物。

        输出:
        - _transcript.md（时间线转录稿）
        - _raw_transcript.md（原始转录稿，text_original）
        - segments.json（segments JSON）
        - metrics.json（质量指标）

        Returns:
            输出文件路径列表
        """
        if self.output_dir is None:
            raise RuntimeError("output_dir 未设置，无法写入产物")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_paths: list[Path] = []

        # 1. _transcript.md（时间线转录稿）
        transcript_md = render_transcript(self.sentences, self._meta, self.speaker_map)
        transcript_path = self.output_dir / "_transcript.md"
        transcript_path.write_text(transcript_md, encoding="utf-8")
        output_paths.append(transcript_path)
        logger.info("写入 transcript: %s", transcript_path)

        # 2. _raw_transcript.md（原始转录稿）
        raw_transcript_md = render_raw_transcript(self.sentences, self._meta, self.speaker_map)
        raw_transcript_path = self.output_dir / "_raw_transcript.md"
        raw_transcript_path.write_text(raw_transcript_md, encoding="utf-8")
        output_paths.append(raw_transcript_path)
        logger.info("写入 raw transcript: %s", raw_transcript_path)

        # 3. segments.json
        segments_path = self.output_dir / "segments.json"
        segments_data = [self._sentence_to_dict(s) for s in self.sentences]
        segments_path.write_text(
            json.dumps(segments_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        output_paths.append(segments_path)
        logger.info("写入 segments: %s", segments_path)

        # 4. metrics.json
        metrics_path = self.output_dir / "metrics.json"
        metrics_path.write_text(
            json.dumps(self._metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        output_paths.append(metrics_path)
        logger.info("写入 metrics: %s", metrics_path)

        return output_paths

    def write_meta(self) -> list[Path]:
        """生成 meta 产物。

        输出:
        - 00_meta/pipeline_config.yaml（配置快照）
        - 00_meta/run_manifest.json（运行清单）
        - 00_meta/stage_summary.json（阶段摘要）

        Returns:
            输出文件路径列表
        """
        if self.output_dir is None:
            raise RuntimeError("output_dir 未设置，无法写入产物")

        meta_dir = self.output_dir / "00_meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        output_paths: list[Path] = []

        # 1. pipeline_config.yaml
        if self.cfg is not None:
            import yaml as yaml_lib

            # 提取 relevant config sections
            config_data = {}
            if hasattr(self.cfg, "model_dump"):
                config_data = self.cfg.model_dump(by_alias=False, exclude_none=True)
            elif hasattr(self.cfg, "dict"):
                config_data = self.cfg.dict(by_alias=False, exclude_none=True)
            elif isinstance(self.cfg, dict):
                config_data = self.cfg

            config_path = meta_dir / "pipeline_config.yaml"
            config_path.write_text(
                yaml_lib.dump(config_data, default_flow_style=False, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            output_paths.append(config_path)
            logger.info("写入 pipeline_config.yaml: %s", config_path)

        # 2. run_manifest.json
        manifest = {
            "job_key": self.job_key,
            "job_type": self.job_type,
            "audio_path": self.audio_path,
            "audio_hash": self.audio_hash,
            "generated_at": datetime.now(UTC).isoformat(),
            "sentence_count": len(self.sentences),
            "speaker_count": len(self.speaker_map),
            "speakers": list(self.speaker_map.keys()),
        }
        manifest_path = meta_dir / "run_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        output_paths.append(manifest_path)
        logger.info("写入 run_manifest.json: %s", manifest_path)

        # 3. stage_summary.json
        stage_summary = {
            "stage_executions": self.stage_executions or [],
            "total_stages": len(self.stage_executions or []),
        }
        stage_summary_path = meta_dir / "stage_summary.json"
        stage_summary_path.write_text(
            json.dumps(stage_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        output_paths.append(stage_summary_path)
        logger.info("写入 stage_summary.json: %s", stage_summary_path)

        return output_paths

    def write_report(self) -> list[Path]:
        """生成 LLM report（_minutes.md）。

        优先使用 self.report（pipeline 已生成的 MeetingReport，跳过 LLM 重跑）；
        否则内部走 StageRunner 执行 correction + minutes 阶段。

        Returns:
            输出文件路径列表
        """
        if self.output_dir is None:
            raise RuntimeError("output_dir 未设置，无法写入产物")

        if self.cfg is None:
            logger.warning("cfg 缺失，降级为仅 transcript（无法生成 LLM report）")
            return self.write_transcript()

        # pipeline 已生成 report（full/report 模式）：直接写入，跳过 LLM 重跑
        # （重跑会因输入 hash 不同触发 cache miss，产生冗余 LLM 调用）
        if self.report is not None:
            writer = OutputWriter(self.output_dir)
            writer.write_all_outputs(
                meeting_dir=self.output_dir,
                report=self.report,
                sentences=self._to_sentence_list(self.sentences),
                meta_input=self._meta,
                speaker_map=self.speaker_map,
            )
            logger.info("report 已存在，跳过 LLM 重跑，直接写入产物")
            return self.write_transcript() + [
                self.output_dir / "_minutes.md",
            ]

        # 准备 context dict
        # 注意：correction（common stage）读 context["sentences"]，
        # minutes 读 session.sentences（由 correction 写入共享 session）
        context = {
            "sentences": self.sentences,
            "final_segments": self.sentences,
            "meta": self._meta,
            "speaker_map": self.speaker_map,
            "cfg": self.cfg,
            "config": self.cfg,
            "meeting_dir": str(self.output_dir),
            "job_key": self.job_key,
        }

        # 创建 StageRunner
        stage_runner = self._ensure_stage_runner()

        # 执行 correction 阶段（run_stage 就地写 context，返回 None）
        try:
            logger.info("执行 correction 阶段...")
            stage_runner.run_stage(context, "correction", "correction", self.cfg.llm)
        except Exception as e:
            logger.warning("correction 阶段失败，降级为 transcript: %s", e)
            return self.write_transcript()

        # 更新 sentences（correction 可能修改了 text）
        self.sentences = context.get("sentences", self.sentences)

        # 执行 minutes 阶段
        try:
            logger.info("执行 minutes 阶段...")
            stage_runner.run_stage(context, "minutes", "minutes", self.cfg.llm)
        except Exception as e:
            logger.warning("minutes 阶段失败，使用 correction 后的 transcript: %s", e)
            # 降级：仍写入 transcript
            return self.write_transcript()

        # 调用 OutputWriter 写入产物
        writer = OutputWriter(self.output_dir)
        meeting_report = context.get("report")
        if meeting_report is not None:
            # meeting_report 可能是 MeetingReport 对象或 dict
            writer.write_all_outputs(
                meeting_dir=self.output_dir,
                report=meeting_report,
                sentences=self._to_sentence_list(self.sentences),
                meta_input=self._meta,
                speaker_map=self.speaker_map,
            )
            logger.info("通过 OutputWriter 写入 LLM report 产物")
        else:
            # 降级：仅写 transcript
            logger.info("meeting_report 缺失，降级为 transcript")
            return self.write_transcript()

        return self.write_transcript() + [
            self.output_dir / "_minutes.md",
        ]

    def write_subtitles(self) -> list[Path]:
        """生成 SRT 字幕。

        Returns:
            输出文件路径列表
        """
        if self.output_dir is None:
            raise RuntimeError("output_dir 未设置，无法写入产物")

        from meeting_minutes_agent.utils.srt_renderer import render_srt

        subtitle_dir = self.output_dir / "output" / "subtitles"
        subtitle_dir.mkdir(parents=True, exist_ok=True)

        # 转换 sentences 为 Sentence 对象（如果需要）
        sentences = self._to_sentence_list(self.sentences)
        if not sentences:
            logger.warning("没有句子可用于生成 SRT")
            return []

        # 渲染原文字幕
        original_srt = render_srt(sentences, mode="monolingual")
        srt_path = subtitle_dir / "original.srt"
        srt_path.write_text(original_srt, encoding="utf-8")
        logger.info("写入 SRT 字幕: %s", srt_path)
        return [srt_path]

    @staticmethod
    def _to_sentence_list(
        sentences: list[Sentence | dict[str, Any]],
    ) -> list[Sentence]:
        """将 dict 列表转为 Sentence 列表（用于 SRT 渲染）。"""
        from meeting_minutes_agent.schemas import Sentence as SentenceType

        result: list[SentenceType] = []
        for s in sentences:
            if isinstance(s, SentenceType):
                result.append(s)
            elif isinstance(s, dict):
                result.append(
                    SentenceType(
                        speaker_id=s.get("speaker_id", s.get("speaker", "S?")),
                        start=s.get("start", 0.0),
                        end=s.get("end", 0.0),
                        text=s.get("text", ""),
                        text_original=s.get("text_original", s.get("text", "")),
                    )
                )
        return result

    def write_all(self) -> list[Path]:
        """生成全部产物。

        组合调用 write_transcript + write_report + write_subtitles。

        Returns:
            所有输出文件路径列表
        """
        all_paths: list[Path] = []

        # 1. transcript（始终生成）
        all_paths.extend(self.write_transcript())

        # 2. meta（始终生成）
        all_paths.extend(self.write_meta())

        # 3. report（LLM report，可选）
        try:
            report_paths = self.write_report()
            all_paths.extend(report_paths)
        except Exception as e:
            logger.warning("write_report 失败: %s", e)

        # 4. subtitles（可选）
        try:
            srt_paths = self.write_subtitles()
            all_paths.extend(srt_paths)
        except Exception as e:
            logger.warning("write_subtitles 失败: %s", e)

        logger.info("全部产物写入完成，共 %d 个文件", len(all_paths))
        return all_paths

    # ============================================================
    # 内部辅助
    # ============================================================

    def _ensure_stage_runner(self) -> StageRunner:
        """确保 StageRunner 已创建。

        correction/minutes 的构造器需要 (LLMConfig, LLMService) 两个参数，
        而 StageRunner._lazy_instantiate 只传一个 config_section，
        因此在此预实例化并注册到 stages_dict（与 pipeline.py 一致）。
        """
        if self._stage_runner is None:
            cfg: Any = self.cfg
            if cfg is None:
                raise RuntimeError("cfg 缺失，无法创建 StageRunner")

            # from_artifacts 降级路径可能拿到原始 YAML dict，统一转为 AppConfig
            from meeting_minutes_agent.config import AppConfig

            if not isinstance(cfg, AppConfig):
                cfg = AppConfig.model_validate(cfg)
            self.cfg = cfg

            if self.llm_service is None:
                from meeting_minutes_agent.services.llm_service import LLMService

                self.llm_service = LLMService(
                    base_url=cfg.llm.base_url,
                    model_name=cfg.llm.model_name,
                    timeout_sec=cfg.llm.timeout_sec,
                    max_retries=1,
                )

            from meeting_minutes_agent.stages.common.correction import CorrectionStage
            from meeting_minutes_agent.stages.common.minutes import MinutesStage

            self._stage_runner = StageRunner(
                config=cfg,
                store=self.store,
                stages_dict={
                    "correction": CorrectionStage(cfg.llm, self.llm_service),
                    "minutes": MinutesStage(cfg.llm, self.llm_service),
                },
            )
        return self._stage_runner

    @staticmethod
    def _sentence_to_dict(s: Sentence | dict[str, Any]) -> dict[str, Any]:
        """将 Sentence 对象或 dict 转为 dict（用于 JSON 序列化）。"""
        if isinstance(s, dict):
            return s
        import dataclasses

        if dataclasses.is_dataclass(s):
            return dataclasses.asdict(s)
        if hasattr(s, "__dict__"):
            return dict(s.__dict__)
        raise TypeError(f"Cannot convert {type(s).__name__} to dict")


def render_transcript(
    sentences: Sequence[Sentence | dict[str, Any]],
    meta: dict[str, Any] | None = None,
    speaker_map: dict[str, str] | None = None,
) -> str:
    """渲染时间线转录稿（纯函数）。

    Args:
        sentences: 句子列表
        meta: 会议元数据（可选）
        speaker_map: 说话人映射（可选）

    Returns:
        Markdown 字符串
    """
    meta = meta or {}
    speaker_map = speaker_map or {}
    lines: list[str] = []

    # 标题
    title = meta.get("title", "Meeting Transcript")
    lines.append(f"# {title}")
    lines.append("")

    # 元信息
    if meta.get("date"):
        lines.append(f"**Date:** {meta['date']}")
    if meta.get("attendees"):
        lines.append(f"**Attendees:** {', '.join(meta['attendees'])}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # 时间线
    for i, s in enumerate(sentences):
        if isinstance(s, dict):
            start = s.get("start", 0)
            end = s.get("end", 0)
            text = s.get("text", "")
            speaker = s.get("speaker_id", s.get("speaker", "S?"))
            text_original = s.get("text_original", text)
        else:
            start = getattr(s, "start", 0)
            end = getattr(s, "end", 0)
            text = getattr(s, "text", "")
            speaker = getattr(s, "speaker_id", getattr(s, "speaker", "S?"))
            text_original = getattr(s, "text_original", text)

        # 格式化时间
        start_str = _format_time(start)
        end_str = _format_time(end)

        # 说话人显示名
        display_name = speaker_map.get(speaker, speaker)

        lines.append(f"[{start_str} → {end_str}] **{display_name}** ({speaker}):")
        lines.append(f"{text}")
        lines.append("")

        # 如果有原始文本（correction 后），记录
        if text_original and text_original != text:
            lines.append(f"  _original: {text_original}_")
            lines.append("")

    return "\n".join(lines)


def render_raw_transcript(
    sentences: Sequence[Sentence | dict[str, Any]],
    meta: dict[str, Any] | None = None,
    speaker_map: dict[str, str] | None = None,
) -> str:
    """渲染原始转录稿（使用 text_original）。

    Args:
        sentences: 句子列表
        meta: 会议元数据（可选）
        speaker_map: 说话人映射（可选）

    Returns:
        Markdown 字符串
    """
    meta = meta or {}
    speaker_map = speaker_map or {}
    lines: list[str] = []

    title = meta.get("title", "Meeting Transcript (Raw)")
    lines.append(f"# {title} (Raw)")
    lines.append("")

    for s in sentences:
        if isinstance(s, dict):
            start = s.get("start", 0)
            end = s.get("end", 0)
            text = s.get("text_original", s.get("text", ""))
            speaker = s.get("speaker_id", s.get("speaker", "S?"))
        else:
            start = getattr(s, "start", 0)
            end = getattr(s, "end", 0)
            text = getattr(s, "text_original", getattr(s, "text", ""))
            speaker = getattr(s, "speaker_id", getattr(s, "speaker", "S?"))

        start_str = _format_time(start)
        end_str = _format_time(end)
        display_name = speaker_map.get(speaker, speaker)

        lines.append(f"[{start_str} → {end_str}] **{display_name}** ({speaker}):")
        lines.append(f"{text}")
        lines.append("")

    return "\n".join(lines)


def _format_time(seconds: float) -> str:
    """格式化时间为 HH:MM:SS 格式。

    Args:
        seconds: 秒数

    Returns:
        格式化时间字符串
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


# ============================================================
# 向后兼容：旧方法包装
# ============================================================


def safe_move(src: Path, dst: Path) -> None:
    """安全移动目录（跨分区兼容）。

    同分区：Path.rename()
    跨分区：shutil.copytree() + rmtree()

    Args:
        src: 源路径
        dst: 目标路径
    """
    if src == dst:
        return

    dst.parent.mkdir(parents=True, exist_ok=True)

    try:
        src.rename(dst)
    except OSError:
        # 跨分区或权限问题，降级为复制
        logger.warning("rename 失败，降级为 copytree: %s -> %s", src, dst)
        shutil.copytree(src, dst)
        shutil.rmtree(src, ignore_errors=True)


def create_latest_link(
    target_dir: Path,
    audio_stem: str,
    audio_hash: str,
    link_type: str = "auto",
) -> Path | None:
    """创建 latest 链接。

    策略链：硬链接 → junction → symlink → 降级复制 manifest.json

    Args:
        target_dir: 目标目录（最新版本目录）
        audio_stem: 音频文件名
        audio_hash: 音频哈希
        link_type: 链接类型

    Returns:
        链接路径，失败返回 None
    """
    import platform

    link_name = f"latest__{audio_stem}__{audio_hash}"
    link_path = target_dir.parent / link_name

    if link_path.exists() or link_path.is_symlink():
        return link_path

    if link_type == "none":
        return None

    # Windows 特殊处理
    is_windows = platform.system() == "Windows"

    if link_type in ("auto", "hardlink") and not is_windows:
        try:
            link_path.hardlink_to(target_dir)
            logger.info("创建硬链接: %s -> %s", link_path, target_dir)
            return link_path
        except OSError:
            logger.debug("硬链接创建失败，尝试下一方案")

    if link_type in ("auto", "junction") and is_windows:
        try:
            import subprocess

            subprocess.run(
                ["mklink", "/J", str(link_path), str(target_dir)],
                check=True,
                capture_output=True,
            )
            logger.info("创建 junction: %s -> %s", link_path, target_dir)
            return link_path
        except (OSError, subprocess.CalledProcessError):
            logger.debug("junction 创建失败，尝试下一方案")

    if link_type in ("auto", "symlink"):
        try:
            link_path.symlink_to(target_dir, target_is_directory=True)
            logger.info("创建 symlink: %s -> %s", link_path, target_dir)
            return link_path
        except OSError:
            logger.debug("symlink 创建失败，降级复制 manifest.json")

    # 降级：仅复制 manifest.json
    manifest_src = target_dir / "00_meta" / "run_manifest.json"
    if manifest_src.exists():
        manifest_dst = link_path / "00_meta" / "run_manifest.json"
        manifest_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_src, manifest_dst)
        logger.info("降级复制 manifest.json: %s", manifest_dst)

    return None


def archive_previous_versions(
    store: PipelineStore,
    audio_hash: str,
    job_type: str = "asr",
    archive_root: str = "./data/archive",
) -> int:
    """归档旧版本 job。

    1. 查询旧版本
    2. 检查依赖（get_dependent_jobs）
    3. 事务保护
    4. 移动目录到 archive_root

    Args:
        store: 数据库存储
        audio_hash: 音频哈希
        job_type: job 类型
        archive_root: 归档根目录

    Returns:
        归档的 job 数量
    """

    # 查询所有非最新版本
    rows = store.conn.execute(
        """SELECT job_key, output_dir, version FROM jobs
           WHERE audio_content_hash = ? AND job_type = ?
           AND is_latest = 0 AND output_dir IS NOT NULL
           ORDER BY version ASC""",
        (audio_hash, job_type),
    ).fetchall()

    archived_count = 0
    for row in rows:
        job_key = row["job_key"]
        output_dir = row["output_dir"]

        # 检查依赖
        dependent_jobs = store.get_dependent_jobs(job_key)
        if dependent_jobs:
            # 检查是否有未完成的子 job
            for dep_key in dependent_jobs:
                dep_row = store.get_job(dep_key)
                if dep_row and dep_row.get("is_complete") != 1:
                    logger.warning(
                        "跳过归档 %s: 存在未完成子 job %s",
                        job_key,
                        dep_key,
                    )
                    continue

        # 移动目录
        src_path = Path(output_dir)
        if src_path.exists():
            archive_path = Path(archive_root) / audio_hash / job_key / str(row["version"])
            try:
                safe_move(src_path, archive_path)
                logger.info("归档目录: %s -> %s", src_path, archive_path)
            except Exception as e:
                logger.warning("归档目录失败 %s: %s", src_path, e)

        # 更新 DB
        store.archive_job(job_key, str(archive_path))
        archived_count += 1

    return archived_count
