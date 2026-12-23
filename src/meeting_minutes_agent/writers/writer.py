"""
产物落盘：6 份产物写入 output/ + internal/

目录结构：
outputs/{type}/{title}_{content_hash}/
├── meta.yaml                     # 元信息
├── input/
│   └── meeting.wav               # 原始音频
├── output/                       # 用户产物
│   ├── report.md                 # 核心交付
│   ├── summary.md                # 独立摘要
│   └── transcript.md             # 校对后逐句
└── internal/                     # 内部产物
    ├── raw_transcript.md         # 纠错前逐句
    ├── segments.json             # 结构化片段
    └── metrics.json              # 全链路指标
"""

from __future__ import annotations

import json
import re
import shutil
import warnings
from pathlib import Path

try:
    from filelock import FileLock, Timeout

    HAS_FILELOCK = True
except ImportError:
    HAS_FILELOCK = False
    FileLock = None  # type: ignore
    Timeout = Exception  # type: ignore

from meeting_minutes_agent.schemas import (
    MeetingReport,
    Sentence,
    TranscribedSegment,
)
from meeting_minutes_agent.utils.logging import get_logger

logger = get_logger(__name__)


def sanitize(title: str) -> str:
    """替换文件名非法字符"""
    # 保留中文、字母、数字、下划线、连字符、中文标点
    return re.sub(r'[\\/:*?"<>|]', "_", title.strip())


class OutputWriter:
    """产物落盘"""

    def __init__(self, output_root: Path = Path("./outputs")):
        self.output_root = output_root

    @classmethod
    def from_meeting_dir(cls, meeting_dir: Path) -> OutputWriter:
        """从产物目录加载配置，创建 OutputWriter（不依赖 pipeline 对象）。

        从 `00_meta/pipeline_config.yaml` 加载配置，确定 output_root。
        如果配置文件不存在，使用默认值。

        Args:
            meeting_dir: 产物目录路径

        Returns:
            OutputWriter 实例
        """
        config_path = meeting_dir / "00_meta" / "pipeline_config.yaml"
        if config_path.exists():
            import yaml as yaml_lib

            config_data = yaml_lib.safe_load(config_path.read_text(encoding="utf-8"))
            if isinstance(config_data, dict):
                outputs_root = config_data.get("paths", {}).get("outputs_root", "./outputs")
                return cls(output_root=Path(outputs_root))
        return cls()

    def resolve_meeting_dir(
        self,
        meta: dict,
        audio_path: str,
        content_hash: str,
        store=None,
        force: bool = False,
    ) -> Path:
        """@deprecated 改用 utils/meeting_dir.resolve_meeting_dir()。

        旧方法签名：resolve_meeting_dir(meta, audio_path, content_hash, store, force)
        新方法签名：resolve_meeting_dir(audio_stem, job_key, outputs_root)

        保留为兼容包装，内部 raise NotImplementedError。
        调用方应迁移到新的签名。

        Args:
            meta: 元信息（含 type, title）
            audio_path: 音频文件路径
            content_hash: 音频内容哈希（前置计算）
            store: PipelineStore 实例（用于 DB 查询去重）
            force: 是否强制新建版本

        Returns:
            会议目录 Path

        Raises:
            NotImplementedError: 此方法已废弃
        """
        warnings.warn(
            "OutputWriter.resolve_meeting_dir() 已废弃，"
            "请改用 meeting_minutes_agent.utils.meeting_dir.resolve_meeting_dir()",
            DeprecationWarning,
            stacklevel=2,
        )
        raise NotImplementedError(
            "OutputWriter.resolve_meeting_dir() 已废弃，请改用 utils/meeting_dir.resolve_meeting_dir()"
        )

    def acquire_lock(self, meeting_dir: Path) -> FileLock:  # type: ignore[type-arg]
        """
        获取 .lock 文件锁，防止并行运行。

        Args:
            meeting_dir: 会议目录

        Returns:
            FileLock 实例

        Raises:
            RuntimeError: filelock 未安装或获取锁超时
        """
        if not HAS_FILELOCK:
            raise RuntimeError("filelock 未安装。请运行: pip install filelock")

        lock_path = meeting_dir / ".lock"
        lock = FileLock(str(lock_path) + ".lock")  # type: ignore[operator]
        try:
            lock.acquire(timeout=5)
        except Timeout:  # type: ignore[misc]
            raise RuntimeError(f"无法获取锁 {lock_path}。另一个 pipeline 实例可能正在运行。")
        return lock

    def release_lock(self, lock: FileLock, meeting_dir: Path) -> None:  # type: ignore[type-arg]
        """
        释放 .lock 文件锁并清理锁文件。

        Args:
            lock: FileLock 实例
            meeting_dir: 会议目录
        """
        try:
            lock.release()
        except Exception:
            pass
        # 清理锁文件
        lock_path = meeting_dir / ".lock"
        if lock_path.exists():
            lock_path.unlink(missing_ok=True)

    def prepare_meeting_dir(
        self,
        meeting_dir: Path,
        audio_path: str,
        meta_input: dict | None,
    ) -> None:
        """
        准备会议目录：meta.yaml + input/meeting.wav。

        Args:
            meeting_dir: 会议目录
            audio_path: 音频文件路径
            meta_input: 元信息
        """
        meeting_dir.mkdir(parents=True, exist_ok=True)

        # 创建 internal/ 目录（用于 stage trace 等内部产物）
        (meeting_dir / "internal").mkdir(exist_ok=True)

        # 1. 保存 meta.yaml
        if meta_input:
            import yaml

            meta_yaml_path = meeting_dir / "meta.yaml"
            with open(meta_yaml_path, "w", encoding="utf-8") as f:
                yaml.dump(meta_input, f, allow_unicode=True, default_flow_style=False)
            logger.info("Wrote meta.yaml: %s", meta_yaml_path)

        # 2. 复制音频到 input/meeting.wav
        input_dir = meeting_dir / "input"
        input_dir.mkdir(exist_ok=True)
        if Path(audio_path).exists():
            shutil.copy2(audio_path, input_dir / "meeting.wav")
            logger.info("Copied audio to: %s", input_dir / "meeting.wav")

    def write_all(
        self,
        meeting_dir: Path,
        report: MeetingReport,
        sentences: list[Sentence],
        transcribed_segments: list[TranscribedSegment],
        metrics: dict,
        audio_path: str,
        meta_input: dict | None,
        speaker_map: dict | None = None,
        timeline_cfg=None,  # TimelineConfig | None
        llm_service=None,  # LLMService | None
    ) -> Path:
        """
        写入 7 份产物。

        Args:
            meeting_dir: 会议目录
            report: MeetingReport 对象
            sentences: 句子列表（用于 transcript / timeline）
            transcribed_segments: ASR 片段（用于 segments.json）
            metrics: 全链路指标
            audio_path: 音频文件路径
            meta_input: 元信息
            speaker_map: speaker_id → 真实姓名映射（用于 timeline）
            timeline_cfg: TimelineConfig（用于 timeline.md 渲染）

        Returns:
            meeting_dir
        """
        # 创建子目录
        output_dir = meeting_dir / "output"
        internal_dir = meeting_dir / "internal"
        output_dir.mkdir(parents=True, exist_ok=True)
        internal_dir.mkdir(parents=True, exist_ok=True)

        # 文件命名：{title}_{name}
        title = sanitize(meta_input.get("title", "未命名会议")) if meta_input else "未命名会议"

        def out_name(base: str) -> str:
            return f"{title}_{base}"

        def int_name(base: str) -> str:
            return f"{title}_{base}"

        # 1. output/{title}_report.md - 核心交付
        report_path = output_dir / out_name("report.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report.markdown)
        logger.info("Wrote report: %s", report_path)

        # 2. output/{title}_summary.md - 独立摘要
        summary_path = output_dir / out_name("summary.md")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(report.summary if report.summary else "")
        logger.info("Wrote summary: %s", summary_path)

        # 3. output/{title}_transcript.md - 校对后逐句
        transcript_path = output_dir / out_name("transcript.md")
        with open(transcript_path, "w", encoding="utf-8") as f:
            f.writelines(f"[{sent.start:.2f}s-{sent.end:.2f}s] [{sent.speaker_id}] {sent.text}\n" for sent in sentences)
        logger.info("Wrote transcript: %s", transcript_path)

        # 4. internal/{title}_raw_transcript.md - 纠错前逐句
        raw_transcript_path = internal_dir / int_name("raw_transcript.md")
        with open(raw_transcript_path, "w", encoding="utf-8") as f:
            f.writelines(f"[{sent.start:.2f}s-{sent.end:.2f}s] [{sent.speaker_id}] {sent.text}\n" for sent in sentences)
        logger.info("Wrote raw_transcript: %s", raw_transcript_path)

        # 5. internal/{title}_segments.json - 结构化片段
        segments_path = internal_dir / int_name("segments.json")
        segments_data = []
        for seg in transcribed_segments:
            segments_data.append(
                {
                    "speaker_id": seg.speaker_id,
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "confidence": seg.confidence,
                }
            )
        with open(segments_path, "w", encoding="utf-8") as f:
            json.dump(segments_data, f, ensure_ascii=False, indent=2)
        logger.info("Wrote segments: %s", segments_path)

        # 6. internal/{title}_metrics.json - 全链路指标
        metrics_path = internal_dir / int_name("metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        logger.info("Wrote metrics: %s", metrics_path)

        # 7. output/{title}_timeline.md - 时间窗聚合（LLM 依赖）
        if timeline_cfg is not None and getattr(timeline_cfg, "enabled", True):
            from meeting_minutes_agent.utils.timeline_renderer import render_timeline

            display_map = speaker_map or {}
            llm_cfg = getattr(timeline_cfg, "llm", None)
            chunk_duration_sec = getattr(llm_cfg, "chunk_duration_min", 60) * 60 if llm_cfg else 3600.0
            max_tokens_per_chunk = getattr(llm_cfg, "max_tokens_per_chunk", 15000) if llm_cfg else 15000
            max_workers = getattr(llm_cfg, "max_workers", 4) if llm_cfg else 4
            timeline_md = render_timeline(
                sentences,
                display_map,
                meta_input,
                window_sec=getattr(timeline_cfg, "window_sec", 300.0),
                max_windows=getattr(timeline_cfg, "max_windows", 20),
                dominant_min_ratio=getattr(timeline_cfg, "dominant_min_ratio", 0.6),
                summary_mode=getattr(timeline_cfg, "summary_mode", "llm"),
                summary_max_chars=getattr(timeline_cfg, "summary_max_chars", 50),
                summary_max_sentences=getattr(timeline_cfg, "summary_max_sentences", 5),
                time_format=getattr(timeline_cfg, "time_format", "relative"),
                llm_service=llm_service,
                chunk_duration_sec=chunk_duration_sec,
                max_tokens_per_chunk=max_tokens_per_chunk,
                max_workers=max_workers,
            )
            if timeline_md:
                timeline_path = output_dir / out_name("timeline.md")
                with open(timeline_path, "w", encoding="utf-8") as f:
                    f.write(timeline_md)
                logger.info("Wrote timeline: %s", timeline_path)

        return meeting_dir

    # ------------------------------------------------------------------
    # 拆分后的方法：transcript 产物（不依赖 LLM）
    # ------------------------------------------------------------------

    def write_transcript(
        self,
        meeting_dir: Path,
        sentences: list[Sentence],
        transcribed_segments: list[TranscribedSegment],
        metrics: dict,
        audio_stem: str | None = None,
    ) -> Path:
        """写入 transcript 相关产物（不依赖 LLM）。

        产出:
        - output/{title}_transcript.md   — 校对后逐句
        - internal/{title}_raw_transcript.md — 纠错前逐句
        - internal/{title}_segments.json — 结构化片段
        - internal/{title}_metrics.json  — 全链路指标
        """
        output_dir = meeting_dir / "output"
        internal_dir = meeting_dir / "internal"
        output_dir.mkdir(parents=True, exist_ok=True)
        internal_dir.mkdir(parents=True, exist_ok=True)

        title = sanitize(audio_stem) if audio_stem else "未命名会议"

        def out_name(base: str) -> str:
            return f"{title}_{base}"

        def int_name(base: str) -> str:
            return f"{title}_{base}"

        # 1. output/{title}_transcript.md
        transcript_path = output_dir / out_name("transcript.md")
        with open(transcript_path, "w", encoding="utf-8") as f:
            f.writelines(f"[{sent.start:.2f}s-{sent.end:.2f}s] [{sent.speaker_id}] {sent.text}\n" for sent in sentences)
        logger.info("Wrote transcript: %s", transcript_path)

        # 2. internal/{title}_raw_transcript.md
        raw_transcript_path = internal_dir / int_name("raw_transcript.md")
        with open(raw_transcript_path, "w", encoding="utf-8") as f:
            f.writelines(f"[{sent.start:.2f}s-{sent.end:.2f}s] [{sent.speaker_id}] {sent.text}\n" for sent in sentences)
        logger.info("Wrote raw_transcript: %s", raw_transcript_path)

        # 3. internal/{title}_segments.json
        segments_path = internal_dir / int_name("segments.json")
        segments_data = []
        for seg in transcribed_segments:
            segments_data.append(
                {
                    "speaker_id": seg.speaker_id,
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "confidence": seg.confidence,
                }
            )
        with open(segments_path, "w", encoding="utf-8") as f:
            json.dump(segments_data, f, ensure_ascii=False, indent=2)
        logger.info("Wrote segments: %s", segments_path)

        # 4. internal/{title}_metrics.json
        metrics_path = internal_dir / int_name("metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        logger.info("Wrote metrics: %s", metrics_path)

        return meeting_dir

    # ------------------------------------------------------------------
    # 拆分后的方法：LLM 产物（report / summary / timeline）
    # ------------------------------------------------------------------

    def write_all_outputs(
        self,
        meeting_dir: Path,
        report: MeetingReport | None = None,
        sentences: list[Sentence] | None = None,
        meta_input: dict | None = None,
        audio_stem: str | None = None,
        speaker_map: dict | None = None,
        timeline_cfg=None,  # TimelineConfig | None
        llm_service=None,  # LLMService | None
    ) -> Path:
        """写入 LLM 依赖的产物（report / summary / timeline）。

        简化逻辑：
        - 如果 MeetingReport 存在 → 生成 LLM 报告
        - 如果 MeetingReport 不存在 → 仅生成 transcript（降级）

        产出:
        - output/{title}_report.md     — 核心交付（仅 report 存在时）
        - output/{title}_summary.md    — 独立摘要（仅 report 存在时）
        - output/{title}_timeline.md   — 时间窗聚合（可选）

        Args:
            meeting_dir: 会议目录
            report: MeetingReport 对象（可选，缺失时降级为 transcript）
            sentences: 句子列表（用于 timeline）
            meta_input: 元信息（用于 timeline 正文渲染）
            audio_stem: 音频文件名（不含扩展名，用作产物标题）
            speaker_map: speaker_id → 真实姓名映射（用于 timeline）
            timeline_cfg: TimelineConfig（用于 timeline.md 渲染）
            llm_service: LLMService（用于 timeline LLM 摘要）

        Returns:
            meeting_dir
        """
        sentences = sentences or []
        meta_input = meta_input or {}
        speaker_map = speaker_map or {}

        title = sanitize(audio_stem) if audio_stem else "未命名会议"

        def out_name(base: str) -> str:
            return f"{title}_{base}"

        # 如果 report 不存在，降级为仅 transcript
        if report is None:
            logger.info("report 缺失，降级为仅 transcript（不生成 LLM 产物）")
            return meeting_dir

        output_dir = meeting_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. output/{title}_report.md
        report_path = output_dir / out_name("report.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report.markdown)
        logger.info("Wrote report: %s", report_path)

        # 2. output/{title}_summary.md
        summary_path = output_dir / out_name("summary.md")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(report.summary if report.summary else "")
        logger.info("Wrote summary: %s", summary_path)

        # 3. output/{title}_timeline.md（LLM 依赖）
        if timeline_cfg is not None and getattr(timeline_cfg, "enabled", True):
            from meeting_minutes_agent.utils.timeline_renderer import render_timeline

            display_map = speaker_map or {}
            llm_cfg = getattr(timeline_cfg, "llm", None)
            chunk_duration_sec = getattr(llm_cfg, "chunk_duration_min", 60) * 60 if llm_cfg else 3600.0
            max_tokens_per_chunk = getattr(llm_cfg, "max_tokens_per_chunk", 15000) if llm_cfg else 15000
            max_workers = getattr(llm_cfg, "max_workers", 4) if llm_cfg else 4
            timeline_md = render_timeline(
                sentences,
                display_map,
                meta_input,
                window_sec=getattr(timeline_cfg, "window_sec", 300.0),
                max_windows=getattr(timeline_cfg, "max_windows", 20),
                dominant_min_ratio=getattr(timeline_cfg, "dominant_min_ratio", 0.6),
                summary_mode=getattr(timeline_cfg, "summary_mode", "llm"),
                summary_max_chars=getattr(timeline_cfg, "summary_max_chars", 50),
                summary_max_sentences=getattr(timeline_cfg, "summary_max_sentences", 5),
                time_format=getattr(timeline_cfg, "time_format", "relative"),
                llm_service=llm_service,
                chunk_duration_sec=chunk_duration_sec,
                max_tokens_per_chunk=max_tokens_per_chunk,
                max_workers=max_workers,
            )
            if timeline_md:
                timeline_path = output_dir / out_name("timeline.md")
                with open(timeline_path, "w", encoding="utf-8") as f:
                    f.write(timeline_md)
                logger.info("Wrote timeline: %s", timeline_path)

        return meeting_dir

    def write(
        self,
        meeting_dir: Path,
        minutes_md: str = "",
        summary_md: str = "",
        sentences: list | None = None,
        segments: list | None = None,
        metrics: dict | None = None,
        meta_input: dict | None = None,
    ) -> Path:
        """
        将 pipeline 产物直接写入 meeting_dir（扁平结构）。

        与 write_all() 不同，此方法不创建 output/ internal/ 子目录，
        而是将产物直接写入 meeting_dir 根目录。
        适用于 MeetingPipeline._write_outputs() 的直接委托。

        Args:
            meeting_dir: 产物输出目录
            minutes_md: 会议记录 Markdown
            summary_md: 摘要文本
            sentences: 句子列表（dict 或对象）
            segments: 转录片段列表（dict 或对象）
            metrics: 全链路指标
            meta_input: 元信息

        Returns:
            meeting_dir
        """
        meeting_dir.mkdir(parents=True, exist_ok=True)
        sentences = sentences or []
        segments = segments or []
        metrics = metrics or {}

        # 1. minutes.md - 会议记录 Markdown
        if minutes_md:
            (meeting_dir / "minutes.md").write_text(minutes_md, encoding="utf-8")
            logger.info("Wrote: minutes.md (%d bytes)", len(minutes_md))

        # 2. summary.md - 摘要文本
        if summary_md:
            (meeting_dir / "summary.md").write_text(summary_md, encoding="utf-8")
            logger.info("Wrote: summary.md (%d chars)", len(summary_md))

        # 3. transcript.md - 校对后逐句
        if sentences:
            lines = []
            for i, s in enumerate(sentences, 1):
                if isinstance(s, dict):
                    speaker = s.get("speaker", "?")
                    text = s.get("text", "")
                    lines.append(f"{i}. **{speaker}：**{text}")
                else:
                    text = getattr(s, "text_corrected", "") or getattr(s, "text", str(s))
                    lines.append(f"{i}. {text}")
            (meeting_dir / "transcript.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
            logger.info("Wrote: transcript.md (%d sentences)", len(sentences))

            # 4. raw_transcript.md - 纠错前逐句
            raw_lines = []
            for i, s in enumerate(sentences, 1):
                if isinstance(s, dict):
                    speaker = s.get("speaker", "?")
                    text = s.get("text", "")
                    raw_lines.append(f"{i}. **{speaker}：**{text}")
                else:
                    text = getattr(s, "text_original", "") or getattr(s, "text", str(s))
                    raw_lines.append(f"{i}. {text}")
            (meeting_dir / "raw_transcript.md").write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
            logger.info("Wrote: raw_transcript.md (%d sentences)", len(sentences))

        # 5. segments.json - 结构化片段
        if segments:
            (meeting_dir / "segments.json").write_text(
                json.dumps(segments, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            logger.info("Wrote: segments.json (%d segments)", len(segments))

        # 6. metrics.json - 全链路指标
        if metrics:
            (meeting_dir / "metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info("Wrote: metrics.json")

        # 7. meta_input.json - 元信息（可选）
        if meta_input:
            (meeting_dir / "meta_input.json").write_text(
                json.dumps(meta_input, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info("Wrote: meta_input.json")

        return meeting_dir

    def write_report(
        self,
        meeting_dir: Path,
        template_key: str,
        markdown: str,
        title: str,
    ) -> Path:
        """写入某模板的报告到 reports/{template_key}/

        Args:
            meeting_dir: 会议目录
            template_key: 模板名（如 "meeting"、"brief"）
            markdown: Markdown 报告内容
            title: 会议标题

        Returns:
            报告文件路径
        """
        safe_title = sanitize(title)
        report_dir = meeting_dir / "output" / "reports" / template_key
        report_dir.mkdir(parents=True, exist_ok=True)
        path = report_dir / f"{safe_title}_report.md"
        path.write_text(markdown, encoding="utf-8")
        logger.info("Wrote report (template=%s): %s", template_key, path)
        return path


def build_dir_name(title: str, content_hash: str, version: int) -> str:
    """
    构建目录名。

    version=0 → 无后缀（第一次）
    version>=1 → _v{version}（第 N+1 次）

    Args:
        title: 会议标题
        content_hash: 音频内容哈希（8 字符）
        version: 版本号

    Returns:
        目录名
    """
    safe_title = sanitize(title)
    base = f"{safe_title}_{content_hash}"
    if version == 0:
        return base
    return f"{base}_v{version}"
