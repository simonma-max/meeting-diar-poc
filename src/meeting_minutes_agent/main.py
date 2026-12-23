"""
CLI 入口

用法::

    python main.py <audio_path>                     # 读取当前目录 meta.yaml（默认 meeting_moss_v2）
    python main.py <audio_path> --meta <path>       # 指定 meta.yaml 路径
    python main.py <audio_path> --config <path>     # 指定配置文件路径
    python main.py <audio_path> --force             # 强制重新处理（版本递增）
    python main.py <audio_path> --dry-run           # 输出管道计划但不执行
    python main.py <audio_path> --report-format json  # 输出 JSON 报告
    python main.py <audio_path> --type meeting_moss_v2  # 指定 pipeline 类型
    python main.py <audio_path> --verbose           # 输出 DEBUG 级别日志
    python main.py --init                           # 初始化项目目录结构

元信息来源：
    meta.yaml 是唯一真理。所有会议元信息（标题、时间、地点、参会人、议题等）
    必须写在 meta.yaml 中，通过 --meta 指定路径。
"""

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

from meeting_minutes_agent.bootstrap import bootstrap, init_project
from meeting_minutes_agent.config import get_config, validate_mode
from meeting_minutes_agent.pipeline import MeetingPipeline
from meeting_minutes_agent.report_generator import ReportGenerator
from meeting_minutes_agent.storage.db import PipelineStore
from meeting_minutes_agent.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


def _resolve_config_path(argv: list[str]) -> str | None:
    """从命令行参数中预解析 --config 路径（在 bootstrap 之前调用）"""
    i = 1  # skip program name
    while i < len(argv):
        if argv[i] == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        i += 1
    return None


def _list_transcriptions(json_output: bool = False) -> None:
    """列出最近的 transcription 记录"""
    config = get_config()
    store = PipelineStore(db_path=config.paths.db_path)

    # 获取所有 transcription 记录（按创建时间倒序）
    # 使用 SQLite 查询所有记录
    cursor = store.conn.execute(
        "SELECT job_key, pipeline_type, sentence_count, speaker_count, "
        "total_chars, created_at FROM transcriptions ORDER BY created_at DESC LIMIT 50"
    )
    rows = cursor.fetchall()

    if not rows:
        print("没有 transcription 记录。")
        return

    if json_output:
        import json as json_mod

        records = []
        for row in rows:
            records.append(
                {
                    "job_key": row[0],
                    "pipeline_type": row[1],
                    "sentence_count": row[2],
                    "speaker_count": row[3],
                    "total_chars": row[4],
                    "created_at": row[5],
                }
            )
        print(json_mod.dumps(records, ensure_ascii=False, indent=2))
    else:
        # 表格输出
        print(f"\n{'=' * 80}")
        print(f"Transcription 记录（共 {len(rows)} 条）")
        print(f"{'=' * 80}")
        header = f"{'Job Key':<40} {'Type':<20} {'Sent':>5} {'Spk':>4} {'Chars':>8} {'Created':<19}"
        print(header)
        print("-" * 80)
        for row in rows:
            job_key_short = row[0][:37] + "..." if len(row[0]) > 40 else row[0]
            print(f"{job_key_short:<40} {row[1]:<20} {row[2]:>5} {row[3]:>4} {row[4]:>8} {row[5]!s:<19}")
        print(f"{'=' * 80}\n")


def _load_meta_yaml(meta_path: str) -> dict:
    """
    从 meta.yaml 加载会议元数据。

    支持相对路径（相对于当前工作目录）和绝对路径。
    """
    path = Path(meta_path)
    if not path.exists():
        raise FileNotFoundError(f"meta.yaml 不存在: {path.resolve()}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _check_duration_limit(audio_path: str, config) -> None:
    """检查音频时长是否超过 performance.max_total_duration_sec"""
    import subprocess

    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=0",
                audio_path,
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        duration = float(result.stdout.strip())
        max_duration = config.performance.max_total_duration_sec
        if duration > max_duration:
            print(f"警告: 音频时长 {duration:.1f}s 超过限制 {max_duration:.1f}s，可能导致处理超时或内存溢出。")
    except (FileNotFoundError, ValueError, subprocess.TimeoutExpired):
        # ffprobe 不可用或解析失败，跳过检查
        pass


def run_report(
    meeting_dir: str,
    *,
    config_path: str | None = None,
    meta_path: str | None = None,
    output_dir: str | None = None,
    mode: str = "all",
    srt: bool = False,
    verbose: bool = False,
) -> None:
    """从已有产物目录重新生成报告。

    核心能力：不重新运行 pipeline，直接从已有产物加载数据并生成报告。

    Args:
        meeting_dir: 产物目录路径（含 08_final/final_transcript.json）
        config_path: 配置文件路径
        meta_path: 元数据文件路径（可选，默认不加载）
        output_dir: 产物输出目录（默认：使用 meeting_dir 自身）
        mode: 产物模式（transcript / report / all）
        srt: 额外生成 SRT 字幕
        verbose: 是否输出 DEBUG 级别日志
    """
    log_level = logging.DEBUG if verbose else logging.INFO
    setup_logging("DEBUG" if verbose else "INFO")
    logging.getLogger("meeting_minutes_agent").setLevel(log_level)

    # 加载配置
    config = get_config(config_path) if config_path else get_config()

    # 解析目录
    meeting_dir_path = Path(meeting_dir)
    if output_dir:
        output_dir_path = Path(output_dir)
    else:
        output_dir_path = meeting_dir_path

    if not meeting_dir_path.exists():
        print(f"错误: 产物目录不存在: {meeting_dir_path.resolve()}")
        sys.exit(1)

    # 加载元数据（可选；未指定 --meta 时为空 dict）
    meta_input = {}
    if meta_path:
        meta_input_path = Path(meta_path)
        if meta_input_path.exists():
            try:
                meta_input = _load_meta_yaml(meta_path)
            except Exception as e:
                logger.warning("加载 meta.yaml 失败: %s，使用空元数据", e)

    # 加载配置中的 title（如果 meta.yaml 中没有）
    if not meta_input.get("title") and hasattr(config, "report_templates"):
        meta_input["title"] = "Meeting Transcript"

    # 构建 ReportGenerator
    try:
        generator = ReportGenerator.from_artifacts(
            meeting_dir=meeting_dir_path,
            cfg=config,
            audio_path=None,
            audio_hash=None,
            template=getattr(config.run, "report_template", None) if hasattr(config.run, "report_template") else None,
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"错误: {e}")
        sys.exit(1)

    # 覆盖输出目录
    generator.output_dir = output_dir_path

    # 写入产物
    all_paths: list[Path] = []

    if mode in ("transcript", "all"):
        print("生成 transcript...")
        all_paths.extend(generator.write_transcript())

    if mode in ("report", "all"):
        print("生成 report...")
        all_paths.extend(generator.write_report())

    if mode == "transcript":
        # transcript 模式也写入 meta
        all_paths.extend(generator.write_meta())

    if srt:
        print("生成 SRT 字幕...")
        all_paths.extend(generator.write_subtitles())

    # 打印结果
    print(f"\n{'=' * 60}")
    print("报告生成完成")
    print(f"{'=' * 60}")
    print(f"输出目录: {output_dir_path.resolve()}")
    print(f"生成文件数: {len(all_paths)}")
    for p in all_paths:
        print(f"  - {p.relative_to(output_dir_path)}")
    print()


def run_pipeline_with_markdown(
    audio_path: str,
    meta_path: str | None = None,
    force: bool | None = None,
    db_path: str | None = None,
    report_format: str = "markdown",
    dry_run: bool = False,
    config_path: str | None = None,
    skip_stages: set[str] | None = None,
    pipeline_type: str | None = None,
    verbose: bool = False,
    # 两段式新增参数
    mode: str | None = None,
    restart_index: int | None = None,
    restart_from: str | None = None,
    job_key: str | None = None,
    template: str | None = None,
    target_language: str | None = None,
    title: str | None = None,
    language: str | None = None,
    output_root: str | None = None,
    force_asr: bool = False,
    force_report: bool = False,
    skip_quality: bool = False,
) -> str | None:
    """
    运行 Pipeline 并保存报告。

    供 CLI 和测试复用。

    元信息来源：meta.yaml（可选；未指定时使用空元数据）。
    数据库路径：config.yaml 中的 paths.db_path，或 db_path 参数覆盖。

    Args:
        audio_path: 音频文件路径
        meta_path: 元数据文件路径（可选，默认不加载）
        force: 是否强制重新处理（None 则从 config.run.force 读取）
        db_path: 数据库路径（测试用，覆盖 config.yaml 设置）
        report_format: 报告格式（markdown/json）
        dry_run: 是否仅输出管道计划但不执行
        config_path: 配置文件路径（覆盖 config.yaml）
        skip_stages: 要跳过的阶段 key 集合
        pipeline_type: 指定 pipeline 类型（默认 meeting_moss_v2）
        verbose: 是否输出 DEBUG 级别日志
        mode: 管道模式（full|asr|report|srt），None 则从 config.run.default_mode 读取
        restart_index: 从指定阶段索引重跑（0-based）
        restart_from: 从指定阶段名重跑（清掉该阶段及下游缓存）
        job_key: 指定 job_key（用于 report 模式）
        template: 报告模板 key
        output_root: 产物输出根目录（覆盖 config.yaml paths.outputs_root）

    Returns:
        报告文件路径（运行成功），或 None（失败/无输出）
    """
    audio_path_resolved = Path(audio_path)
    if not audio_path_resolved.exists():
        print(f"错误: 文件不存在: {audio_path}")
        sys.exit(1)

    # 配置日志级别 + 统一格式
    log_level = logging.DEBUG if verbose else logging.INFO
    # 统一格式：2026-09-22 14:43:32,564 [INFO] module.name | message
    setup_logging("DEBUG" if verbose else "INFO")
    logging.getLogger("meeting_minutes_agent").setLevel(log_level)

    # 加载配置
    config = get_config(config_path) if config_path else get_config()

    # --output-root 覆盖产物输出根目录
    if output_root is not None:
        config.paths.outputs_root = Path(output_root)

    # 配置加载证据日志（模型隔离审计用）
    logger.info(
        "run_pipeline_with_markdown: config_path=%s -> embedding.service=%s model_name=%s outputs_root=%s db_path=%s",
        config_path or "<default>",
        config.embedding.service,
        getattr(config.embedding, "model_name", "?"),
        config.paths.outputs_root,
        config.paths.db_path,
    )

    # --language 覆盖全局语言配置
    if language is not None:
        if language == "auto":
            print("错误: --language 不支持 'auto'。请指定具体语言代码，如 zh、en、ja、ko、th")
            sys.exit(1)
        config.language.source = language

    # CLI 参数回退到 config.run.* 默认值
    if mode is None:
        mode = config.run.default_mode
    validate_mode(mode)
    if pipeline_type is None:
        pipeline_type = config.run.default_pipeline_type
    if force is None:
        force = config.run.force

    # 检查时长限制
    _check_duration_limit(str(audio_path_resolved), config)

    # 两段式参数校验
    if force and mode == "report":
        print(f"错误: --force 在 {mode} 模式下无效")
        sys.exit(1)

    if mode not in ("report", "srt") and job_key is not None:
        print("错误: --job-key 只在 report/srt 模式下有效")
        sys.exit(1)

    if mode not in ("full", "report") and template is not None:
        print("错误: --template 只在 full / report 模式下有效")
        sys.exit(1)

    if mode not in ("full", "srt") and target_language is not None:
        print("错误: --target-language 只在 full / srt 模式下有效")
        sys.exit(1)

    if mode != "srt" and title is not None:
        print("错误: --title 只在 srt 模式下有效")
        sys.exit(1)

    if mode == "report" and not job_key and not audio_path_resolved.exists():
        print("错误: report 模式需要提供 --job-key 或有效的 audio_path")
        sys.exit(1)

    if template is not None:
        templates = getattr(config, "report_templates", None)
        if templates is None or template not in templates.available:
            avail_keys = list(templates.available.keys()) if templates and templates.available else []
            available = ", ".join(avail_keys) if avail_keys else "无"
            print(f"错误: 模板 '{template}' 不存在。可用模板: {available}")
            sys.exit(1)

    # 从 meta.yaml 读取元信息（可选；未指定 --meta 时为空 dict）
    meta_input = _load_meta_yaml(meta_path) if meta_path else {}

    # Dry run: 输出管道计划
    if dry_run:
        _print_pipeline_plan(config, meta_input, audio_path_resolved)
        return None

    # 创建 store（启用追踪）
    store = PipelineStore(db_path=db_path or config.paths.db_path)

    # 清理过期的 stale job
    store.cleanup_stale()

    # 运行 Pipeline
    pipeline = MeetingPipeline(config, store=store)

    # 两段式模式：使用 pipeline.run() 以支持 mode 分发
    if mode == "full":
        # full 模式：检查 ASR / Report 缓存复用
        from meeting_minutes_agent.utils.hash_utils import compute_content_hash

        audio_hash = compute_content_hash(audio_path)
        asr_job_key = store.get_latest_complete_job(audio_hash, "asr") if not force and not force_report else None

        if asr_job_key and not force_asr:
            # ASR 已完成，跳过 ASR 直接跑 Report
            logger.info("ASR 缓存命中: %s，跳过 ASR 直接跑 Report", asr_job_key)
            result = pipeline.run(
                audio=audio_path,
                meta_input=meta_input,
                force=force,
                skip_stages=skip_stages,
                pipeline_type=pipeline_type,
                mode="report",
                template=template,
                index=restart_index,
                restart_from=restart_from,
                job_key=asr_job_key,
            )
        else:
            # 运行完整 Pipeline（ASR + Report）
            result = pipeline.run_dict(
                audio_path,
                meta_input=meta_input,
                force=force,
                skip_stages=skip_stages,
                pipeline_type=pipeline_type,
                restart_from=restart_from,
            )
    elif mode == "srt":
        # srt 模式：独立生成 SRT 字幕
        result = pipeline.run(
            audio=audio_path,
            meta_input=meta_input,
            force=force,
            skip_stages=skip_stages,
            pipeline_type=pipeline_type,
            mode=mode,
            template=template,
            index=restart_index,
            restart_from=restart_from,
            job_key=job_key,
            target_language=target_language,
            title=title,
        )
    elif mode != "full":
        result = pipeline.run(
            audio=audio_path,
            meta_input=meta_input,
            force=force,
            skip_stages=skip_stages,
            pipeline_type=pipeline_type,
            mode=mode,
            template=template,
            index=restart_index,
            restart_from=restart_from,
            job_key=job_key,
        )
    else:
        result = pipeline.run_dict(
            audio_path,
            meta_input=meta_input,
            force=force,
            skip_stages=skip_stages,
            pipeline_type=pipeline_type,
            restart_from=restart_from,
        )

    # 统一 result 为 dict（pipeline.run() 返回 MeetingResult，run_dict() 返回 dict）
    if not isinstance(result, dict):
        result = asdict(result)

    # 打印摘要
    _print_summary(result)

    # 输出产物目录到 stdout（供外部脚本解析，如 run_pipelines.py）
    meeting_dir = getattr(pipeline, "_meeting_dir", None)
    if meeting_dir is not None:
        print(f"OUTPUT_DIR={meeting_dir.resolve()}", flush=True)

    # 质量报告：full / asr / srt 模式触发，report 模式跳过（无 cluster/embedding）
    if meeting_dir is not None and not skip_quality and mode in ("full", "asr", "srt"):
        job_key = getattr(pipeline, "_job_key", None)
        try:
            from meeting_minutes_agent.quality.quality_reporter import QualityReporter

            reporter = QualityReporter.from_meeting_dir(
                meeting_dir=meeting_dir,
                cfg=config.quality,
                job_key=job_key,
                store=store,
            )
            report = reporter.compute_all()
            reporter.write(report)
        except Exception:
            logger.warning("Quality report computation failed", exc_info=True)

    # 输出报告
    if report_format == "json":
        return _save_json_report(result, config)
    else:
        return _save_markdown_report(result, config)


def _print_pipeline_plan(config, meta_input: dict, audio_path: Path) -> None:
    """输出管道计划（dry-run 模式）"""
    print(f"\n{'=' * 60}")
    print("Pipeline 计划（dry-run）")
    print(f"{'=' * 60}")
    print(f"音频文件: {audio_path.resolve()}")
    print(f"元数据: {Path(meta_input.get('_source_path', 'N/A')).resolve()}")
    print(f"配置文件: {config.__class__.__module__}")
    print("\n管道类型: meeting")
    print("阶段序列:")
    stages = [
        "stage0 (音频解码)",
        "stage1 (Silero VAD)",
        "stage2 (FSMN VAD)",
        "stage4 (说话人分离)",
        "stage5 (区间交集)",
        "stage5_5 (声纹)",
        "stage6 (ASR)",
        "stage7 (文本绑定)",
        "stage7_5 (LLM 纠错)",
        "stage8 (LLM 纪要)",
    ]
    for i, stage in enumerate(stages, 1):
        print(f"  {i}. {stage}")
    print("\n输出产物:")
    outputs = [
        "raw_transcript (原始转录)",
        "transcript (整理转录)",
        "summary (摘要)",
        "report (结构化报告)",
        "segments (片段)",
        "metrics (指标)",
    ]
    for output in outputs:
        print(f"  - {output}")
    print(f"{'=' * 60}\n")


def _print_summary(result: dict) -> None:
    """打印 Pipeline 结果摘要"""
    print(f"\n{'=' * 60}")
    print("会议纪要 Pipeline 结果")
    print(f"{'=' * 60}")
    summary = result.get("summary") or {}
    speakers = summary.get("speakers") or []
    print(f"VAD 片段:   {summary.get('vad_segments', 0)}")
    print(f"切分 chunk: {summary.get('chunks', 0)}")
    print(f"归属段:     {summary.get('attributed_segments', 0)}")
    print(f"句子:       {summary.get('sentences', 0)}")
    print(f"说话人:     {', '.join(speakers) if speakers else '无'}")
    print(f"n_clusters: {summary.get('n_clusters', 0)}")

    # Stage 8 结构化报告
    if result.get("report"):
        rpt = result["report"]
        print(f"\n{'=' * 60}")
        print("结构化会议记录")
        print(f"{'=' * 60}")
        print(f"标题: {rpt['meta']['title']}")
        print(f"时间: {rpt['meta']['datetime']}")
        print(f"地点: {rpt['meta']['location']}")
        print(f"出席: {', '.join(rpt['meta']['attendees_present']) if rpt['meta']['attendees_present'] else '无'}")
        print(f"主持: {rpt['meta']['host']}")
        print(f"记录: {rpt['meta']['recorder']}")
        print(f"议题数: {len(rpt['topics'])}")
        for i, topic in enumerate(rpt["topics"], 1):
            print(f"\n--- 议题{i}：{topic['title']} ---")
            if topic.get("introduction"):
                print(f"  背景: {topic['introduction']}")
            for op in topic.get("opinions", []):
                print(f"  **{op['speaker']}：**{op['text']}")
            if topic.get("resolution"):
                print(f"  决议: {topic['resolution']}")
        print(f"{'=' * 60}")


def _save_markdown_report(result: dict, config) -> str | None:
    """保存 Markdown 报告"""
    if result.get("markdown"):
        md_path = Path(config.paths.outputs_root) / "meeting_minutes.md"
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(result["markdown"], encoding="utf-8")
        print(f"\nMarkdown 已保存: {md_path}")
        return str(md_path)
    print(f"{'=' * 60}\n")
    return None


def _save_json_report(result: dict, config) -> str | None:
    """保存 JSON 报告"""
    # 提取结构化数据（排除大型二进制/音频数据）
    report_data = {
        "vad_segments": result.get("vad_segments", []),
        "speaker_segments": result.get("speaker_segments", []),
        "attributed_segments": result.get("attributed_segments", []),
        "transcribed_segments": result.get("transcribed_segments", []),
        "sentences": result.get("sentences", []),
        "report": result.get("report"),
        "metadata": {
            "format": "json",
            "segment_counts": {
                "vad": len(result.get("vad_segments", [])),
                "speaker": len(result.get("speaker_segments", [])),
                "attributed": len(result.get("attributed_segments", [])),
                "transcribed": len(result.get("transcribed_segments", [])),
                "sentences": len(result.get("sentences", [])),
            },
        },
    }
    json_path = Path(config.paths.outputs_root) / "meeting_report.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nJSON 报告已保存: {json_path}")
    return str(json_path)


def main():
    # Bootstrap: 在 import torch 之后调用（根入口已无法更早），
    # 但至少确保环境变量已设置，torch 后续加载模型时会生效。
    config_path = _resolve_config_path(sys.argv)
    bootstrap(config_path or "config.yaml")

    parser = argparse.ArgumentParser(
        description="Meeting Minutes Pipeline CLI",
    )

    # 子命令模式
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # run 命令（默认）
    run_parser = subparsers.add_parser("run", help="运行 Pipeline")
    run_parser.add_argument(
        "audio_path",
        nargs="?",
        default=None,
        help="音频文件路径",
    )
    run_parser.add_argument(
        "--meta",
        dest="meta_path",
        default=None,
        help="会议元数据文件路径（可选，默认不加载）",
    )
    run_parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="配置文件路径（默认：当前目录 config.yaml）",
    )
    run_parser.add_argument(
        "--force",
        dest="force",
        action="store_true",
        default=None,
        help="强制重新处理：创建新版本 job（默认：config.run.force）",
    )
    run_parser.add_argument(
        "--force-asr",
        dest="force_asr",
        action="store_true",
        default=False,
        help="强制重新运行 ASR 阶段（full 模式下跳过 Report 缓存检查）",
    )
    run_parser.add_argument(
        "--force-report",
        dest="force_report",
        action="store_true",
        default=False,
        help="强制重新运行 Report 阶段（full 模式下跳过 ASR 缓存检查）",
    )
    run_parser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=False,
        help="输出管道计划但不执行",
    )
    run_parser.add_argument(
        "--report-format",
        dest="report_format",
        choices=["markdown", "json"],
        default="markdown",
        help="报告输出格式（默认：markdown）",
    )
    run_parser.add_argument(
        "--type",
        dest="pipeline_type",
        type=str,
        default=None,
        help="指定 pipeline 类型（默认：config.run.default_pipeline_type，通常为 meeting_moss_v2）",
    )
    run_parser.add_argument(
        "--verbose",
        dest="verbose",
        action="store_true",
        default=False,
        help="输出 DEBUG 级别日志",
    )
    run_parser.add_argument(
        "--skip-quality",
        dest="skip_quality",
        action="store_true",
        default=False,
        help="跳过质量报告生成",
    )
    run_parser.add_argument(
        "--language",
        dest="language",
        type=str,
        default=None,
        help="源语言覆盖（如 zh, en, ja, ko, th；不支持 auto）",
    )
    run_parser.add_argument(
        "--mode",
        dest="mode",
        choices=["full", "asr", "report", "srt"],
        default=None,
        help="管道模式（默认：config.run.default_mode，通常为 full）",
    )
    run_parser.add_argument(
        "--target-language",
        dest="target_language",
        type=str,
        default=None,
        help="字幕翻译目标语言（如 zh, en，仅在 srt 模式下有效）",
    )
    run_parser.add_argument(
        "--title",
        dest="title",
        type=str,
        default=None,
        help="transcription 标题（仅在 srt 模式下有效，默认用文件名）",
    )
    run_parser.add_argument(
        "--index",
        dest="restart_index",
        type=int,
        default=None,
        help="从指定阶段索引重跑（0-based）",
    )
    run_parser.add_argument(
        "--restart-from",
        dest="restart_from",
        type=str,
        default=None,
        help="从指定阶段名重跑（如 moss_raw；清掉该阶段及下游缓存）",
    )
    run_parser.add_argument(
        "--job-key",
        dest="job_key",
        type=str,
        default=None,
        help="指定 job_key（用于 report 模式加载 transcription）",
    )
    run_parser.add_argument(
        "--template",
        dest="template",
        type=str,
        default=None,
        help="报告模板 key（如 meeting, formal, brief）",
    )
    run_parser.add_argument(
        "--list-transcriptions",
        dest="list_transcriptions",
        action="store_true",
        default=False,
        help="列出最近 transcription 记录（不运行 pipeline）",
    )
    run_parser.add_argument(
        "--json-output",
        dest="json_output",
        action="store_true",
        default=False,
        help="list-transcriptions 输出 JSON 格式",
    )
    run_parser.add_argument(
        "--output-root",
        dest="output_root",
        default=None,
        help="产物输出根目录（覆盖 config.yaml paths.outputs_root）",
    )

    # report 命令：从已有产物目录重新生成报告
    report_parser = subparsers.add_parser("report", help="从已有产物目录重新生成报告")
    report_parser.add_argument(
        "meeting_dir",
        help="产物目录路径（含 08_final/final_transcript.json）",
    )
    report_parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="配置文件路径（默认：当前目录 config.yaml）",
    )
    report_parser.add_argument(
        "--meta",
        dest="meta_path",
        default=None,
        help="会议元数据文件路径（可选，默认不加载）",
    )
    report_parser.add_argument(
        "--output",
        dest="output_dir",
        default=None,
        help="产物输出目录（默认：使用 meeting_dir 自身）",
    )
    report_parser.add_argument(
        "--mode",
        dest="mode",
        choices=["transcript", "report", "all"],
        default="all",
        help="产物模式（default: all）",
    )
    report_parser.add_argument(
        "--srt",
        action="store_true",
        default=False,
        help="额外生成 SRT 字幕",
    )
    report_parser.add_argument(
        "--verbose",
        dest="verbose",
        action="store_true",
        default=False,
        help="输出 DEBUG 级别日志",
    )

    # init 命令
    init_parser = subparsers.add_parser("init", help="初始化项目目录结构 + meta.yaml 模板")
    init_parser.add_argument(
        "--output",
        dest="output_dir",
        default=".",
        help="初始化目标目录（默认：当前目录）",
    )

    # 向后兼容：无子命令但有 positional arg → 旧版用法 python main.py <audio_path>
    # 等价于 python main.py run <audio_path>，直接委托给 run 子命令解析（单一真相，杜绝 flag 漂移）。
    # 必须在 parse_args() 之前检查，因为 subparsers 会拦截 positional arg。
    if len(sys.argv) > 1 and sys.argv[1] not in ("run", "init", "report", "--help", "-h"):
        sys.argv.insert(1, "run")
    # ↓ 旧式调用被 run 子命令完整解析（含 --mode 等全部 flag），继续走正常 parse_args()

    args = parser.parse_args()

    # --init 命令
    if args.command == "init":
        init_project(getattr(args, "output_dir", "."))
        return

    # report 子命令：从已有产物目录重新生成报告
    if args.command == "report":
        run_report(
            meeting_dir=args.meeting_dir,
            config_path=args.config_path,
            meta_path=args.meta_path,
            output_dir=args.output_dir,
            mode=args.mode,
            srt=args.srt,
            verbose=args.verbose,
        )
        return

    # run 子命令
    if args.command == "run":
        # --list-transcriptions: 只列出 transcription，不运行 pipeline
        if args.list_transcriptions:
            _list_transcriptions(args.json_output)
            return

        # 需要 audio_path
        if not args.audio_path:
            parser.parse_args(["run", "--help"])
            return

        run_pipeline_with_markdown(
            audio_path=args.audio_path,
            meta_path=args.meta_path,
            force=args.force,
            report_format=args.report_format,
            pipeline_type=getattr(args, "pipeline_type", None),
            dry_run=args.dry_run,
            config_path=args.config_path,
            verbose=getattr(args, "verbose", False),
            mode=getattr(args, "mode", "full"),
            restart_index=getattr(args, "restart_index", None),
            restart_from=getattr(args, "restart_from", None),
            job_key=getattr(args, "job_key", None),
            template=getattr(args, "template", None),
            target_language=getattr(args, "target_language", None),
            language=getattr(args, "language", None),
            output_root=getattr(args, "output_root", None),
            force_asr=getattr(args, "force_asr", False),
            force_report=getattr(args, "force_report", False),
            skip_quality=getattr(args, "skip_quality", False),
        )
        return

    parser.print_help()


if __name__ == "__main__":
    main()
