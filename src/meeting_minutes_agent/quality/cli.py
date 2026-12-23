"""CLI 独立调用：重算已有 meeting_dir 的质量报告。

用法::

    python -m meeting_minutes_agent.quality.cli --meeting-dir outputs/xxx/
    python -m meeting_minutes_agent.quality.cli --meeting-dir outputs/xxx/ --config config.yaml
    python -m meeting_minutes_agent.quality.cli --meeting-dir outputs/xxx/ --dataset alimeeting_far
    python -m meeting_minutes_agent.quality.cli --meeting-dir outputs/xxx/ --verbose
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from meeting_minutes_agent.config import load_config
from meeting_minutes_agent.quality.quality_reporter import QualityReporter
from meeting_minutes_agent.storage.db import PipelineStore


def main(argv: list[str] | None = None) -> None:
    """CLI 入口。

    Args:
        argv: 命令行参数（None 则使用 sys.argv）
    """
    parser = argparse.ArgumentParser(
        description="重算质量报告",
    )
    parser.add_argument(
        "--meeting-dir",
        required=True,
        help="pipeline 输出目录（含 08_final/, 05_embeddings/, 06_layer2_cluster/）",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="配置文件路径（默认：config.yaml）",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="数据集名称（用于阈值覆盖）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="stdout 输出告警",
    )
    parser.add_argument(
        "--job-key",
        default=None,
        help="job_key（用于 DB metrics 写入）",
    )
    args = parser.parse_args(argv)

    # 加载配置
    try:
        cfg = load_config(args.config).quality
    except Exception as e:
        print(f"错误: 加载配置文件失败: {e}", file=sys.stderr)
        sys.exit(1)

    meeting_dir = Path(args.meeting_dir)
    if not meeting_dir.exists():
        print(f"错误: meeting_dir 不存在: {meeting_dir}", file=sys.stderr)
        sys.exit(1)

    # 构造 store（用于 DB metrics）
    store: PipelineStore | None = None
    try:
        config_full = load_config(args.config)
        store = PipelineStore(db_path=config_full.paths.db_path)
    except Exception as e:
        # store 可选，失败不影响质量报告生成
        print(f"注意: 无法连接数据库: {e}", file=sys.stderr)

    reporter = QualityReporter.from_meeting_dir(
        meeting_dir=meeting_dir,
        cfg=cfg,
        job_key=args.job_key,
        dataset=args.dataset,
        verbose=args.verbose,
        store=store,
    )

    report = reporter.compute_all()
    out = reporter.write(report)
    print(f"Quality report written to {out}", flush=True)


if __name__ == "__main__":
    main()
