"""Job 生命周期管理

v2: job_key 主键，--force 版本递增，无 update_meeting_dir。
"""

from __future__ import annotations

from typing import Any

from meeting_minutes_agent.utils.hash_utils import compute_content_hash
from meeting_minutes_agent.utils.logging import get_logger

logger = get_logger(__name__)


class JobManager:
    """管理 job 的创建、获取、完成、失败"""

    def __init__(self, store, config):
        self.store = store
        self.cfg = config

    # ----------------------------------------------------------
    # 创建 / 获取
    # ----------------------------------------------------------

    def setup_job(
        self,
        audio_path: str,
        meta_input: dict | None,
        *,
        force: bool = False,
        pipeline_type: str = "meeting_moss_v2",
    ) -> str:
        """创建新 job 或获取已有 job，并尝试原子获取。

        Args:
            audio_path: 音频文件路径
            meta_input: 用户传入的元信息
            force: 是否强制重新处理（递增版本）
            pipeline_type: pipeline 类型（默认 "meeting_moss_v2"）

        Returns:
            job_key
        """
        config_snapshot = self._snapshot_config()
        content_hash = compute_content_hash(audio_path)

        if force:
            # 强制重新处理：查询已有版本，递增（按 pipeline_type 过滤）
            existing = self.store.find_jobs_by_content_hash(content_hash, pipeline_type=pipeline_type)
            max_version = max((row["audio_version"] for row in existing), default=-1)
            audio_version = max_version + 1
        else:
            audio_version = 0

        job_key = self.store.get_or_create_job(
            audio_path=audio_path,
            audio_content_hash=content_hash,
            audio_version=audio_version,
            config_snapshot=config_snapshot,
            meta_input=meta_input,
            pipeline_type=pipeline_type,
        )

        # 原子获取：pending/failed → running
        acquired = self.store.try_acquire_job(job_key)
        if not acquired:
            logger.warning("Job %s was already acquired by another process", job_key)

        self.store.log(
            job_key,
            message=f"Job created: content_hash={content_hash}, type={pipeline_type}, version={audio_version}",
        )
        return job_key

    # ----------------------------------------------------------
    # 完成 / 失败
    # ----------------------------------------------------------

    def finish_job(self, job_key: str) -> None:
        """标记 job 成功完成"""
        self.store.finish_job(job_key, "success")
        logger.info("Job %s completed successfully", job_key)

    def fail_job(self, job_key: str, error: str) -> None:
        """标记 job 失败"""
        self.store.finish_job(job_key, "failed", error=error)
        logger.error("Job %s failed: %s", job_key, error)

    # ----------------------------------------------------------
    # 元信息
    # ----------------------------------------------------------

    def _snapshot_config(self) -> dict[str, Any]:
        """序列化配置快照"""
        return {
            "audio": self.cfg.audio.model_dump(mode="json"),
            "denoise": self.cfg.denoise.model_dump(mode="json"),
            "silero_vad": self.cfg.silero_vad.model_dump(mode="json"),
            "split": self.cfg.split.model_dump(mode="json"),
            "moss": self.cfg.moss.model_dump(mode="json"),
            "bridge": self.cfg.bridge.model_dump(mode="json"),
            "merge_adjacent_segments": self.cfg.merge_adjacent_segments.model_dump(mode="json"),
            "embedding": self.cfg.embedding.model_dump(mode="json"),
            "layer2_cahc": self.cfg.layer2_cahc.model_dump(mode="json"),
            "output": self.cfg.output.model_dump(mode="json"),
            "llm": self.cfg.llm.model_dump(mode="json"),
        }
