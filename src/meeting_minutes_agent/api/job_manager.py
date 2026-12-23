"""
异步任务管理器

管理 Pipeline 的异步执行状态，支持：
- 提交任务 → 返回 job_id
- 查询任务状态
- 获取任务结果
"""

from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

from meeting_minutes_agent.config import get_config
from meeting_minutes_agent.pipeline import MeetingPipeline

logger = logging.getLogger(__name__)


class JobStatus(str, Enum):
    """任务状态"""

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"


@dataclass
class JobInfo:
    """任务信息"""

    job_id: str
    status: JobStatus
    audio_path: str
    meta_input: dict[str, Any] | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    progress: float = 0.0  # 0.0 ~ 1.0


class JobManager:
    """异步任务管理器"""

    def __init__(self):
        self._jobs: dict[str, JobInfo] = {}
        self._pipeline: MeetingPipeline | None = None
        self._lock = threading.Lock()
        logger.info("JobManager initialized")

    def _get_pipeline(self) -> MeetingPipeline:
        """获取或创建 Pipeline 实例"""
        if self._pipeline is None:
            config = get_config()
            self._pipeline = MeetingPipeline(config)
            logger.info("Pipeline created on first job")
        return self._pipeline

    def submit_job(
        self,
        audio_path: str,
        meta_input: dict[str, Any] | None = None,
    ) -> str:
        """
        提交异步任务。

        Args:
            audio_path: 音频文件路径
            meta_input: 元信息

        Returns:
            job_id
        """
        job_id = uuid.uuid4().hex[:12]

        with self._lock:
            self._jobs[job_id] = JobInfo(
                job_id=job_id,
                status=JobStatus.PENDING,
                audio_path=audio_path,
                meta_input=meta_input,
            )

        # 启动后台任务
        asyncio.create_task(self._run_job(job_id))
        logger.info("Job submitted: %s", job_id)
        return job_id

    async def _run_job(self, job_id: str) -> None:
        """后台执行任务"""
        with self._lock:
            job = self._jobs[job_id]
            job.status = JobStatus.RUNNING
            job.started_at = datetime.now().isoformat()

        try:
            pipeline = self._get_pipeline()
            meta_input = job.meta_input
            result = pipeline.run_dict(job.audio_path, meta_input=meta_input)

            with self._lock:
                job.status = JobStatus.SUCCESS
                job.result = result
                job.finished_at = datetime.now().isoformat()
                job.progress = 1.0

            logger.info("Job completed: %s", job_id)

        except Exception as e:
            logger.error("Job failed: %s - %s", job_id, e, exc_info=True)
            with self._lock:
                job.status = JobStatus.FAILED
                job.error = str(e)
                job.finished_at = datetime.now().isoformat()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """
        查询任务状态。

        Args:
            job_id: 任务 ID

        Returns:
            任务信息字典，未找到返回 None
        """
        with self._lock:
            job = self._jobs.get(job_id)
        if not job:
            return None

        return {
            "job_id": job.job_id,
            "status": job.status.value,
            "audio_path": job.audio_path,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
            "error": job.error,
            "progress": job.progress,
        }

    def get_result(self, job_id: str) -> dict[str, Any] | None:
        """
        获取任务结果。

        Args:
            job_id: 任务 ID

        Returns:
            任务结果字典，未找到或未完成返回 None
        """
        with self._lock:
            job = self._jobs.get(job_id)
        if not job or job.status != JobStatus.SUCCESS:
            return None
        return job.result

    def list_jobs(self) -> dict[str, Any]:
        """
        列出所有任务。

        Returns:
            {job_id: 任务信息}
        """
        with self._lock:
            jobs = dict(self._jobs)

        result = {}
        for job_id, job in jobs.items():
            result[job_id] = {
                "job_id": job.job_id,
                "status": job.status.value,
                "audio_path": job.audio_path,
                "started_at": job.started_at,
                "finished_at": job.finished_at,
                "progress": job.progress,
            }
        return result

    def cleanup_old_jobs(self, max_age_hours: int = 24) -> int:
        """
        清理过期任务记录。

        Args:
            max_age_hours: 保留小时数

        Returns:
            清理的任务数量
        """
        cutoff = datetime.now().timestamp() - max_age_hours * 3600
        to_remove = []
        with self._lock:
            for job_id, job in self._jobs.items():
                if job.finished_at:
                    finished_ts = datetime.fromisoformat(job.finished_at).timestamp()
                    if finished_ts < cutoff:
                        to_remove.append(job_id)

        for job_id in to_remove:
            del self._jobs[job_id]
        return len(to_remove)
