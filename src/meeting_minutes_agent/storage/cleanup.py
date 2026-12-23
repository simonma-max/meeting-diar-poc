"""
CleanupService：数据清理服务

提供：
- 按天数清理旧数据（logs/metrics/artifacts/stage_runs/jobs）
- 按容量清理（DB 超限时从最老 artifacts 开始删）
- 排除 never_delete_tags 标记的 job

保留策略：
- logs: 30 天
- metrics: 90 天
- artifacts: 30 天
- stage_runs: 90 天
- jobs: 成功 90 天 / 失败 180 天
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)


class CleanupService:
    """Pipeline 数据清理服务"""

    # 默认保留天数
    DEFAULT_DAYS_MAP = {
        "logs": 30,
        "metrics": 90,
        "artifacts": 30,
        "stage_runs": 90,
        "jobs_success": 90,
        "jobs_failed": 180,
    }

    def __init__(
        self,
        conn: sqlite3.Connection,
        artifacts_root: str = "data/artifacts",
        max_db_size_mb: int = 500,
    ):
        """
        初始化清理服务。

        Args:
            conn: SQLite 连接
            artifacts_root: 产物文件根目录
            max_db_size_mb: DB 上限（MB）
        """
        self.conn = conn
        self.artifacts_root = Path(artifacts_root)
        self.max_db_size_mb = max_db_size_mb

    def cleanup(
        self,
        days_map: dict[str, int] | None = None,
        exclude_tags: list[str] | None = None,
        dry_run: bool = False,
    ) -> dict[str, int]:
        """
        执行清理。

        Args:
            days_map: {表名: 保留天数}，默认使用 DEFAULT_DAYS_MAP
            exclude_tags: 永不删除的标签列表
            dry_run: 仅预览，不实际删除

        Returns:
            {清理类型: 删除数量}
        """
        if days_map is None:
            days_map = dict(self.DEFAULT_DAYS_MAP)

        results: dict[str, int] = {}

        # 1. 天数清理
        days_results = self._cleanup_by_days(days_map, exclude_tags or [], dry_run=dry_run)
        results.update(days_results)
        logger.info("Days cleanup: %s", days_results)

        # 2. 容量清理（仅在非 dry_run 时执行）
        if not dry_run:
            size_results = self._cleanup_by_size(dry_run=False)
            results.update(size_results)
            logger.info("Size cleanup: %s", size_results)

        return results

    def _cleanup_by_days(
        self,
        days_map: dict[str, int],
        exclude_tags: list[str],
        dry_run: bool = False,
    ) -> dict[str, int]:
        """
        按天数清理旧数据。

        Args:
            days_map: {表名: 保留天数}
            exclude_tags: 永不删除的标签
            dry_run: 仅预览

        Returns:
            {清理类型: 删除数量}
        """
        results: dict[str, int] = {}

        # logs: 简单表
        if "logs" in days_map:
            count = self._cleanup_table("logs", days_map["logs"], dry_run)
            results["logs"] = count

        # metrics: 简单表
        if "metrics" in days_map:
            count = self._cleanup_table("metrics", days_map["metrics"], dry_run)
            results["metrics"] = count

        # stage_runs: 简单表
        if "stage_runs" in days_map:
            count = self._cleanup_table("stage_runs", days_map["stage_runs"], dry_run)
            results["stage_runs"] = count

        # artifacts: 需要删除文件
        if "artifacts" in days_map:
            count = self._cleanup_artifacts(days_map["artifacts"], dry_run)
            results["artifacts"] = count

        # jobs: 成功/失败分别处理
        jobs_success_days = days_map.get("jobs_success")
        jobs_failed_days = days_map.get("jobs_failed")
        if jobs_success_days is not None or jobs_failed_days is not None:
            count = self._cleanup_jobs(
                jobs_success_days,
                jobs_failed_days,
                exclude_tags,
                dry_run,
            )
            results["jobs"] = count

        return results

    def _cleanup_table(
        self,
        table: str,
        days: int,
        dry_run: bool = False,
    ) -> int:
        """清理简单表（logs, metrics, stage_runs）"""
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        # logs 表用 timestamp 列，其他表用 created_at
        if table == "logs":
            query = f"DELETE FROM {table} WHERE timestamp < ?"
        else:
            query = f"DELETE FROM {table} WHERE created_at < ?"
        cur = self.conn.execute(query, (cutoff,))
        count = cur.rowcount
        if not dry_run:
            self.conn.commit()
        logger.debug("Cleaned %d rows from %s (older than %d days)", count, table, days)
        return count

    def _cleanup_artifacts(
        self,
        days: int,
        dry_run: bool = False,
    ) -> int:
        """
        清理 artifacts：DB 记录 + 对应文件 + 空目录。
        """
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()

        # 查出要删的产物（有 file_path 的）
        rows = self.conn.execute(
            """SELECT artifact_id, file_path FROM artifacts
               WHERE created_at < ? AND file_path IS NOT NULL""",
            (cutoff,),
        ).fetchall()

        deleted_files = 0
        for row in rows:
            path = Path(row["file_path"])
            if path.exists():
                if not dry_run:
                    path.unlink()
                deleted_files += 1
                logger.debug("Deleted artifact file: %s", path)

        # 删 DB 记录
        if rows and not dry_run:
            artifact_ids = [r["artifact_id"] for r in rows]
            placeholders = ",".join("?" * len(artifact_ids))
            self.conn.execute(
                f"DELETE FROM artifacts WHERE artifact_id IN ({placeholders})",
                artifact_ids,
            )
            self.conn.commit()

        # 清理空目录
        if not dry_run and self.artifacts_root.exists():
            for job_dir in self.artifacts_root.iterdir():
                if job_dir.is_dir() and not any(job_dir.iterdir()):
                    job_dir.rmdir()
                    logger.debug("Removed empty directory: %s", job_dir)

        return deleted_files + len(rows)

    def _cleanup_jobs(
        self,
        success_days: int | None,
        failed_days: int | None,
        exclude_tags: list[str],
        dry_run: bool = False,
    ) -> int:
        """
        清理 jobs：成功/失败分别处理，排除标记的 job。
        """
        total_deleted = 0

        if exclude_tags:
            placeholders = ",".join("?" * len(exclude_tags))
            exclude_clause = f"AND job_key NOT IN (SELECT job_key FROM job_tags WHERE tag IN ({placeholders}))"
            exclude_params = exclude_tags
        else:
            exclude_clause = ""
            exclude_params = []

        # 清理成功的 job
        if success_days is not None:
            cutoff = (datetime.now() - timedelta(days=success_days)).isoformat()
            query = f"""DELETE FROM jobs
                       WHERE status = 'success' AND created_at < ? {exclude_clause}"""
            cur = self.conn.execute(query, (cutoff, *exclude_params))
            total_deleted += cur.rowcount
            logger.debug(
                "Cleaned %d successful jobs (older than %d days)",
                cur.rowcount,
                success_days,
            )

        # 清理失败的 job
        if failed_days is not None:
            cutoff = (datetime.now() - timedelta(days=failed_days)).isoformat()
            query = f"""DELETE FROM jobs
                       WHERE status = 'failed' AND created_at < ? {exclude_clause}"""
            cur = self.conn.execute(query, (cutoff, *exclude_params))
            total_deleted += cur.rowcount
            logger.debug("Cleaned %d failed jobs (older than %d days)", cur.rowcount, failed_days)

        if not dry_run:
            self.conn.commit()

        return total_deleted

    def _cleanup_by_size(self, dry_run: bool = False) -> dict[str, int]:
        """
        DB 超限时从最老 artifacts 开始删，直到降到 80% 上限。
        """
        if not self.artifacts_root.exists():
            return {}

        # 获取当前 DB 大小
        db_path = Path(self.conn.execute("PRAGMA database_list").fetchone()["file"])
        if not db_path.exists():
            return {}

        current_size_mb = db_path.stat().st_size / (1024 * 1024)
        target_size_mb = self.max_db_size_mb * 0.8  # 降到 80%

        if current_size_mb <= target_size_mb:
            logger.info(
                "DB size %.1f MB <= target %.1f MB, no cleanup needed",
                current_size_mb,
                target_size_mb,
            )
            return {}

        logger.info(
            "DB size %.1f MB > target %.1f MB, starting size cleanup",
            current_size_mb,
            target_size_mb,
        )

        # 从最老的 artifacts 开始删
        deleted = 0
        rows = self.conn.execute(
            """SELECT artifact_id, file_path, size_bytes
               FROM artifacts
               WHERE file_path IS NOT NULL
               ORDER BY created_at ASC""",
        ).fetchall()

        for row in rows:
            if current_size_mb <= target_size_mb:
                break

            path = Path(row["file_path"])
            size_mb = (row["size_bytes"] or 0) / (1024 * 1024)

            if path.exists():
                if not dry_run:
                    path.unlink()
                deleted += 1
                current_size_mb -= size_mb
                logger.debug("Deleted artifact to reduce size: %s (%.1f MB)", path, size_mb)

            # 删 DB 记录
            if not dry_run:
                self.conn.execute(
                    "DELETE FROM artifacts WHERE artifact_id=?",
                    (row["artifact_id"],),
                )
                self.conn.commit()

        return {"artifacts_by_size": deleted}

    def cleanup_artifacts(self, cutoff: str) -> int:
        """
        清理指定时间之前的产物（DB 记录 + 对应文件 + 空目录）。

        Args:
            cutoff: ISO 格式时间戳，之前的产物将被删除

        Returns:
            删除的文件数量
        """
        rows = self.conn.execute(
            """SELECT artifact_id, file_path FROM artifacts
               WHERE created_at < ? AND file_path IS NOT NULL""",
            (cutoff,),
        ).fetchall()

        deleted_files = 0
        for row in rows:
            path = Path(row["file_path"])
            if path.exists():
                path.unlink()
                deleted_files += 1

        if rows:
            artifact_ids = [r["artifact_id"] for r in rows]
            placeholders = ",".join("?" * len(artifact_ids))
            self.conn.execute(
                f"DELETE FROM artifacts WHERE artifact_id IN ({placeholders})",
                artifact_ids,
            )
            self.conn.commit()

        # 清理空目录
        if self.artifacts_root.exists():
            for job_dir in self.artifacts_root.iterdir():
                if job_dir.is_dir() and not any(job_dir.iterdir()):
                    job_dir.rmdir()

        return deleted_files
