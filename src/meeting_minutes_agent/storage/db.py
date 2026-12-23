"""
SQLite 存储层：任务、阶段、产物、日志、指标

提供 PipelineStore 类，封装所有数据库操作。
产物存储委托给 ArtifactStore。

v2: job_key 主键，UPSERT 产物，原子状态迁移
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from meeting_minutes_agent.storage.artifact_store import ArtifactStore


class PipelineStore:
    """Pipeline 存储层：任务、阶段、产物、日志、指标"""

    def __init__(
        self,
        db_path: str = "data/pipeline.db",
        schema_path: str | None = None,
        artifacts_root: str = "data/artifacts",
    ):
        """
        初始化存储层。

        Args:
            db_path: SQLite 数据库路径
            schema_path: schema.sql 路径，默认从 scripts/schema.sql 加载
            artifacts_root: 产物文件根目录
        """
        db_path_obj = Path(db_path)
        db_path_obj.parent.mkdir(parents=True, exist_ok=True)

        self.db_path = str(db_path_obj)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

        # 开启 WAL 模式
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")

        # 加载 schema
        self._init_schema(schema_path)

        # 初始化 ArtifactStore
        self.artifact_store = ArtifactStore(artifacts_root)

    def _init_schema(self, schema_path: str | None) -> None:
        """加载建表语句 + 执行列迁移"""
        if schema_path is None:
            schema_path = str(Path(__file__).resolve().parent.parent / "scripts" / "schema.sql")

        schema_file = Path(schema_path)
        if schema_file.exists():
            schema = schema_file.read_text(encoding="utf-8")
            self.conn.executescript(schema)
            self.conn.commit()

        # 迁移：为旧数据库添加 pipeline_type 列
        self._migrate_add_pipeline_type()
        self.conn.commit()
        # 迁移：为旧数据库添加新索引
        self._migrate_add_indexes()
        self.conn.commit()
        # 迁移：为 stage_runs 添加 stage_key 列
        self._migrate_add_stage_key()
        self.conn.commit()
        # 迁移：为 stage_runs 添加 model_scope 列（跨模型缓存隔离）
        self._migrate_add_model_scope()
        self.conn.commit()
        # 迁移：artifacts 表 UNIQUE 约束增加 model_scope（跨模型缓存隔离）
        self._migrate_artifacts_unique_constraint()
        self.conn.commit()
        # 迁移：v6 dual job model（ASR / Report 解耦）
        self._migrate_v6_dual_job_model()
        self.conn.commit()

    def _migrate_add_pipeline_type(self) -> None:
        """迁移：jobs 表新增 pipeline_type 列（旧数据库兼容）"""
        try:
            self.conn.execute("ALTER TABLE jobs ADD COLUMN pipeline_type TEXT NOT NULL DEFAULT 'meeting_moss_v2'")
        except sqlite3.OperationalError as e:
            msg = str(e).lower()
            if "duplicate column" in msg or "already exists" in msg:
                pass  # 列已存在，预期
            else:
                raise  # 其他错误，向上传播

    def _migrate_add_indexes(self) -> None:
        """迁移：新增含 pipeline_type 的组合索引（旧数据库兼容）"""
        for idx_sql in (
            "CREATE INDEX IF NOT EXISTS idx_jobs_hash_type_version "
            "ON jobs(audio_content_hash, pipeline_type, audio_version)",
            "CREATE INDEX IF NOT EXISTS idx_jobs_lookup ON jobs(audio_content_hash, pipeline_type, audio_version DESC)",
        ):
            try:
                self.conn.execute(idx_sql)
            except sqlite3.OperationalError as e:
                msg = str(e).lower()
                if "duplicate" in msg or "already exists" in msg:
                    pass  # 索引已存在，预期
                else:
                    raise  # 其他错误，向上传播

    def _migrate_add_stage_key(self) -> None:
        """迁移：stage_runs 表新增 stage_key 列（旧数据库兼容）"""
        try:
            self.conn.execute("ALTER TABLE stage_runs ADD COLUMN stage_key TEXT")
        except sqlite3.OperationalError as e:
            msg = str(e).lower()
            if "duplicate column" in msg or "already exists" in msg:
                pass  # 列已存在，预期
            else:
                raise  # 其他错误，向上传播

    def _migrate_add_model_scope(self) -> None:
        """迁移：stage_runs 表新增 model_scope 列（用于跨模型缓存隔离）"""
        try:
            self.conn.execute("ALTER TABLE stage_runs ADD COLUMN model_scope TEXT DEFAULT ''")
        except sqlite3.OperationalError as e:
            msg = str(e).lower()
            if "duplicate column" in msg or "already exists" in msg:
                pass  # 列已存在，预期
            else:
                raise  # 其他错误，向上传播

    def _migrate_v6_dual_job_model(self) -> None:
        """迁移：jobs 表新增 v6 dual job model 列（ASR / Report 解耦）。

        新增列：
        - job_type TEXT DEFAULT 'asr'
        - parent_job_key TEXT
        - audio_stem TEXT
        - version INTEGER DEFAULT 1
        - is_latest INTEGER DEFAULT 0
        - is_complete INTEGER DEFAULT 0
        - complete_at TIMESTAMP
        - output_dir TEXT
        - archived_at TIMESTAMP
        """
        column_defs = [
            ("job_type", "TEXT DEFAULT 'asr'"),
            ("parent_job_key", "TEXT"),
            ("audio_stem", "TEXT"),
            ("version", "INTEGER DEFAULT 1"),
            ("is_latest", "INTEGER DEFAULT 0"),
            ("is_complete", "INTEGER DEFAULT 0"),
            ("complete_at", "TIMESTAMP"),
            ("output_dir", "TEXT"),
            ("archived_at", "TIMESTAMP"),
        ]
        for col_name, col_type in column_defs:
            try:
                self.conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_type}")
            except sqlite3.OperationalError as e:
                msg = str(e).lower()
                if "duplicate column" in msg or "already exists" in msg:
                    pass  # 列已存在，预期
                else:
                    raise

        # 回填已有记录
        self.conn.execute("UPDATE jobs SET job_type = 'asr' WHERE job_type IS NULL")
        self.conn.execute("UPDATE jobs SET is_latest = 1 WHERE is_latest IS NULL")
        self.conn.execute("UPDATE jobs SET is_complete = 1 WHERE is_complete IS NULL")
        self.conn.execute("UPDATE jobs SET version = 1 WHERE version IS NULL")

        # 新增索引
        for idx_sql in (
            "CREATE INDEX IF NOT EXISTS idx_jobs_job_type ON jobs(job_type)",
            "CREATE INDEX IF NOT EXISTS idx_jobs_parent ON jobs(parent_job_key)",
            "CREATE INDEX IF NOT EXISTS idx_jobs_latest_complete ON jobs(is_latest, is_complete)",
            "CREATE INDEX IF NOT EXISTS idx_jobs_audio_stem ON jobs(audio_stem)",
        ):
            try:
                self.conn.execute(idx_sql)
            except sqlite3.OperationalError as e:
                msg = str(e).lower()
                if "duplicate" in msg or "already exists" in msg:
                    pass  # 索引已存在，预期
                else:
                    raise  # 其他错误，向上传播

    def _migrate_artifacts_unique_constraint(self) -> None:
        """迁移：artifacts 表 UNIQUE 约束增加 model_scope（用于跨模型缓存隔离）。

        SQLite 不支持直接修改 UNIQUE 约束，需要重建表。
        数据迁移：保留每个 (job_key, stage_name) 的最新记录。
        """
        # 检查是否已包含 model_scope 约束
        cur = self.conn.execute("PRAGMA table_info(artifacts)")
        cols = {row[1]: row[2] for row in cur.fetchall()}
        if "model_scope" not in cols:
            return  # model_scope 列尚未添加，等待之前的迁移

        # 检查是否已有 model_scope 约束
        cur = self.conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='artifacts'")
        schema_row = cur.fetchone()
        if schema_row and "UNIQUE(job_key, stage_name, model_scope)" in schema_row[0]:
            return  # 已经是新约束，无需迁移

        # 重建 artifacts 表
        self.conn.execute("""
            CREATE TABLE artifacts_new (
                artifact_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                job_key         TEXT NOT NULL,
                stage_name      TEXT NOT NULL,
                artifact_type   TEXT NOT NULL,
                data_json       TEXT,
                file_path       TEXT,
                compression     TEXT DEFAULT 'none',
                size_bytes      INTEGER,
                compressed_bytes INTEGER,
                checksum        TEXT,
                model_scope     TEXT DEFAULT '',
                created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (job_key) REFERENCES jobs(job_key),
                UNIQUE(job_key, stage_name, model_scope)
            )
        """)

        # 迁移数据：显式列出列（兼容旧表可能缺少 compressed_bytes）
        self.conn.execute("""
            INSERT INTO artifacts_new
                (artifact_id, job_key, stage_name, artifact_type,
                 data_json, file_path, compression, size_bytes,
                 checksum, model_scope, created_at)
            SELECT artifact_id, job_key, stage_name, artifact_type,
                   data_json, file_path, compression, size_bytes,
                   checksum, COALESCE(model_scope, ''), created_at
            FROM artifacts
            WHERE artifact_id IN (
                SELECT artifact_id FROM artifacts a1
                WHERE NOT EXISTS (
                    SELECT 1 FROM artifacts a2
                    WHERE a2.job_key = a1.job_key
                      AND a2.stage_name = a1.stage_name
                      AND a2.artifact_id > a1.artifact_id
                )
            )
        """)

        self.conn.execute("DROP TABLE artifacts")
        self.conn.execute("ALTER TABLE artifacts_new RENAME TO artifacts")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_artifacts_job ON artifacts(job_key)")
        self.conn.commit()

    # ============================================================
    # Job CRUD
    # ============================================================

    def get_or_create_job(
        self,
        audio_path: str,
        audio_content_hash: str,
        audio_version: int = 0,
        config_snapshot: dict | None = None,
        meta_input: dict | None = None,
        pipeline_type: str = "meeting_moss_v2",
        model_scope: str = "",
    ) -> str:
        """
        创建或获取 job。

        如果 (audio_content_hash, pipeline_type, audio_version) 已存在且状态为 success，
        返回已有 job_key；否则创建新记录。

        Args:
            audio_path: 音频文件路径
            audio_content_hash: 音频内容哈希（SHA256 前 8 位）
            audio_version: 音频版本号（首次为 0）
            config_snapshot: 完整配置快照（JSON 序列化）
            meta_input: 用户传入的元信息
            pipeline_type: pipeline 类型（默认 "meeting_moss_v2"）

        Returns:
            job_key
        """
        row = self.conn.execute(
            """SELECT job_key FROM jobs
               WHERE audio_content_hash = ? AND audio_version = ? AND pipeline_type = ?""",
            (audio_content_hash, audio_version, pipeline_type),
        ).fetchone()

        if row is not None:
            return row["job_key"]

        job_key = f"{audio_content_hash}_{pipeline_type}"
        if model_scope:
            job_key = f"{job_key}__{model_scope}"
        if audio_version > 0:
            job_key = f"{job_key}_v{audio_version}"

        self.conn.execute(
            """INSERT INTO jobs
               (job_key, audio_content_hash, audio_version, pipeline_type, audio_path,
                config_json, meta_input_json, status, started_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)""",
            (
                job_key,
                audio_content_hash,
                audio_version,
                pipeline_type,
                audio_path,
                json.dumps(config_snapshot or {}, ensure_ascii=False, default=str),
                json.dumps(meta_input or {}, ensure_ascii=False),
                datetime.now(UTC).isoformat(),
            ),
        )
        self.conn.commit()
        return job_key

    def try_acquire_job(self, job_key: str) -> bool:
        """
        尝试将 pending/failed 状态的 job 原子转为 running。

        用于多进程/多线程场景下的原子分配。
        如果 job 已被其他进程获取，返回 False。

        Args:
            job_key: 任务键

        Returns:
            是否成功获取
        """
        cur = self.conn.execute(
            """UPDATE jobs
               SET status = 'running', started_at = ?
               WHERE job_key = ? AND status IN ('pending', 'failed')
               RETURNING job_key""",
            (datetime.now(UTC).isoformat(), job_key),
        )
        row = cur.fetchone()
        self.conn.commit()
        return row is not None

    def finish_job(
        self,
        job_key: str,
        status: str,
        error: str | None = None,
    ) -> None:
        """
        更新 job 完成状态。

        Args:
            job_key: 任务键
            status: 最终状态 ('success' / 'failed')
            error: 错误信息
        """
        self.conn.execute(
            """UPDATE jobs
               SET status = ?, finished_at = ?, error = ?
               WHERE job_key = ?""",
            (status, datetime.now(UTC).isoformat(), error, job_key),
        )
        self.conn.commit()

    def get_job(self, job_key: str) -> sqlite3.Row | None:
        """获取 job 记录"""
        return self.conn.execute("SELECT * FROM jobs WHERE job_key=?", (job_key,)).fetchone()

    def find_jobs_by_content_hash(
        self,
        content_hash: str,
        pipeline_type: str | None = None,
    ) -> list[dict]:
        """
        查询同一音频的所有 job（支持按 pipeline_type 过滤）。

        Args:
            content_hash: audio_content_hash（8 位短哈希）
            pipeline_type: 可选，按 pipeline 类型过滤

        Returns:
            记录列表（按 audio_version DESC 排序）
        """
        if pipeline_type:
            sql = """
                SELECT * FROM jobs
                WHERE audio_content_hash = ? AND pipeline_type = ?
                ORDER BY audio_version DESC
            """
            rows = self.conn.execute(sql, (content_hash, pipeline_type)).fetchall()
        else:
            sql = """
                SELECT * FROM jobs
                WHERE audio_content_hash = ?
                ORDER BY audio_version DESC
            """
            rows = self.conn.execute(sql, (content_hash,)).fetchall()

        return [dict(row) for row in rows]

    def find_jobs_by_audio_hash(self, audio_content_hash: str) -> list[dict]:
        """@deprecated 改用 find_jobs_by_content_hash()。

        内部委托给 find_jobs_by_content_hash(content_hash, pipeline_type=None)。

        Args:
            audio_content_hash: 音频内容哈希

        Returns:
            job 记录列表（按 audio_version DESC 排序）
        """
        import warnings

        warnings.warn(
            "find_jobs_by_audio_hash() 已废弃，请改用 find_jobs_by_content_hash()",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.find_jobs_by_content_hash(audio_content_hash, pipeline_type=None)

    def get_pending_jobs(self) -> list[sqlite3.Row]:
        """获取所有 pending 状态的 job"""
        return self.conn.execute("SELECT * FROM jobs WHERE status='pending' ORDER BY created_at").fetchall()

    def cleanup_stale(self, max_seconds: int = 3600) -> int:
        """
        清理超过阈值的 running 状态 job（异常中断）。

        Args:
            max_seconds: 最大运行时间（秒），超过则标记为 failed

        Returns:
            清理的 job 数量
        """
        cutoff = (datetime.now(UTC) - timedelta(seconds=max_seconds)).isoformat()
        cur = self.conn.execute(
            """UPDATE jobs
               SET status = 'failed', error = 'stale_cleanup',
                   finished_at = ?
               WHERE status = 'running' AND started_at < ?""",
            (datetime.now(UTC).isoformat(), cutoff),
        )
        self.conn.commit()
        return cur.rowcount

    # ============================================================
    # v6: Dual Job Model 查询方法
    # ============================================================

    def get_output_dir(self, job_key: str) -> str | None:
        """获取 job 的输出目录。

        Args:
            job_key: 任务键

        Returns:
            输出目录路径，未找到返回 None
        """
        row = self.conn.execute(
            "SELECT output_dir FROM jobs WHERE job_key=?",
            (job_key,),
        ).fetchone()
        return row["output_dir"] if row and row["output_dir"] else None

    def get_output_dirs(self, audio_stem: str, job_type: str = "asr") -> list[str]:
        """获取指定 audio_stem + job_type 的所有输出目录。

        Args:
            audio_stem: 音频文件名（不含扩展名）
            job_type: job 类型（asr / report）

        Returns:
            输出目录路径列表
        """
        rows = self.conn.execute(
            "SELECT output_dir FROM jobs WHERE audio_stem = ? AND job_type = ? AND output_dir IS NOT NULL",
            (audio_stem, job_type),
        ).fetchall()
        return [r["output_dir"] for r in rows if r["output_dir"]]

    def get_latest_complete_job(self, audio_hash: str, job_type: str = "asr") -> str | None:
        """获取指定音频 + job_type 的最新完成版本。

        Args:
            audio_hash: 音频内容哈希
            job_type: job 类型（asr / report）

        Returns:
            job_key，未找到返回 None
        """
        row = self.conn.execute(
            """SELECT job_key FROM jobs
               WHERE audio_content_hash = ? AND job_type = ?
               AND is_latest = 1 AND is_complete = 1
               ORDER BY version DESC LIMIT 1""",
            (audio_hash, job_type),
        ).fetchone()
        return row["job_key"] if row else None

    def get_dependent_jobs(self, parent_job_key: str) -> list[str]:
        """获取依赖指定 ASR job 的所有子 job（Report jobs）。

        Args:
            parent_job_key: 父 job 键

        Returns:
            子 job_key 列表
        """
        rows = self.conn.execute(
            "SELECT job_key FROM jobs WHERE parent_job_key = ?",
            (parent_job_key,),
        ).fetchall()
        return [r["job_key"] for r in rows]

    def get_latest_complete_report(self, asr_job_key: str) -> str | None:
        """获取指定 ASR job 的最新完成 Report job。

        Args:
            asr_job_key: ASR job 键

        Returns:
            Report job_key，未找到返回 None
        """
        row = self.conn.execute(
            """SELECT job_key FROM jobs
               WHERE parent_job_key = ? AND job_type = 'report'
               AND is_latest = 1 AND is_complete = 1
               ORDER BY version DESC LIMIT 1""",
            (asr_job_key,),
        ).fetchone()
        return row["job_key"] if row else None

    def archive_job(self, job_key: str, new_output_dir: str | None = None) -> None:
        """归档 job（标记 archived_at，更新 output_dir）。

        Args:
            job_key: 要归档的 job 键
            new_output_dir: 新的输出目录（归档后指向 archive 目录）
        """
        self.conn.execute(
            """UPDATE jobs
               SET archived_at = ?, output_dir = COALESCE(?, output_dir)
               WHERE job_key = ?""",
            (datetime.now(UTC).isoformat(), new_output_dir, job_key),
        )
        self.conn.commit()

    def mark_complete(self, job_key: str, output_dir: str | None = None) -> None:
        """标记 job 为完成状态。

        Args:
            job_key: 任务键
            output_dir: 输出目录
        """
        self.conn.execute(
            """UPDATE jobs
               SET is_complete = 1, is_latest = 1,
                   complete_at = ?, output_dir = COALESCE(?, output_dir)
               WHERE job_key = ?""",
            (datetime.now(UTC).isoformat(), output_dir, job_key),
        )
        self.conn.commit()

    def set_parent_job_key(self, child_job_key: str, parent_job_key: str) -> None:
        """设置 Report job 的 parent_job_key。

        Args:
            child_job_key: Report job 键
            parent_job_key: ASR job 键
        """
        self.conn.execute(
            "UPDATE jobs SET parent_job_key = ? WHERE job_key = ?",
            (parent_job_key, child_job_key),
        )
        self.conn.commit()

    # ============================================================
    # Stage CRUD
    # ============================================================

    def start_stage(
        self,
        job_key: str,
        stage_name: str,
        input_hash: str,
        stage_key: str | None = None,
        model_scope: str = "",
    ) -> int:
        """
        记录阶段开始。

        Args:
            job_key: 任务键
            stage_name: 阶段名称
            input_hash: 输入指纹
            stage_key: 阶段内容指纹（DAG cache 变体指纹，可选）
            model_scope: 声纹模型范围（用于 AB 测试缓存隔离，可选）

        Returns:
            run_id
        """
        cur = self.conn.execute(
            """INSERT INTO stage_runs
               (job_key, stage_name, stage_key, status, input_hash, model_scope, started_at)
               VALUES (?, ?, ?, 'running', ?, ?, ?)""",
            (job_key, stage_name, stage_key, input_hash, model_scope, datetime.now(UTC).isoformat()),
        )
        self.conn.commit()
        return cur.lastrowid or 0  # type: ignore[return-value]

    def finish_stage(
        self,
        run_id: int,
        status: str,
        output_hash: str | None = None,
        error: str | None = None,
        metrics: dict | None = None,
    ) -> None:
        """
        更新阶段完成状态。

        Args:
            run_id: 阶段运行 ID
            status: 完成状态
            output_hash: 输出指纹
            error: 错误信息
            metrics: 阶段指标
        """
        duration_ms = self._calc_duration(run_id)

        self.conn.execute(
            """UPDATE stage_runs
               SET status = ?, output_hash = ?, finished_at = ?,
                   duration_ms = ?, error = ?, metrics_json = ?
               WHERE run_id = ?""",
            (
                status,
                output_hash,
                datetime.now(UTC).isoformat(),
                duration_ms,
                error,
                json.dumps(metrics or {}, ensure_ascii=False, default=str),
                run_id,
            ),
        )
        self.conn.commit()

    def get_successful_stage(
        self,
        job_key: str,
        stage_name: str,
        input_hash: str,
    ) -> sqlite3.Row | None:
        """
        查询阶段的成功缓存记录。

        Args:
            job_key: 任务键
            stage_name: 阶段名称
            input_hash: 输入指纹

        Returns:
            阶段运行记录，未命中返回 None
        """
        return self.conn.execute(
            """SELECT * FROM stage_runs
               WHERE job_key = ? AND stage_name = ? AND input_hash = ?
               AND status = 'success' ORDER BY run_id DESC LIMIT 1""",
            (job_key, stage_name, input_hash),
        ).fetchone()

    def get_successful_stage_any_job(
        self,
        stage_name: str,
        input_hash: str,
        model_scope: str = "",
    ) -> sqlite3.Row | None:
        """
        跨所有 job 查询阶段的成功缓存记录（用于 AB compare 跨模型共享缓存）。

        Args:
            stage_name: 阶段名称
            input_hash: 输入指纹
            model_scope: 声纹模型范围（空字符串=不限，否则精确匹配）

        Returns:
            阶段运行记录，未命中返回 None
        """
        query = """SELECT * FROM stage_runs
                   WHERE stage_name = ? AND input_hash = ?
                   AND status = 'success'"""
        params: list[Any] = [stage_name, input_hash]

        if model_scope:
            query += " AND model_scope = ?"
            params.append(model_scope)

        query += " ORDER BY run_id DESC LIMIT 1"

        return self.conn.execute(query, params).fetchone()

    def get_last_successful_stage(
        self,
        job_key: str,
        stage_name: str,
    ) -> sqlite3.Row | None:
        """
        获取指定阶段最近一次成功的运行记录（不依赖 input_hash）。

        Args:
            job_key: 任务键
            stage_name: 阶段名称

        Returns:
            阶段运行记录，未找到返回 None
        """
        return self.conn.execute(
            """SELECT * FROM stage_runs
               WHERE job_key = ? AND stage_name = ? AND status = 'success'
               ORDER BY run_id DESC LIMIT 1""",
            (job_key, stage_name),
        ).fetchone()

    def get_stage_trace_by_key(
        self,
        job_key: str,
        stage_name: str,
        stage_key: str,
    ) -> sqlite3.Row | None:
        """
        按 stage_key 查询阶段的成功缓存记录（DAG cache 精确匹配）。

        用于多变体场景：同一 stage_name 但不同 stage_key 的缓存隔离。

        Args:
            job_key: 任务键
            stage_name: 阶段名称
            stage_key: 阶段内容指纹

        Returns:
            阶段运行记录，未找到返回 None
        """
        return self.conn.execute(
            """SELECT * FROM stage_runs
               WHERE job_key = ? AND stage_name = ? AND stage_key = ?
               AND status = 'success'
               ORDER BY run_id DESC LIMIT 1""",
            (job_key, stage_name, stage_key),
        ).fetchone()

    def get_stage_output_hash(self, job_key: str, stage_name: str, stage_key: str | None = None) -> str | None:
        """
        获取指定阶段最近一次成功的 output_hash。

        Args:
            job_key: 任务键
            stage_name: 阶段名称
            stage_key: 阶段内容指纹（可选，用于多变体场景）

        Returns:
            output_hash 字符串，未找到返回 None
        """
        query = """SELECT output_hash FROM stage_runs
                   WHERE job_key = ? AND stage_name = ? AND status = 'success'"""
        params: list[Any] = [job_key, stage_name]
        if stage_key:
            query += " AND stage_key = ?"
            params.append(stage_key)
        query += " ORDER BY run_id DESC LIMIT 1"
        row = self.conn.execute(query, params).fetchone()
        return row["output_hash"] if row else None

    def get_failed_stage(self, job_key: str) -> sqlite3.Row | None:
        """
        获取 job 最近一次失败的阶段。

        Args:
            job_key: 任务键

        Returns:
            阶段运行记录，无失败记录返回 None
        """
        return self.conn.execute(
            """SELECT * FROM stage_runs
               WHERE job_key = ? AND status = 'failed'
               ORDER BY run_id DESC LIMIT 1""",
            (job_key,),
        ).fetchone()

    def get_successful_stages(self, job_key: str) -> list[sqlite3.Row]:
        """
        获取 job 所有成功的阶段。

        Args:
            job_key: 任务键

        Returns:
            阶段运行记录列表
        """
        return self.conn.execute(
            """SELECT stage_name, output_hash, metrics_json
               FROM stage_runs
               WHERE job_key = ? AND status = 'success'
               ORDER BY run_id""",
            (job_key,),
        ).fetchall()

    def _calc_duration(self, run_id: int) -> int | None:
        """计算阶段运行耗时（毫秒）"""
        row = self.conn.execute("SELECT started_at FROM stage_runs WHERE run_id=?", (run_id,)).fetchone()
        if not row or not row["started_at"]:
            return None
        start = datetime.fromisoformat(row["started_at"])
        # 处理 timezone-aware 和 naive datetime 混合
        if start.tzinfo is None:
            start = start.replace(tzinfo=UTC)
        return int((datetime.now(UTC) - start).total_seconds() * 1000)

    # ============================================================
    # Artifact CRUD
    # ============================================================

    def save_artifact(
        self,
        job_key: str,
        stage_name: str,
        data: Any,
        artifact_type: str = "json",
        model_scope: str = "",
    ) -> None:
        """
        保存产物（UPSERT）。

        使用 ON CONFLICT 实现幂等写入：同 job_key + stage_name 只保留最新。

        Args:
            job_key: 任务键
            stage_name: 阶段名称
            data: 产物数据
            artifact_type: 产物类型
            model_scope: 声纹模型范围（用于 AB 测试隔离）
        """
        self.artifact_store.save(self.conn, job_key, stage_name, data, artifact_type, model_scope=model_scope)

    def load_artifact(self, job_key: str, stage_name: str) -> Any | None:
        """
        加载产物（委托给 ArtifactStore）。

        Args:
            job_key: 任务键
            stage_name: 阶段名称

        Returns:
            产物数据，未找到返回 None
        """
        return self.artifact_store.load(self.conn, job_key, stage_name)

    def load_artifact_any_job(self, stage_name: str, model_scope: str = "") -> Any | None:
        """
        跨所有 job 加载产物（用于 AB compare 跨模型共享缓存）。

        Args:
            stage_name: 阶段名称
            model_scope: 声纹模型范围（空字符串=不限，否则精确匹配）

        Returns:
            产物数据，未找到返回 None
        """
        # 获取所有唯一的 job_key
        query = """SELECT DISTINCT job_key FROM artifacts
                   WHERE stage_name = ?"""
        params: list[Any] = [stage_name]

        if model_scope:
            query += " AND model_scope = ?"
            params.append(model_scope)

        query += " ORDER BY artifact_id DESC"

        rows = self.conn.execute(query, params).fetchall()
        for row in rows:
            job_key = row["job_key"]
            artifact = self.artifact_store.load(self.conn, job_key, stage_name)
            if artifact is not None:
                return artifact
        return None

    def delete_stage_runs(self, job_key: str, stage_names: list[str]) -> int:
        """删除指定 job 的若干阶段执行记录及其产物（--restart-from 用）。

        Args:
            job_key: 任务键
            stage_names: 要清除的阶段名列表（该阶段及其下游）

        Returns:
            删除的 stage_runs 行数
        """
        if not stage_names:
            return 0

        placeholders = ",".join("?" * len(stage_names))
        params: list[Any] = [job_key, *stage_names]

        # 先取产物文件路径，删表记录后 unlink 磁盘文件（文件丢失仅忽略）
        rows = self.conn.execute(
            f"""SELECT file_path FROM artifacts
                WHERE job_key = ? AND stage_name IN ({placeholders})
                  AND file_path IS NOT NULL""",
            params,
        ).fetchall()
        for row in rows:
            path = Path(row["file_path"])
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass

        self.conn.execute(
            f"""DELETE FROM artifacts
                WHERE job_key = ? AND stage_name IN ({placeholders})""",
            params,
        )
        cur = self.conn.execute(
            f"""DELETE FROM stage_runs
                WHERE job_key = ? AND stage_name IN ({placeholders})""",
            params,
        )
        self.conn.commit()
        return cur.rowcount

    def get_artifact_output_hash(self, job_key: str, stage_name: str) -> str | None:
        """获取产物 checksum（作为输出指纹）"""
        return self.artifact_store.get_output_hash(self.conn, job_key, stage_name)

    # ============================================================
    # Log
    # ============================================================

    def log(
        self,
        job_key: str,
        stage_name: str | None = None,
        level: str = "INFO",
        message: str = "",
        extra: dict | None = None,
    ) -> None:
        """
        写入结构化日志。

        Args:
            job_key: 任务键
            stage_name: 阶段名称
            level: 日志级别
            message: 日志消息
            extra: 结构化附加信息
        """
        self.conn.execute(
            """INSERT INTO logs
               (job_key, stage_name, level, message, extra_json, timestamp)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                job_key,
                stage_name,
                level,
                message,
                json.dumps(extra or {}, ensure_ascii=False, default=str),
                datetime.now(UTC).isoformat(),
            ),
        )
        self.conn.commit()

    def get_logs(
        self,
        job_key: str,
        level: str | None = None,
        stage_name: str | None = None,
        limit: int = 100,
    ) -> list[sqlite3.Row]:
        """
        查询日志。

        Args:
            job_key: 任务键
            level: 日志级别过滤
            stage_name: 阶段名称过滤
            limit: 返回条数上限

        Returns:
            日志记录列表
        """
        query = "SELECT * FROM logs WHERE job_key=?"
        params: list = [job_key]

        if level:
            query += " AND level=?"
            params.append(level)
        if stage_name:
            query += " AND stage_name=?"
            params.append(stage_name)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        return self.conn.execute(query, params).fetchall()

    # ============================================================
    # Metric
    # ============================================================

    def metric(
        self,
        job_key: str,
        stage_name: str,
        name: str,
        value: float,
    ) -> None:
        """
        记录指标。

        Args:
            job_key: 任务键
            stage_name: 阶段名称
            name: 指标名称
            value: 指标值
        """
        self.conn.execute(
            """INSERT INTO metrics
               (job_key, stage_name, metric_name, metric_value)
               VALUES (?, ?, ?, ?)""",
            (job_key, stage_name, name, value),
        )
        self.conn.commit()

    def get_metrics(self, job_key: str, stage_name: str | None = None) -> list[sqlite3.Row]:
        """查询指标"""
        query = "SELECT * FROM metrics WHERE job_key=?"
        params: list = [job_key]
        if stage_name:
            query += " AND stage_name=?"
            params.append(stage_name)
        query += " ORDER BY timestamp"
        return self.conn.execute(query, params).fetchall()

    # ============================================================
    # Tags
    # ============================================================

    def add_tag(self, job_key: str, tag: str) -> None:
        """添加 job 标签"""
        self.conn.execute(
            "INSERT OR IGNORE INTO job_tags (job_key, tag) VALUES (?, ?)",
            (job_key, tag),
        )
        self.conn.commit()

    def remove_tag(self, job_key: str, tag: str) -> None:
        """移除 job 标签"""
        self.conn.execute(
            "DELETE FROM job_tags WHERE job_key=? AND tag=?",
            (job_key, tag),
        )
        self.conn.commit()

    def get_tags(self, job_key: str) -> list[str]:
        """获取 job 的所有标签"""
        rows = self.conn.execute("SELECT tag FROM job_tags WHERE job_key=?", (job_key,)).fetchall()
        return [r["tag"] for r in rows]

    # ============================================================
    # Cleanup
    # ============================================================

    def cleanup_old_data(
        self,
        days_map: dict[str, int] | None = None,
        exclude_tags: list[str] | None = None,
    ) -> dict[str, int]:
        """
        按天数清理旧数据。

        Args:
            days_map: {表名: 保留天数}，默认 logs=30, artifacts=30, metrics=90, stage_runs=90, jobs=90
            exclude_tags: 永不删除的标签列表

        Returns:
            {表名: 删除数量}
        """
        if days_map is None:
            days_map = {
                "logs": 30,
                "artifacts": 30,
                "metrics": 90,
                "stage_runs": 90,
                "jobs": 90,
            }

        results: dict[str, int] = {}

        for table, days in days_map.items():
            if table == "jobs":
                count = self._cleanup_jobs(days, exclude_tags or [])
            elif table == "artifacts":
                count = self._cleanup_artifacts(days)
            else:
                count = self._cleanup_simple_table(table, days)
            results[table] = count

        self.conn.commit()
        return results

    def _cleanup_simple_table(self, table: str, days: int) -> int:
        """清理简单的表（logs, metrics）"""
        cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat()
        cur = self.conn.execute(f"DELETE FROM {table} WHERE timestamp < ?", (cutoff,))
        return cur.rowcount

    def _cleanup_artifacts(self, days: int) -> int:
        """清理 artifacts：DB 记录 + 对应文件 + 空目录"""
        cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat()
        return self.artifact_store.cleanup_old_files(self.conn, cutoff)

    def _cleanup_jobs(self, days: int, exclude_tags: list[str]) -> int:
        """
        清理 jobs：成功 90 天 / 失败 180 天，排除标记的 job。

        Args:
            days: 成功 job 的保留天数（默认 90）
            exclude_tags: 永不删除的标签列表

        Returns:
            删除的 job 数量
        """
        success_cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat()
        failure_cutoff = (datetime.now(UTC) - timedelta(days=days * 2)).isoformat()
        pending_cutoff = success_cutoff  # 未完成 job 与成功 job 同阈值

        if exclude_tags:
            placeholders = ",".join("?" * len(exclude_tags))
            cur = self.conn.execute(
                f"""DELETE FROM jobs
                   WHERE (
                       (status = 'success' AND created_at < ?)
                        OR (status = 'failed' AND created_at < ?)
                        OR (status NOT IN ('success', 'failed') AND created_at < ?)
                   )
                   AND job_key NOT IN (
                       SELECT job_key FROM job_tags WHERE tag IN ({placeholders})
                   )""",
                (success_cutoff, failure_cutoff, pending_cutoff, *exclude_tags),
            )
        else:
            cur = self.conn.execute(
                """DELETE FROM jobs
                   WHERE (
                       (status = 'success' AND created_at < ?)
                        OR (status = 'failed' AND created_at < ?)
                        OR (status NOT IN ('success', 'failed') AND created_at < ?)
                   )""",
                (success_cutoff, failure_cutoff, pending_cutoff),
            )
        return cur.rowcount

    # ============================================================
    # Transcriptions（两段式 Pipeline）
    # ============================================================

    @staticmethod
    def _sentence_to_dict(s) -> dict:
        """将 Sentence 对象或 dict 转为 dict（用于 JSON 序列化）"""
        if isinstance(s, dict):
            return s
        import dataclasses

        if dataclasses.is_dataclass(s) and not isinstance(s, type):
            return dataclasses.asdict(s)
        # 回退：尝试 vars()，或手动提取
        if hasattr(s, "__dict__"):
            return dict(s.__dict__)
        raise TypeError(f"Cannot convert {type(s).__name__} to dict")

    def save_transcription(
        self,
        job_key: str,
        audio_content_hash: str,
        pipeline_type: str,
        audio_version: int,
        sentences: list,
        speaker_map: dict,
        meta: dict,
    ) -> None:
        """保存 transcription（UPSERT，与 jobs.job_key 一致）"""
        sentences_dicts = [self._sentence_to_dict(s) for s in sentences]
        sentences_json = json.dumps(sentences_dicts, ensure_ascii=False)
        speaker_map_json = json.dumps(speaker_map, ensure_ascii=False, default=str) if speaker_map else None
        meta_json = json.dumps(meta, ensure_ascii=False, default=str)
        sentence_count = len(sentences)
        speaker_ids: set[str] = set()
        for s in sentences:
            if hasattr(s, "speaker_id"):
                sid = s.speaker_id
            elif isinstance(s, dict):
                sid = s.get("speaker_id") or s.get("speaker", "")
            else:
                sid = ""
            speaker_ids.add(sid)
        unique_speakers = len(speaker_ids)
        total_chars = (
            sum(len(s.text if hasattr(s, "text") else s.get("text", "")) for s in sentences) if sentences else 0
        )

        self.conn.execute(
            """INSERT INTO transcriptions
               (job_key, audio_content_hash, pipeline_type, audio_version,
                sentences_json, speaker_map_json, meta_json,
                sentence_count, speaker_count, total_chars, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(job_key) DO UPDATE SET
                audio_content_hash = excluded.audio_content_hash,
                pipeline_type = excluded.pipeline_type,
                audio_version = excluded.audio_version,
                sentences_json = excluded.sentences_json,
                speaker_map_json = excluded.speaker_map_json,
                meta_json = excluded.meta_json,
                sentence_count = excluded.sentence_count,
                speaker_count = excluded.speaker_count,
                total_chars = excluded.total_chars""",
            (
                job_key,
                audio_content_hash,
                pipeline_type,
                audio_version,
                sentences_json,
                speaker_map_json,
                meta_json,
                sentence_count,
                unique_speakers,
                total_chars,
                datetime.now(UTC).isoformat(),
            ),
        )
        self.conn.commit()

    def list_transcriptions_by_audio(self, content_hash: str) -> list[dict]:
        """查某音频的所有 transcription，按 created_at DESC, audio_version DESC"""
        rows = self.conn.execute(
            """SELECT * FROM transcriptions
               WHERE audio_content_hash = ?
               ORDER BY created_at DESC, audio_version DESC""",
            (content_hash,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_transcription(self, job_key: str) -> dict | None:
        """读单个 transcription"""
        row = self.conn.execute("SELECT * FROM transcriptions WHERE job_key=?", (job_key,)).fetchone()
        return dict(row) if row else None

    def close(self) -> None:
        """关闭数据库连接"""
        try:
            self.conn.commit()
        except Exception:
            self.conn.rollback()
        finally:
            self.conn.close()
