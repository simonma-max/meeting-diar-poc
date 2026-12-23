"""
ArtifactStore：智能产物存储

存储策略：
- 音频/二进制文件 → 复制到 artifacts/{job_key}/，DB 存路径 + checksum
- 小 JSON（< 512KB） → data_json 直接入库
- 大 JSON（>= 512KB） → gzip 压缩后写文件，DB 存路径 + checksum

文件目录结构：
    data/artifacts/
    └── {job_key}/
        ├── stage0_denoised.wav
        ├── stage3_spk0.wav
        ├── stage6_transcribed.json.gz
        └── stage8_report.md

v2: job_key 主键，UPSERT（ON CONFLICT），对齐新 schema
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


def _dataclass_to_dict(obj: Any) -> Any:
    """递归将 dataclass 实例转为 dict，支持嵌套 dataclass。"""
    if dataclasses.is_dataclass(obj):
        return {f.name: _dataclass_to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, list):
        return [_dataclass_to_dict(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _dataclass_to_dict(v) for k, v in obj.items()}
    return obj


class ArtifactStore:
    """智能产物存储：小 JSON 入库 / 大产物走文件"""

    JSON_INLINE_THRESHOLD = 512 * 1024  # 512KB

    def __init__(self, artifacts_root: str = "data/artifacts"):
        self.root = Path(artifacts_root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        conn: sqlite3.Connection,
        job_key: str,
        stage_name: str,
        data: Any,
        artifact_type: str = "json",
        model_scope: str = "",
    ) -> None:
        """
        智能选择存储方式（UPSERT）。

        Args:
            conn: SQLite 连接
            job_key: 任务键
            stage_name: 阶段名称
            data: 产物数据
            artifact_type: 产物类型（json / json_gz / audio / text / binary）
            model_scope: 声纹模型范围（用于 AB 测试隔离）
        """
        if artifact_type in ("audio", "binary"):
            self._save_file(conn, job_key, stage_name, data, artifact_type, model_scope=model_scope)
            return

        # JSON 类型
        data = _dataclass_to_dict(data)
        json_str = json.dumps(data, ensure_ascii=False, default=str)
        raw_size = len(json_str.encode("utf-8"))

        if raw_size < self.JSON_INLINE_THRESHOLD:
            # 小 JSON 直接入库
            conn.execute(
                """INSERT INTO artifacts
                   (job_key, stage_name, artifact_type, data_json, size_bytes, model_scope)
                   VALUES (?, ?, 'json', ?, ?, ?)
                   ON CONFLICT(job_key, stage_name, model_scope) DO UPDATE SET
                       data_json = excluded.data_json,
                       size_bytes = excluded.size_bytes,
                       artifact_type = excluded.artifact_type,
                       model_scope = excluded.model_scope""",
                (job_key, stage_name, json_str, raw_size, model_scope),
            )
        else:
            # 大 JSON 写文件 + gzip
            file_path = self._artifact_path(job_key, stage_name, "json.gz")
            compressed = gzip.compress(json_str.encode("utf-8"))
            file_path.write_bytes(compressed)

            checksum = hashlib.sha256(compressed).hexdigest()
            conn.execute(
                """INSERT INTO artifacts
                   (job_key, stage_name, artifact_type, file_path,
                    compression, size_bytes, checksum, model_scope)
                   VALUES (?, ?, 'json_gz', ?, 'gzip', ?, ?, ?)
                   ON CONFLICT(job_key, stage_name, model_scope) DO UPDATE SET
                       artifact_type = excluded.artifact_type,
                       file_path = excluded.file_path,
                       compression = excluded.compression,
                       size_bytes = excluded.size_bytes,
                       checksum = excluded.checksum,
                       model_scope = excluded.model_scope""",
                (job_key, stage_name, str(file_path), raw_size, checksum, model_scope),
            )
        conn.commit()

    def _save_file(
        self,
        conn: sqlite3.Connection,
        job_key: str,
        stage_name: str,
        src_path: str,
        artifact_type: str,
        model_scope: str = "",
    ) -> None:
        """
        音频/二进制文件：复制到 artifacts 目录，DB 存路径。

        Args:
            conn: SQLite 连接
            job_key: 任务键
            stage_name: 阶段名称
            src_path: 源文件路径
            artifact_type: 产物类型
            model_scope: 声纹模型范围（用于 AB 测试隔离）
        """
        src = Path(src_path)
        dst = self._artifact_path(job_key, stage_name, src.suffix)
        dst.write_bytes(src.read_bytes())

        file_bytes = dst.read_bytes()
        checksum = hashlib.sha256(file_bytes).hexdigest()
        file_size = dst.stat().st_size

        conn.execute(
            """INSERT INTO artifacts
               (job_key, stage_name, artifact_type, file_path,
                size_bytes, checksum, model_scope)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(job_key, stage_name, model_scope) DO UPDATE SET
                   artifact_type = excluded.artifact_type,
                   file_path = excluded.file_path,
                   size_bytes = excluded.size_bytes,
                   checksum = excluded.checksum,
                   model_scope = excluded.model_scope""",
            (job_key, stage_name, artifact_type, str(dst), file_size, checksum, model_scope),
        )
        conn.commit()

    def load(self, conn: sqlite3.Connection, job_key: str, stage_name: str) -> Any | None:
        """
        读取产物，自动处理压缩和路径。

        Args:
            conn: SQLite 连接
            job_key: 任务键
            stage_name: 阶段名称

        Returns:
            产物数据（JSON 对象 / bytes），未找到返回 None
        """
        row = conn.execute(
            """SELECT * FROM artifacts
               WHERE job_key=? AND stage_name=?
               ORDER BY artifact_id DESC LIMIT 1""",
            (job_key, stage_name),
        ).fetchone()
        if not row:
            return None

        # 小 JSON 直接从 DB 读取
        if row["data_json"]:
            return json.loads(row["data_json"])

        # 大产物从文件读取
        if row["file_path"]:
            path = Path(row["file_path"])
            if not path.exists():
                raise FileNotFoundError(f"产物文件丢失: {path}")

            raw = path.read_bytes()

            # 校验完整性
            if row["checksum"]:
                actual = hashlib.sha256(raw).hexdigest()
                if actual != row["checksum"]:
                    raise ValueError(f"产物校验失败: {path}")

            # 解压
            if row["artifact_type"] == "json_gz":
                raw = gzip.decompress(raw)

            # 解析
            if row["artifact_type"] in ("json", "json_gz"):
                return json.loads(raw.decode("utf-8"))
            return raw  # 二进制/音频返回 bytes

        return None

    def get_output_hash(self, conn: sqlite3.Connection, job_key: str, stage_name: str) -> str | None:
        """
        获取产物文件的 checksum（作为输出指纹）。

        Args:
            conn: SQLite 连接
            job_key: 任务键
            stage_name: 阶段名称

        Returns:
            checksum 字符串，未找到返回 None
        """
        row = conn.execute(
            """SELECT checksum FROM artifacts
               WHERE job_key=? AND stage_name=?
               ORDER BY artifact_id DESC LIMIT 1""",
            (job_key, stage_name),
        ).fetchone()
        return row["checksum"] if row else None

    def cleanup_old_files(self, conn: sqlite3.Connection, cutoff: str) -> int:
        """
        清理过期产物文件（DB 记录 + 对应文件 + 空目录）。

        Args:
            conn: SQLite 连接
            cutoff: ISO 格式时间戳，之前的产物将被删除

        Returns:
            删除的文件数量
        """
        # 查出要删的产物（有 file_path 的）
        rows = conn.execute(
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

        # 删 DB 记录
        if rows:
            artifact_ids = [r["artifact_id"] for r in rows]
            placeholders = ",".join("?" * len(artifact_ids))
            conn.execute(
                f"DELETE FROM artifacts WHERE artifact_id IN ({placeholders})",
                artifact_ids,
            )
            conn.commit()

        # 清理空目录
        for job_dir in self.root.iterdir():
            if job_dir.is_dir() and not any(job_dir.iterdir()):
                job_dir.rmdir()

        return deleted_files

    def _artifact_path(self, job_key: str, stage_name: str, suffix: str) -> Path:
        """
        计算产物文件路径。

        Args:
            job_key: 任务键
            stage_name: 阶段名称
            suffix: 文件后缀

        Returns:
            产物文件路径
        """
        job_dir = self.root / job_key
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir / f"{stage_name}{suffix}"
