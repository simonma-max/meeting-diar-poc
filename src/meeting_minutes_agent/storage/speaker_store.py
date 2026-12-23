"""
SpeakerStore：声纹库 CRUD

提供 speaker_profiles / speaker_embeddings / speaker_occurrences /
pending_replacements / meeting_attendees 五张表的完整 CRUD 操作。

所有方法通过 sqlite3.Connection 执行，使用 dict 返回行。
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime

import numpy as np


class SpeakerStore:
    """声纹库 CRUD"""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    # ================================================================
    # Profile 管理
    # ================================================================

    def create_profile(
        self,
        full_name: str,
        display_name: str,
        department: str | None = None,
        role: str | None = None,
        metadata: dict | None = None,
    ) -> str:
        """
        新建声纹档案。

        Returns:
            profile_id (UUID 字符串)
        """
        profile_id = str(uuid.uuid4())
        now = datetime.now().isoformat()
        self.conn.execute(
            """INSERT INTO speaker_profiles
               (profile_id, full_name, display_name, department, role,
                metadata_json, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                profile_id,
                full_name,
                display_name,
                department,
                role,
                json.dumps(metadata or {}, ensure_ascii=False),
                now,
                now,
            ),
        )
        self.conn.commit()
        return profile_id

    def get_profile(self, profile_id: str) -> dict | None:
        """通过 profile_id 获取档案"""
        row = self.conn.execute(
            "SELECT * FROM speaker_profiles WHERE profile_id=?",
            (profile_id,),
        ).fetchone()
        if row:
            row = dict(row)
            if row.get("metadata_json"):
                row["metadata"] = json.loads(row["metadata_json"])
                del row["metadata_json"]
        return row

    def get_profile_by_name(self, full_name: str) -> list[dict]:
        """通过 full_name 查询（可重名）"""
        rows = self.conn.execute(
            "SELECT * FROM speaker_profiles WHERE full_name=?",
            (full_name,),
        ).fetchall()
        result = []
        for r in rows:
            r = dict(r)
            if r.get("metadata_json"):
                r["metadata"] = json.loads(r["metadata_json"])
                del r["metadata_json"]
            result.append(r)
        return result

    def update_display_name(self, profile_id: str, display_name: str) -> bool:
        """更新展示名，返回是否成功"""
        cur = self.conn.execute(
            """UPDATE speaker_profiles
               SET display_name=?, updated_at=?
               WHERE profile_id=?""",
            (display_name, datetime.now().isoformat(), profile_id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def delete_profile(self, profile_id: str) -> bool:
        """删除 profile（级联删除其 embeddings）"""
        cur = self.conn.execute(
            "DELETE FROM speaker_profiles WHERE profile_id=?",
            (profile_id,),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def list_profiles(
        self,
        meeting_type: str | None = None,
    ) -> list[dict]:
        """
        列出所有 profile。

        Args:
            meeting_type: 可选，仅返回在指定 meeting_type 中出现过的 profile
        """
        if meeting_type:
            rows = self.conn.execute(
                "SELECT * FROM speaker_profiles "
                "WHERE profile_id IN (SELECT profile_id FROM meeting_attendees WHERE meeting_type=?)",
                (meeting_type,),
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM speaker_profiles").fetchall()

        result = []
        for r in rows:
            r = dict(r)
            if r.get("metadata_json"):
                r["metadata"] = json.loads(r["metadata_json"])
                del r["metadata_json"]
            result.append(r)
        return result

    def merge_profiles(self, source_id: str, target_id: str) -> bool:
        """
        合并两个 profile：将 source 的 embeddings 迁移到 target。

        Args:
            source_id: 要合并的源 profile
            target_id: 目标 profile
        """
        # 迁移 embeddings
        self.conn.execute(
            """UPDATE speaker_embeddings
               SET profile_id=?
               WHERE profile_id=?""",
            (target_id, source_id),
        )
        # 删除源 profile
        self.conn.execute(
            "DELETE FROM speaker_profiles WHERE profile_id=?",
            (source_id,),
        )
        self.conn.commit()
        return True

    # ================================================================
    # Embedding 管理
    # ================================================================

    def create_embedding(
        self,
        profile_id: str,
        embedding: np.ndarray,
        quality: str = "good",
        status: str = "normal",
        model_name: str = "default",
        source_job_id: str | None = None,
        quality_score: float | None = None,
    ) -> str:
        """
        新建声纹样本。

        Args:
            profile_id: 关联的 profile
            embedding: numpy 数组，L2 归一化
            quality: good / bad
            status: normal/cold/phone/far_field/noisy
            model_name: 提取模型名称
            source_job_id: 来源 job_id
            quality_score: 质量评分

        Returns:
            embedding_id
        """
        embedding_id = str(uuid.uuid4())
        embedding_bytes = embedding.tobytes()
        embedding_dim = len(embedding)

        self.conn.execute(
            """INSERT INTO speaker_embeddings
               (embedding_id, profile_id, embedding, embedding_dim,
                model_name, status, quality, quality_score,
                sample_count, source_job_id, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)""",
            (
                embedding_id,
                profile_id,
                embedding_bytes,
                embedding_dim,
                model_name,
                status,
                quality,
                quality_score,
                source_job_id,
                datetime.now().isoformat(),
                datetime.now().isoformat(),
            ),
        )
        self.conn.commit()
        return embedding_id

    def get_profile_embeddings(
        self,
        profile_id: str,
        status: str = "normal",
    ) -> list[dict]:
        """
        获取 profile 的所有 embedding。

        Returns:
            [{embedding_id, embedding (np.ndarray), quality, status, ...}, ...]
        """
        rows = self.conn.execute(
            """SELECT * FROM speaker_embeddings
               WHERE profile_id=? AND status=?
               ORDER BY created_at DESC""",
            (profile_id, status),
        ).fetchall()

        result = []
        for r in rows:
            r = dict(r)
            if r.get("embedding"):
                r["embedding"] = np.frombuffer(r["embedding"], dtype=np.float32)
            result.append(r)
        return result

    def get_embedding(self, embedding_id: str) -> dict | None:
        """通过 embedding_id 获取单个 embedding"""
        row = self.conn.execute(
            "SELECT * FROM speaker_embeddings WHERE embedding_id=?",
            (embedding_id,),
        ).fetchone()
        if row:
            row = dict(row)
            if row.get("embedding"):
                row["embedding"] = np.frombuffer(row["embedding"], dtype=np.float32)
        return row

    def replace_embedding(
        self,
        embedding_id: str,
        new_embedding: np.ndarray,
        quality: str,
    ) -> None:
        """
        替换已有 embedding。

        Args:
            embedding_id: 要替换的 embedding
            new_embedding: 新的 embedding
            quality: 新质量 good/bad
        """
        new_bytes = new_embedding.tobytes()
        new_dim = len(new_embedding)

        self.conn.execute(
            """UPDATE speaker_embeddings
               SET embedding=?, embedding_dim=?, quality=?,
                   quality_score=NULL, sample_count=1,
                   updated_at=?
               WHERE embedding_id=?""",
            (
                new_bytes,
                new_dim,
                quality,
                datetime.now().isoformat(),
                embedding_id,
            ),
        )
        self.conn.commit()

    # ================================================================
    # Occurrence 管理
    # ================================================================

    def record_occurrence(
        self,
        job_id: str,
        local_speaker_id: str,
        profile_id: str | None,
        embedding_id: str | None,
        match_score: float,
        match_method: str,
        suggested_profile_id: str | None = None,
        segment_count: int = 0,
        total_duration_sec: float = 0.0,
        display_name: str | None = None,
    ) -> None:
        """
        记录会议中 speaker 归属。
        """
        self.conn.execute(
            """INSERT INTO speaker_occurrences
               (job_key, local_speaker_id, profile_id, embedding_id,
                display_name, match_score, match_method, suggested_profile_id,
                segment_count, total_duration_sec, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                job_id,
                local_speaker_id,
                profile_id,
                embedding_id,
                display_name,
                match_score,
                match_method,
                suggested_profile_id,
                segment_count,
                total_duration_sec,
                datetime.now().isoformat(),
            ),
        )
        self.conn.commit()

    def get_occurrences(self, job_id: str) -> list[dict]:
        """
        获取 job 的所有 speaker 归属记录。

        Returns:
            [{occurrence_id, job_id, local_speaker_id, profile_id,
              match_score, match_method, suggested_profile_id, ...}, ...]
        """
        rows = self.conn.execute(
            """SELECT * FROM speaker_occurrences
               WHERE job_key=?
               ORDER BY occurrence_id""",
            (job_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_confirmed_occurrences(self, job_id: str) -> list[dict]:
        """
        获取 job 的已确认 speaker 归属（auto / manual）。

        Returns:
            [{local_speaker_id, display_name, ...}, ...]
        """
        rows = self.conn.execute(
            """SELECT local_speaker_id, display_name
               FROM speaker_occurrences
               WHERE job_key=? AND match_method IN ('auto', 'manual')
               ORDER BY occurrence_id""",
            (job_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_pending_occurrences(self, job_id: str) -> list[dict]:
        """
        获取 job 的待审核 speaker 归属（pending_review）。

        Returns:
            [{local_speaker_id, display_name, ...}, ...]
        """
        rows = self.conn.execute(
            """SELECT local_speaker_id, display_name
               FROM speaker_occurrences
               WHERE job_key=? AND match_method = 'pending_review'
               ORDER BY occurrence_id""",
            (job_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def assign_speaker(
        self,
        job_id: str,
        local_speaker_id: str,
        profile_id: str,
        display_name: str | None = None,
    ) -> None:
        """
        人工映射：将 local_speaker_id 绑定到 profile。

        Args:
            job_id: 任务 ID
            local_speaker_id: 本地 speaker（如 spk_0）
            profile_id: 目标 profile
            display_name: 可选，覆盖 profile 的 display_name
        """
        # 先更新已有记录
        cur = self.conn.execute(
            """UPDATE speaker_occurrences
               SET profile_id=?, match_method='manual'
               WHERE job_key=? AND local_speaker_id=?""",
            (profile_id, job_id, local_speaker_id),
        )

        # 如果没有已有记录，创建新记录
        if cur.rowcount == 0:
            self.conn.execute(
                """INSERT INTO speaker_occurrences
                   (job_key, local_speaker_id, profile_id,
                    match_score, match_method, created_at)
                   VALUES (?, ?, ?, 0, 'manual', ?)""",
                (job_id, local_speaker_id, profile_id, datetime.now().isoformat()),
            )

        self.conn.commit()

    # ================================================================
    # Pending Replacement 管理
    # ================================================================

    def create_pending_replacement(
        self,
        existing_embedding_id: str,
        new_embedding: np.ndarray,
        new_quality: str,
        similarity: float,
    ) -> int:
        """
        创建待审核替换记录。

        Returns:
            id
        """
        cur = self.conn.execute(
            """INSERT INTO pending_replacements
               (existing_embedding_id, new_embedding, new_embedding_dim,
                new_quality, similarity, status, created_at)
               VALUES (?, ?, ?, ?, ?, 'pending', ?)""",
            (
                existing_embedding_id,
                new_embedding.tobytes(),
                len(new_embedding),
                new_quality,
                similarity,
                datetime.now().isoformat(),
            ),
        )
        self.conn.commit()
        return cur.lastrowid or 0  # type: ignore[return-value]

    def get_pending_replacements(
        self,
        status: str = "pending",
    ) -> list[dict]:
        """
        获取待审核替换记录。

        Returns:
            [{id, existing_embedding_id, new_embedding (np.ndarray), ...}, ...]
        """
        rows = self.conn.execute(
            """SELECT * FROM pending_replacements
               WHERE status=?
               ORDER BY created_at DESC""",
            (status,),
        ).fetchall()

        result = []
        for r in rows:
            r = dict(r)
            if r.get("new_embedding"):
                r["new_embedding"] = np.frombuffer(r["new_embedding"], dtype=np.float32)
            result.append(r)
        return result

    def approve_replacement(self, id: int, reviewer: str) -> bool:
        """
        批准替换：将新 embedding 写入已有 embedding。

        Args:
            id: pending_replacements.id
            reviewer: 审核人
        """
        row = self.conn.execute(
            "SELECT * FROM pending_replacements WHERE id=?",
            (id,),
        ).fetchone()
        if not row:
            return False

        row = dict(row)
        existing_id = row["existing_embedding_id"]
        new_emb = np.frombuffer(row["new_embedding"], dtype=np.float32)
        new_quality = row["new_quality"]
        new_dim = row["new_embedding_dim"]

        # 替换已有 embedding
        self.conn.execute(
            """UPDATE speaker_embeddings
               SET embedding=?, embedding_dim=?, quality=?, updated_at=?
               WHERE embedding_id=?""",
            (
                new_emb.tobytes(),
                new_dim,
                new_quality,
                datetime.now().isoformat(),
                existing_id,
            ),
        )

        # 更新 pending_replacements 状态
        self.conn.execute(
            """UPDATE pending_replacements
               SET status='approved', reviewed_at=?, reviewer=?
               WHERE id=?""",
            (datetime.now().isoformat(), reviewer, id),
        )

        self.conn.commit()
        return True

    def reject_replacement(self, id: int, reviewer: str) -> bool:
        """
        拒绝替换。

        Args:
            id: pending_replacements.id
            reviewer: 审核人
        """
        cur = self.conn.execute(
            """UPDATE pending_replacements
               SET status='rejected', reviewed_at=?, reviewer=?
               WHERE id=?""",
            (datetime.now().isoformat(), reviewer, id),
        )
        self.conn.commit()
        return cur.rowcount > 0

    # ================================================================
    # Meeting Attendee 管理
    # ================================================================

    def record_attendee(
        self,
        job_id: str,
        profile_id: str,
        meeting_type: str | None = None,
    ) -> None:
        """
        记录会议参会人（用于历史频率聚合 / 候选集）。
        """
        self.conn.execute(
            """INSERT INTO meeting_attendees
               (job_key, profile_id, meeting_type, created_at)
               VALUES (?, ?, ?, ?)""",
            (job_id, profile_id, meeting_type, datetime.now().isoformat()),
        )
        self.conn.commit()

    def get_attendees_by_type(
        self,
        meeting_type: str,
    ) -> list[dict]:
        """
        获取指定 meeting_type 历史中出现过的 profile。

        Returns:
            [{profile_id, full_name, display_name}, ...]
            去重后的 profile 列表
        """
        rows = self.conn.execute(
            """SELECT DISTINCT sp.*
               FROM speaker_profiles sp
               INNER JOIN meeting_attendees ma
               ON sp.profile_id = ma.profile_id
               WHERE ma.meeting_type=?
               ORDER BY sp.full_name""",
            (meeting_type,),
        ).fetchall()

        result = []
        for r in rows:
            r = dict(r)
            if r.get("metadata_json"):
                r["metadata"] = json.loads(r["metadata_json"])
                del r["metadata_json"]
            result.append(r)
        return result
