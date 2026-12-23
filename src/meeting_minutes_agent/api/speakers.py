"""
声纹库 REST API（§6.6）

路由：
- Profile CRUD: GET/POST /speakers, GET /speakers/{id},
  PATCH /speakers/{id}/display_name, DELETE /speakers/{id}
- Pending Replacement: GET /speakers/pending_replacements,
  POST /speakers/pending_replacements/{id}/approve,
  POST /speakers/pending_replacements/{id}/reject
- Speaker Assign: POST /jobs/{job_id}/speakers/{local_speaker_id}/assign
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from meeting_minutes_agent.storage.speaker_store import SpeakerStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/speakers", tags=["speakers"])


# ================================================================
# Pydantic Models
# ================================================================


class SpeakerCreate(BaseModel):
    full_name: str
    display_name: str
    department: str | None = None
    metadata: dict | None = None


class SpeakerUpdate(BaseModel):
    display_name: str


class SpeakerResponse(BaseModel):
    profile_id: str
    full_name: str
    display_name: str
    department: str | None = None
    metadata: dict | None = None

    class Config:
        from_attributes = True


class PendingReplacementResponse(BaseModel):
    id: str
    existing_embedding_id: str
    similarity: float | None = None
    status: str
    new_quality: str

    class Config:
        from_attributes = True


class SpeakerAssignRequest(BaseModel):
    profile_id: str
    display_name: str | None = None


# ================================================================
# Helper
# ================================================================


def _get_store() -> SpeakerStore:
    """获取 SpeakerStore 实例（从 JobManager 获取）"""
    from meeting_minutes_agent.api.job_manager import JobManager

    jm = JobManager()
    if jm.store is None:  # type: ignore[attr-defined]
        raise HTTPException(status_code=503, detail="SpeakerStore 未初始化")
    return jm.store  # type: ignore[attr-defined]


# ================================================================
# Profile CRUD
# ================================================================


@router.get("/", response_model=list[SpeakerResponse])
async def list_speakers() -> list[dict[str, Any]]:
    """列出所有声纹 profile"""
    store = _get_store()
    profiles = store.list_profiles()
    return profiles


@router.post("/", response_model=SpeakerResponse, status_code=201)
async def create_speaker(body: SpeakerCreate) -> dict[str, Any]:
    """创建新的声纹 profile"""
    store = _get_store()
    profile_id = store.create_profile(
        full_name=body.full_name,
        display_name=body.display_name,
        department=body.department,
        metadata=body.metadata,
    )
    return {
        "profile_id": profile_id,
        "full_name": body.full_name,
        "display_name": body.display_name,
    }


@router.get("/{profile_id}", response_model=SpeakerResponse)
async def get_speaker(profile_id: str) -> dict[str, Any]:
    """获取指定 profile"""
    store = _get_store()
    profile = store.get_profile(profile_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Profile not found: {profile_id}")
    return profile


@router.patch("/{profile_id}/display_name", response_model=SpeakerResponse)
async def update_display_name(
    profile_id: str,
    body: SpeakerUpdate,
) -> dict[str, Any]:
    """更新 display_name"""
    store = _get_store()
    store.update_display_name(profile_id, body.display_name)
    profile = store.get_profile(profile_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Profile not found: {profile_id}")
    return profile


@router.delete("/{profile_id}", status_code=204)
async def delete_speaker(profile_id: str) -> None:
    """删除 profile"""
    store = _get_store()
    store.delete_profile(profile_id)


# ================================================================
# Pending Replacement
# ================================================================


@router.get("/pending_replacements", response_model=list[PendingReplacementResponse])
async def list_pending_replacements() -> list[dict[str, Any]]:
    """列出所有待审核的声纹替换"""
    store = _get_store()
    replacements = store.get_pending_replacements()
    return replacements


@router.post("/pending_replacements/{id}/approve", response_model=PendingReplacementResponse)
async def approve_replacement(id: str) -> dict[str, Any]:
    """审核通过：用新 embedding 替换旧 embedding"""
    store = _get_store()
    try:
        store.approve_pending_replacement(id)  # type: ignore[attr-defined]
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"id": id, "status": "approved"}


@router.post("/pending_replacements/{id}/reject", status_code=200)
async def reject_replacement(id: str) -> dict[str, Any]:
    """审核拒绝：保留旧 embedding"""
    store = _get_store()
    try:
        store.reject_pending_replacement(id)  # type: ignore[attr-defined]
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"id": id, "status": "rejected"}


# ================================================================
# Speaker Assign
# ================================================================


@router.post("/jobs/{job_id}/speakers/{local_speaker_id}/assign", response_model=SpeakerResponse)
async def assign_speaker(
    job_id: str,
    local_speaker_id: str,
    body: SpeakerAssignRequest,
) -> dict[str, Any]:
    """
    人工分配：将 local_speaker_id 绑定到指定 profile。
    """
    store = _get_store()
    # 验证 profile 存在
    profile = store.get_profile(body.profile_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Profile not found: {body.profile_id}")

    store.assign_speaker(
        job_id=job_id,
        local_speaker_id=local_speaker_id,
        profile_id=body.profile_id,
        display_name=body.display_name,
    )
    return profile
