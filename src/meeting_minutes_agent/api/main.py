"""
API 层：FastAPI 入口

POST /transcribe      → 同步：接收音频文件，返回会议纪要
POST /transcribe/async → 异步：提交任务，返回 job_id
GET  /jobs/{job_id}   → 查询任务状态
GET  /jobs/{job_id}/result → 获取任务结果
GET  /jobs            → 列出所有任务
GET  /health          → 健康检查
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from meeting_minutes_agent.api.job_manager import JobManager
from meeting_minutes_agent.api.speakers import router as speakers_router
from meeting_minutes_agent.config import get_config
from meeting_minutes_agent.utils.logging import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Meeting Minutes Pipeline",
    description="音频 → 会议纪要 Pipeline API",
    version="0.1.0",
)

# 全局 JobManager 实例
_job_manager: JobManager | None = None


def get_job_manager() -> JobManager:
    """获取或创建 JobManager 实例（单例）"""
    global _job_manager
    if _job_manager is None:
        _job_manager = JobManager()
    return _job_manager


@app.get("/health")
async def health() -> dict[str, str]:
    """健康检查"""
    return {"status": "ok"}


@app.post("/transcribe")
async def transcribe_sync(
    audio_file: UploadFile = File(..., description="音频文件 (wav/mp3/m4a)"),
) -> JSONResponse:
    """
    同步模式：接收音频文件，运行 Pipeline，返回会议纪要。

    适用于短音频（< 5 分钟）。
    """
    # 1. 保存临时文件
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False,
            dir="./temp",
        ) as tmp:
            content = await audio_file.read()
            tmp.write(content)
            tmp_path = tmp.name
    except Exception as e:
        logger.error("Failed to save uploaded file: %s", e)
        raise HTTPException(status_code=400, detail=f"文件保存失败: {e}")

    try:
        # 2. 获取 pipeline 并运行
        from meeting_minutes_agent.pipeline import MeetingPipeline

        config = get_config()
        pipeline = MeetingPipeline(config)
        result = pipeline.run_dict(tmp_path)

        # 3. 返回结果
        return JSONResponse(content=result)

    except Exception as e:
        logger.error("Pipeline failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"处理失败: {e}")

    finally:
        # 4. 清理临时文件
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass


@app.post("/transcribe/async")
async def transcribe_async(
    audio_file: UploadFile = File(..., description="音频文件 (wav/mp3/m4a)"),
    title: str = "",
    datetime: str = "",
    location: str = "",
) -> JSONResponse:
    """
    异步模式：接收音频文件，提交后台任务，返回 job_id。

    适用于长音频或高并发场景。
    通过 /jobs/{job_id} 查询进度。
    """
    # 1. 保存临时文件
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False,
            dir="./temp",
        ) as tmp:
            content = await audio_file.read()
            tmp.write(content)
            tmp_path = tmp.name
    except Exception as e:
        logger.error("Failed to save uploaded file: %s", e)
        raise HTTPException(status_code=400, detail=f"文件保存失败: {e}")

    try:
        # 2. 提交异步任务
        job_manager = get_job_manager()
        meta_input = {}
        if title:
            meta_input["title"] = title
        if datetime:
            meta_input["datetime"] = datetime
        if location:
            meta_input["location"] = location

        job_id = job_manager.submit_job(
            audio_path=tmp_path,
            meta_input=meta_input if meta_input else None,
        )

        return JSONResponse(content={"job_id": job_id, "status": "pending"})

    except Exception as e:
        logger.error("Failed to submit job: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"提交失败: {e}")


@app.get("/jobs")
async def list_jobs() -> dict[str, Any]:
    """列出所有任务"""
    job_manager = get_job_manager()
    return job_manager.list_jobs()


@app.get("/jobs/{job_id}")
async def get_job(job_id: str) -> JSONResponse:
    """
    查询任务状态。

    Args:
        job_id: 任务 ID

    Returns:
        任务信息（status, progress, error 等）
    """
    job_manager = get_job_manager()
    job_info = job_manager.get_job(job_id)

    if job_info is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    return JSONResponse(content=job_info)


@app.get("/jobs/{job_id}/result")
async def get_job_result(job_id: str) -> JSONResponse:
    """
    获取任务结果。

    Args:
        job_id: 任务 ID

    Returns:
        完整的 Pipeline 结果
    """
    job_manager = get_job_manager()
    result = job_manager.get_result(job_id)

    if result is None:
        job_info = job_manager.get_job(job_id)
        if job_info is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        raise HTTPException(
            status_code=400,
            detail=f"Job not ready (current status: {job_info['status']})",
        )

    return JSONResponse(content=result)


# ================================================================
# 路由挂载
# ================================================================

app.include_router(speakers_router)
