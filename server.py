from __future__ import annotations

import logging
from threading import Lock

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

from service.jobs import JobRequest, run_job

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Manim Agent Service", version="0.1.0")

_active_job_ids: set[str] = set()
_active_job_ids_lock = Lock()


class CreateJobRequest(BaseModel):
    job_id: str
    prompt: str
    webhook_url: str
    webhook_secret: str | None = None
    canvas_id: str | None = None
    block_id: str | None = None


class CreateJobResponse(BaseModel):
    job_id: str
    status: str


def _is_blank(value: str | None) -> bool:
    return value is None or not value.strip()


def _run_job_and_release(job_request: JobRequest) -> None:
    try:
        run_job(job_request)
    finally:
        with _active_job_ids_lock:
            _active_job_ids.discard(job_request.job_id)
        logger.info("Job released (job_id=%s)", job_request.job_id)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/jobs", response_model=CreateJobResponse)
def create_job(request: CreateJobRequest, background_tasks: BackgroundTasks) -> CreateJobResponse:
    if _is_blank(request.job_id):
        raise HTTPException(status_code=400, detail="job_id must not be empty")
    if _is_blank(request.prompt):
        raise HTTPException(status_code=400, detail="prompt must not be empty")
    if _is_blank(request.webhook_url):
        raise HTTPException(status_code=400, detail="webhook_url must not be empty")

    job_id = request.job_id.strip()
    with _active_job_ids_lock:
        if job_id in _active_job_ids:
            raise HTTPException(
                status_code=409,
                detail=f"Job with id '{job_id}' is already running",
            )
        _active_job_ids.add(job_id)

    job_request = JobRequest(
        job_id=job_id,
        prompt=request.prompt.strip(),
        webhook_url=request.webhook_url.strip(),
        webhook_secret=request.webhook_secret,
        canvas_id=request.canvas_id,
        block_id=request.block_id,
    )
    background_tasks.add_task(_run_job_and_release, job_request)
    logger.info("Queued background job (job_id=%s)", job_id)

    return CreateJobResponse(job_id=job_id, status="accepted")

