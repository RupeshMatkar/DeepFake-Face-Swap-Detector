from pydantic import BaseModel
from datetime import datetime
from typing import Literal

class JobCreate(BaseModel):
    """Schema for job creation response."""
    job_id: str
    status: str = 'queued'

class JobStatus(BaseModel):
    """Schema for job status response."""
    job_id: str
    status: Literal['queued', 'processing', 'done', 'failed']
    score: float | None = None
    verdict: Literal['real', 'fake'] | None = None
    frames_scored: int = 0
    frames_skipped_no_face: int = 0
    error: str | None = None

class JobRecord(BaseModel):
    """Schema for full job record from database."""
    job_id: str
    status: Literal['queued', 'processing', 'done', 'failed']
    filename: str
    created_at: datetime
    score: float | None = None
    verdict: Literal['real', 'fake'] | None = None
    frames_scored: int = 0
    frames_skipped_no_face: int = 0
    error: str | None = None
