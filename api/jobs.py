import uuid
import logging
import os
from datetime import datetime
import aiosqlite
from pathlib import Path
from typing import Any, Optional, Dict

from api.schemas import JobRecord

logger = logging.getLogger(__name__)

class JobStore:
    """SQLite-backed async CRUD for job management."""
    
    def __init__(self, db_path: str | Path) -> None:
        """
        Initialize JobStore.
        
        Args:
            db_path: Path to the SQLite database file.
        """
        self.db_path = str(db_path)

    async def init_db(self) -> None:
        """Create the jobs table if it does not exist."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                '''
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL,
                    score REAL,
                    verdict TEXT,
                    frames_scored INTEGER DEFAULT 0,
                    frames_skipped_no_face INTEGER DEFAULT 0,
                    error TEXT
                )
                '''
            )
            await db.commit()

    async def create_job(self, filename: str) -> str:
        """
        Create a new job with a unique UUID.
        
        Args:
            filename: Original filename of the uploaded video.
            
        Returns:
            The generated job ID.
        """
        job_id = str(uuid.uuid4())
        created_at = datetime.utcnow()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                '''
                INSERT INTO jobs (job_id, status, filename, created_at)
                VALUES (?, ?, ?, ?)
                ''',
                (job_id, 'queued', filename, created_at)
            )
            await db.commit()
        return job_id

    async def get_job(self, job_id: str) -> Optional[JobRecord]:
        """
        Retrieve a job by its ID.
        
        Args:
            job_id: The ID of the job to retrieve.
            
        Returns:
            JobRecord if found, else None.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute('SELECT * FROM jobs WHERE job_id = ?', (job_id,)) as cursor:
                row = await cursor.fetchone()
                if row:
                    data = dict(row)
                    if isinstance(data['created_at'], str):
                        data['created_at'] = datetime.fromisoformat(data['created_at'])
                    return JobRecord(**data)
        return None

    async def update_job(self, job_id: str, **kwargs: Any) -> None:
        """
        Update specific fields of a job.
        
        Args:
            job_id: The ID of the job to update.
            kwargs: Fields to update.
        """
        if not kwargs:
            return
            
        set_clauses = []
        values = []
        for key, value in kwargs.items():
            set_clauses.append(f"{key} = ?")
            values.append(value)
            
        values.append(job_id)
        query = f"UPDATE jobs SET {', '.join(set_clauses)} WHERE job_id = ?"
        
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(query, tuple(values))
            await db.commit()

async def process_video_job(
    job_id: str, 
    video_path: str, 
    job_store: JobStore, 
    pipeline: Any
) -> None:
    """
    Background task to process a video job.
    
    Args:
        job_id: The ID of the job being processed.
        video_path: Path to the saved video file.
        job_store: Initialized JobStore instance.
        pipeline: Initialized InferencePipeline instance.
    """
    try:
        logger.info(f"Starting processing for job {job_id}")
        await job_store.update_job(job_id, status='processing')
        
        # Run inference pipeline
        result = pipeline.run(video_path)
        
        # Update job with results
        await job_store.update_job(
            job_id,
            status='done',
            score=result.score,
            verdict=result.verdict,
            frames_scored=result.frames_scored,
            frames_skipped_no_face=result.frames_skipped_no_face
        )
        logger.info(f"Finished processing job {job_id} successfully.")
        
    except Exception as e:
        logger.error(f"Error processing job {job_id}: {e}", exc_info=True)
        await job_store.update_job(
            job_id,
            status='failed',
            error=str(e)
        )
    finally:
        # Clean up temp video file
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
                logger.debug(f"Cleaned up file {video_path}")
        except OSError as e:
            logger.warning(f"Failed to delete temp file {video_path}: {e}")
