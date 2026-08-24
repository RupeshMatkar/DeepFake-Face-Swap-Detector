import os
import uuid
import logging
from pathlib import Path
from typing import Dict, Any
import yaml

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import JobCreate, JobStatus
from api.jobs import JobStore, process_video_job
from api.pipeline import InferencePipeline

# Setup basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Deepfake Face-Swap Detector API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost", "http://localhost:3000", "http://127.0.0.1"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Globals
job_store: JobStore
pipeline: InferencePipeline
config: Dict[str, Any]

def load_config() -> Dict[str, Any]:
    """Load configuration from config.yaml."""
    config_path = Path('config.yaml')
    if not config_path.exists():
        logger.warning("config.yaml not found, using default configuration.")
        return {}
    with open(config_path, 'r') as f:
        try:
            return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Failed to parse config.yaml: {e}")
            return {}

@app.on_event("startup")
async def startup_event() -> None:
    """Initialize application state on startup."""
    global job_store, pipeline, config
    
    logger.info("Starting up API server...")
    
    config = load_config()
    
    # Initialize DB
    db_path = config.get('api', {}).get('db_path', 'jobs.db')
    job_store = JobStore(db_path)
    await job_store.init_db()
    
    # Create uploads directory
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # Load pipeline
    checkpoint_path = config.get('model', {}).get('checkpoint_path', 'model.pth')
    device = config.get('model', {}).get('device', 'cpu')
    try:
        pipeline = InferencePipeline(
            checkpoint_path=checkpoint_path,
            device=device,
            config=config.get('inference', {})
        )
        logger.info("Inference pipeline loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load inference pipeline: {e}")

@app.post("/jobs", response_model=JobCreate, status_code=status.HTTP_202_ACCEPTED)
async def create_job(background_tasks: BackgroundTasks, file: UploadFile = File(...)) -> Any:
    """
    Upload a video and enqueue a processing job.
    """
    # Validate extension
    allowed_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    ext = Path(file.filename or "").suffix.lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension. Allowed: {', '.join(allowed_extensions)}"
        )
        
    max_size_mb = config.get('api', {}).get('max_file_size_mb', 50)
    
    # Save file
    file_id = str(uuid.uuid4())
    save_path = Path("uploads") / f"{file_id}{ext}"
    
    total_size = 0
    try:
        with open(save_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                total_size += len(chunk)
                if total_size > max_size_mb * 1024 * 1024:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum size of {max_size_mb}MB"
                    )
                buffer.write(chunk)
    except HTTPException:
        if save_path.exists():
            save_path.unlink()
        raise
    except Exception as e:
        logger.error(f"Failed to save uploaded file: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save file."
        )

    # Create job
    try:
        job_id = await job_store.create_job(file.filename or "unknown")
    except Exception as e:
        logger.error(f"Failed to create job in database: {e}")
        if save_path.exists():
            save_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error while creating job."
        )

    # Enqueue task
    background_tasks.add_task(
        process_video_job,
        job_id=job_id,
        video_path=str(save_path),
        job_store=job_store,
        pipeline=pipeline
    )
    
    logger.info(f"Job {job_id} enqueued for file {file.filename}")
    return {"job_id": job_id, "status": "queued"}

@app.get("/jobs/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str) -> Any:
    """
    Check the status of a processing job.
    """
    job = await job_store.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found"
        )
        
    return {
        "job_id": job.job_id,
        "status": job.status,
        "score": job.score,
        "verdict": job.verdict,
        "frames_scored": job.frames_scored,
        "frames_skipped_no_face": job.frames_skipped_no_face,
        "error": job.error
    }

@app.get("/health")
async def health_check() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}
