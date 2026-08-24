# Architecture — Deepfake Face-Swap Detector

## 1. System overview

```
                         ┌─────────────────────┐
                         │      Frontend        │
                         │   (React/Next.js)     │
                         │  upload + poll + view │
                         └──────────┬───────────┘
                                    │ HTTP (REST)
                                    ▼
                         ┌─────────────────────┐
                         │     FastAPI app       │
                         │  /jobs  /jobs/{id}    │
                         └──────────┬───────────┘
                                    │ enqueue
                                    ▼
                         ┌─────────────────────┐
                         │   Inference pipeline  │
                         │  (runs in background  │
                         │   task / worker)       │
                         └──────────┬───────────┘
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
     ┌────────────────┐   ┌────────────────┐   ┌────────────────┐
     │ Frame extractor │   │ Face detector/  │   │  CNN classifier │
     │ (ffmpeg+OpenCV) │──▶│ aligner (MTCNN) │──▶│ (Xception/EffNet)│
     └────────────────┘   └────────────────┘   └────────┬───────┘
                                                          ▼
                                                ┌────────────────┐
                                                │   Aggregator    │
                                                │ (per-frame →    │
                                                │  video verdict) │
                                                └────────┬───────┘
                                                          ▼
                                                ┌────────────────┐
                                                │  Result store   │
                                                │ (SQLite/JSON     │
                                                │  for MVP)        │
                                                └────────────────┘
```

Separate, offline path (not part of the serving system):

```
Datasets (Celeb-DF-v2 / DFDC preview / FF++)
        → split by video ID
        → frame extraction + face crop
        → training loop (PyTorch)
        → checkpoint saved, loaded by inference pipeline
```

Training and serving are decoupled. The API never trains a model; it only
loads a frozen checkpoint.

## 2. Components

### Frontend
- Upload form (video file, size-limited for MVP — e.g. 50MB / 30s cap).
- Polls job status, renders verdict + confidence + (later) flagged frames.
- No auth for MVP; single-user local/demo deployment.

### FastAPI app
- `POST /jobs` — accepts video upload, writes to disk, enqueues a
  background task, returns `{job_id, status: "queued"}`.
- `GET /jobs/{job_id}` — returns `{status, score, verdict, flagged_frames?}`.
- MVP: use FastAPI `BackgroundTasks` or a simple in-process queue. Only
  move to Celery/Redis if you actually hit concurrency problems — don't
  build for scale you don't have yet.

### Inference pipeline (the core ML system)
1. **Frame extractor** — samples ~1 fps via ffmpeg, writes frames to a temp
   dir. Handles rotation metadata and variable frame rate.
2. **Face detector/aligner** — MTCNN or RetinaFace, crops + aligns each
   detected face to a fixed size (e.g. 224×224). Frames with no face /
   multiple faces / too-small face are flagged and excluded from scoring,
   not silently defaulted.
3. **CNN classifier** — batched forward pass over face crops, outputs
   per-frame fake probability.
4. **Aggregator** — combines per-frame scores into one video-level verdict
   (mean for MVP; confidence-weighted or temporal model later).

### Result store
- MVP: SQLite table or even flat JSON files keyed by job_id. No need for
  Postgres at this scale.

## 3. API contract (MVP)

```
POST /jobs
  multipart/form-data: file
  → 202 { "job_id": "uuid", "status": "queued" }

GET /jobs/{job_id}
  → 200 { "status": "queued" | "processing" | "done" | "failed",
           "score": float | null,        # 0.0 (real) – 1.0 (fake)
           "verdict": "real" | "fake" | null,
           "frames_scored": int,
           "frames_skipped_no_face": int,
           "error": string | null }
```

## 4. Deployment view

- **MVP**: single process, FastAPI + background task, runs locally or on
  one small GPU/CPU box. No queue, no orchestration.
- **Later, only if needed**: split inference into a worker process behind
  Redis/Celery so the API stays responsive under load. Do not build this
  until the single-process version actually falls over.

## 5. Integration points that need care

- **Frontend ↔ API**: job-based polling, not a single blocking request —
  video processing takes seconds to tens of seconds; a synchronous
  request will time out on real videos even if it works on tiny test
  clips.
- **Frame extractor ↔ face detector**: face detector must tolerate frames
  with zero or multiple faces without crashing the pipeline; this boundary
  is the most common source of silent bugs.
- **Training checkpoint ↔ serving pipeline**: pin the exact preprocessing
  (resize, normalization, face-alignment method) used at train time and
  reuse it byte-for-byte at inference time — a mismatch here silently
  tanks accuracy with no error thrown.
