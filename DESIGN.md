# Design — Deepfake Face-Swap Detector

## 1. Repository layout

```
/data                  # gitignored — raw + processed datasets
/training
  datasets.py          # dataset loading, video-ID-based split
  preprocess.py         # frame extraction + face crop (shared w/ serving)
  model.py               # model definition (timm wrapper)
  train.py               # training loop
  evaluate.py             # metrics, cross-dataset eval
/api
  main.py                 # FastAPI app, routes
  pipeline.py              # inference pipeline (extract→detect→classify→aggregate)
  schemas.py                # pydantic request/response models
  jobs.py                    # job store (SQLite/JSON) + background task logic
/frontend                    # React/Next.js app
/checkpoints                  # gitignored — trained model weights
config.yaml
.cursorrules
ARCHITECTURE.md
DESIGN.md
PHASES.md
PRD.md
```

`training/preprocess.py` is imported by both the training pipeline and
`api/pipeline.py` — this is the single source of truth for preprocessing,
so train/serve never drift apart (see Architecture §5).

## 2. Data schemas

### Job record (SQLite table or JSON)
```python
class Job(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "done", "failed"]
    filename: str
    created_at: datetime
    score: float | None = None            # 0.0-1.0, higher = more fake-likely
    verdict: Literal["real", "fake"] | None = None
    frames_scored: int = 0
    frames_skipped_no_face: int = 0
    error: str | None = None
```

### Per-frame result (internal, not exposed via API for MVP)
```python
class FrameResult(BaseModel):
    frame_index: int
    timestamp_sec: float
    face_detected: bool
    fake_probability: float | None   # None if no face
```

## 3. Model design

- **Backbone**: Xception or EfficientNet-B0, pretrained on ImageNet, via
  `timm`. Replace final classification head with a single sigmoid output
  (binary: real=0, fake=1).
- **Input**: 224×224 aligned face crop, normalized to ImageNet mean/std.
- **Loss**: binary cross-entropy.
- **Training regime**: fine-tune the full network (or freeze early layers
  if training is unstable/slow — try full fine-tune first, it's a small
  enough model that this is feasible on a single Colab GPU).
- **Frame → video aggregation**: MVP uses mean of per-frame probabilities.
  Document this explicitly as a simplification — it's naive because a
  short manipulated segment in an otherwise-real video gets diluted. Note
  this as a known limitation, not a hidden one.

## 4. Evaluation design (this is the part that matters most for
credibility — do not skip or shortcut)

- **Split strategy**: split by video ID (and by source identity, if the
  dataset provides it) BEFORE frame extraction. No video's frames appear
  in both train and test.
- **Primary metrics**: accuracy, AUC, and confusion matrix on the held-out
  split of the training dataset (in-domain).
- **Cross-dataset evaluation** (do this even at MVP+1, not just as a
  someday-stretch item): train on Celeb-DF-v2, evaluate on DFDC preview
  (or vice versa) with zero fine-tuning. Report this number prominently,
  even though — especially because — it will be worse than the in-domain
  number. This is the number that actually tells you and anyone reviewing
  the project whether it generalizes.
- **Report both numbers side by side in the README**, not just the best
  one. A single unqualified accuracy number is a red flag to anyone
  technical reviewing this project.

## 5. Error handling design

| Condition | Behavior |
|---|---|
| No face detected in a frame | Skip frame, increment `frames_skipped_no_face`, do not count toward score |
| Multiple faces detected | MVP: use the largest face; log a warning; document this choice |
| Video fails to decode | Job status → `failed`, `error` populated with a user-readable message |
| Video too long/large | Reject at upload with a clear size/duration limit, not a silent timeout |
| Model confidence near 0.5 | Report as-is; do not force a binary verdict without also surfacing the raw score |

## 6. Frontend design (MVP)

- Single page: file input → upload button → status area (queued/
  processing/done) → result card (verdict, score, frame counts).
- Poll `GET /jobs/{id}` every ~2s while status is queued/processing.
- No routing, no auth, no history list needed for MVP — add a "past
  results" view only after the core loop works.

## 7. Explicitly out of scope for MVP design
- Real-time/webcam/live-stream detection (different architecture entirely
  — do not half-build this into the design, it'll bloat the pipeline for
  no payoff at this stage).
- Multi-user accounts, auth, rate limiting.
- Audio deepfake detection (video-only for this project).
