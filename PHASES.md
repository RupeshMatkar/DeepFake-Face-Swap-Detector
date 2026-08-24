# Build Phases — Deepfake Face-Swap Detector

Estimates assume part-time (evenings/weekends) solo work. Each phase has an
explicit exit criterion — don't move on until it's met, or later phases
inherit silent bugs.

---

## Phase 0 — Setup & data (2–3 days)

**Goal**: environment ready, dataset in hand, sanity-checked.

- [ ] Set up Python env (PyTorch, timm, facenet-pytorch, OpenCV, ffmpeg).
- [ ] Download **Celeb-DF-v2** and/or **DFDC preview** from Kaggle
      (instant access — don't wait on FaceForensics++'s request form;
      treat FF++ as a stretch add later if approval comes through).
- [ ] Sanity-check the data: play a few real and fake clips, confirm
      labels make sense, check video lengths/resolutions/frame rates.
- [ ] Build the **video-ID-based train/val/test split** and write a test
      that asserts no video ID appears in more than one split.

**Exit criteria**: you can list train/val/test video paths with zero
overlap, verified by a script, not by eye.

---

## Phase 1 — Core detection pipeline (4–5 days)

**Goal**: a CLI script that takes one video and prints a verdict. No API,
no UI yet.

- [ ] Frame extraction via ffmpeg (~1 fps), handling rotation metadata.
- [ ] Face detection/alignment (MTCNN/RetinaFace), with explicit handling
      of no-face / multi-face frames.
- [ ] Wire up a pretrained backbone (Xception/EfficientNet-B0 via timm)
      for inference (untrained weights are fine at this stage — the goal
      is proving the pipeline runs end-to-end).
- [ ] Confirm batched inference works and is reasonably fast.

**Exit criteria**: `python run.py path/to/video.mp4` prints frame counts,
skip counts, and a (still-untrained, so meaningless) score without
crashing on 5+ different real test videos, including at least one
awkward one (phone-shot, rotated, unusual codec).

---

## Phase 2 — Training + honest evaluation (1–1.5 weeks)

**Goal**: an actually-trained classifier with a documented, honest eval.

- [ ] Training loop (Colab/Kaggle GPU), checkpointing, basic logging.
- [ ] Train on Celeb-DF-v2 (or DFDC preview) train split.
- [ ] Evaluate on the in-domain held-out test split: accuracy, AUC,
      confusion matrix.
- [ ] Evaluate cross-dataset (train on one, test on the other, zero
      fine-tuning) — do this now, not as a "someday" item.
- [ ] Write up both numbers side by side, with a short honest paragraph
      on what the gap tells you.

**Exit criteria**: two evaluation numbers exist (in-domain and
cross-dataset) and are documented together, not just the flattering one.

---

## Phase 3 — API wrapper (2–3 days)

**Goal**: the pipeline is callable over HTTP as a job.

- [ ] FastAPI app: `POST /jobs`, `GET /jobs/{id}`.
- [ ] Background task runs the Phase 1/2 pipeline with the trained
      checkpoint.
- [ ] Job store (SQLite or JSON) tracks status/result.
- [ ] Explicit size/duration limit on uploads, with a clear rejection
      message when exceeded.

**Exit criteria**: you can `curl` a video in, poll, and get a verdict
back — video processing does not block the request.

---

## Phase 4 — Minimal frontend (2–3 days)

**Goal**: a non-technical person can use this without a terminal.

- [ ] Upload form, polling status view, result card.
- [ ] Basic error states surfaced (no face detected, upload too large,
      processing failed).

**Exit criteria**: someone who's never seen the code can upload a video
and get a verdict without your help.

---

## Phase 5 — Stretch goals (open-ended, pick based on time/interest)

Only start these once Phases 0–4 are solid — a flashy add-on on top of an
unverified pipeline is worse than no add-on.

- [ ] **Grad-CAM overlay** on flagged frames — highest payoff for making
      a demo memorable; shows *why*, not just a number.
- [ ] **Temporal model** (small LSTM/3D-CNN over per-frame features)
      instead of naive mean aggregation.
- [ ] **Third dataset** for a second cross-dataset generalization number.
- [ ] **Dockerize** + deploy a hosted demo with sane rate limits.
- [ ] Short **demographic-performance check** (does the model behave
      differently across visibly different skin tones/ages in your test
      set?) — even a small honest paragraph on this is a differentiator.

---

## Running total

| Phase | Estimate |
|---|---|
| 0 — Setup & data | 2–3 days |
| 1 — Core pipeline | 4–5 days |
| 2 — Train + eval | 1–1.5 weeks |
| 3 — API | 2–3 days |
| 4 — Frontend | 2–3 days |
| **MVP total** | **~4–5 weeks part-time** |
| 5 — Stretch | open-ended |
