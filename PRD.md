# PRD — Deepfake Face-Swap Detector

## 1. Problem statement

Face-swap deepfake video is increasingly realistic and accessible.
Commercial detection tools exist (Reality Defender, Hive, Sensity, etc.)
but even the leading ones reportedly achieve only ~78% accuracy on
in-the-wild content, well below their published benchmark numbers. This
project builds an end-to-end face-swap detection pipeline as a learning
and portfolio project — not an attempt to outperform or replace
commercial tools.

## 2. Goals

- Build and train a real face-swap detection model on an established
  academic dataset.
- Ship a complete, working pipeline: video in → verdict out, accessible
  via API and a minimal UI.
- Produce an **honest, well-documented evaluation**, including
  cross-dataset generalization, not just a single flattering accuracy
  number.
- Demonstrate solid ML-engineering fundamentals: correct train/test
  splitting, reproducible preprocessing, sensible error handling.

## 3. Non-goals (explicitly out of scope)

- Competing with or matching commercial detection accuracy.
- Real-time/live-stream/webcam detection.
- Audio deepfake / voice-clone detection.
- Multi-user product features: accounts, auth, billing, rate limiting
  beyond basic upload-size limits.
- Detecting manipulation types other than face-swap (e.g. full synthetic
  generation, lip-sync-only reenactment) — face-swap is the stated scope
  and should stay the scope.

## 4. Target audience

- Primary: yourself, as a demonstrable project (portfolio/resume,
  technical interviews, personal learning).
- Secondary: anyone technical who reviews the repo/README and evaluates
  whether the methodology is sound.

There is no external end-user base to design for at MVP stage — this
shapes scope decisions throughout (no auth, no scaling, no SLA).

## 5. Success metrics

Because "accuracy" alone is a weak and gameable metric here, success is
defined as:

- [ ] Pipeline runs end-to-end on real, varied test videos (not just
      dataset samples) without crashing.
- [ ] In-domain accuracy/AUC reported on a **video-ID-correct** split.
- [ ] Cross-dataset accuracy/AUC reported (train on dataset A, test on
      dataset B) — this number is expected to be lower, and reporting it
      honestly is itself a success criterion.
- [ ] README clearly states known limitations (generalization gap,
      compression sensitivity, demographic performance variance if
      checked) rather than only headline numbers.
- [ ] A non-technical person can use the UI to get a verdict without
      assistance.

Explicitly NOT a success metric: hitting a specific accuracy threshold
(e.g. "95%+"). A lower, honestly-reported, well-explained number is a
better outcome than an inflated one from a leaky split.

## 6. Scope

**In scope (MVP, see PHASES.md for detail):**
- Video upload → frame extraction → face detection → CNN classification
  → aggregated verdict.
- FastAPI backend, job-based async processing.
- Minimal React/Next.js frontend.
- Training on Celeb-DF-v2 and/or DFDC preview.

**In scope (stretch, post-MVP):**
- Grad-CAM explainability overlay.
- Temporal modeling instead of frame-mean aggregation.
- Second cross-dataset eval, demographic performance check.
- Hosted demo deployment.

**Out of scope:** see Non-goals above.

## 7. Constraints

- Solo developer, part-time (evenings/weekends).
- No budget for paid cloud GPU or enterprise datasets — free-tier
  Colab/Kaggle GPU and freely-downloadable datasets only.
- FaceForensics++ requires an access-request form with unpredictable
  approval time; not depended on for MVP timeline.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Frame-level train/test leakage inflates reported accuracy | Enforce video-ID split with an automated test, not manual review |
| Model overfits to one manipulation method/dataset and doesn't generalize | Cross-dataset eval is mandatory, not optional, and reported alongside in-domain numbers |
| Model trained on pristine footage fails on compressed real-world video | Train/eval on compressed dataset variant (e.g. FF++ c23-equivalent compression) |
| Detection performance varies across demographics | Note this as a known field-wide limitation; run a small check if time allows |
| Dataset access delays (FF++) block progress | Default to Celeb-DF-v2/DFDC preview (instant Kaggle access); treat FF++ as additive, not blocking |
| Synchronous video processing causes timeouts | Job-based async API from the start (see ARCHITECTURE.md) |
| Project reads as overclaiming ("beats commercial tools") | PRD, README, and demo framing all explicitly position this as a scoped learning project with honestly-reported limitations |

## 9. Milestones

See `PHASES.md` for the detailed, task-level breakdown. Summary:

1. Setup & data (2–3 days)
2. Core pipeline, untrained (4–5 days)
3. Training + honest evaluation (1–1.5 weeks)
4. API (2–3 days)
5. Minimal frontend (2–3 days)
6. **MVP complete: ~4–5 weeks part-time**
7. Stretch goals: open-ended, prioritized by remaining time/interest
