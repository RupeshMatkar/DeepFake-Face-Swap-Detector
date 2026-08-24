# Deepfake Face-Swap Detector

> End-to-end video deepfake detection pipeline — from training to web demo.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/framework-PyTorch-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

---

## Overview

A **portfolio / learning project** that detects face-swap deepfakes in short
video clips. It ships a complete pipeline: dataset preparation with
video-ID-based splitting, EfficientNet-B0 fine-tuning, a FastAPI inference
server with async job processing, a CLI runner, and a React frontend.

**What this project is:**
- A credible, well-scoped, honestly evaluated deepfake detector.
- A demonstration of proper ML engineering practices (no data leakage,
  reproducible splits, cross-dataset evaluation).

**What this project is NOT:**
- A commercial-grade tool aiming to beat Reality Defender, Hive, or Sensity.
- A real-time / live-stream detector.
- A multi-modal (audio + video) system.

---

## Architecture

```
                         ┌─────────────────────┐
                         │      Frontend        │
                         │   (React/Next.js)    │
                         │  upload + poll + view│
                         └──────────┬───────────┘
                                    │ HTTP (REST)
                                    ▼
                         ┌─────────────────────┐
                         │     FastAPI app      │
                         │  /jobs  /jobs/{id}   │
                         └──────────┬───────────┘
                                    │ enqueue
                                    ▼
                         ┌─────────────────────┐
                         │  Inference pipeline  │
                         │  (background task)   │
                         └──────────┬───────────┘
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
     ┌────────────────┐   ┌────────────────┐   ┌─────────────────┐
     │ Frame extractor│   │ Face detector/ │   │ CNN classifier  │
     │ (ffmpeg+OpenCV)│──▶│ aligner (MTCNN)│──▶│ (EfficientNet)  │
     └────────────────┘   └────────────────┘   └────────┬────────┘
                                                         ▼
                                                ┌────────────────┐
                                                │   Aggregator   │
                                                │ (mean score)   │
                                                └────────┬───────┘
                                                         ▼
                                                ┌────────────────┐
                                                │  Result store  │
                                                │ (SQLite)       │
                                                └────────────────┘
```

Training is a separate offline path:

```
Datasets (Celeb-DF-v2 / DFDC preview)
    → split by video ID (never by frame!)
    → frame extraction + face crop
    → training loop (PyTorch)
    → checkpoint → loaded by inference pipeline
```

---

## Quick Start

### Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.11+ |
| ffmpeg | any recent build, on PATH |
| Node.js | 18+ (for frontend only) |

### Installation

```bash
# Clone
git clone https://github.com/your-username/deepfake-detector.git
cd deepfake-detector

# Python environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

### Download Datasets

Download one or both of the supported datasets and place them under `data/raw/`:

- **Celeb-DF-v2**: [https://github.com/yuezunli/celeb-deepfakeforensics](https://github.com/yuezunli/celeb-deepfakeforensics)
- **DFDC Preview**: [https://www.kaggle.com/c/deepfake-detection-challenge](https://www.kaggle.com/c/deepfake-detection-challenge)

```
data/raw/
├── celeb-df-v2/
│   ├── real/
│   └── fake/
└── dfdc-preview/
    ├── real/
    └── fake/
```

### Training

```bash
python -m training.train
```

Checkpoints are saved to `checkpoints/`.

### CLI Inference

```bash
python run.py path/to/video.mp4
python run.py path/to/video.mp4 --checkpoint checkpoints/best_model.pth --threshold 0.5
```

### API Server

```bash
uvicorn api.main:app --reload
```

Then visit `http://127.0.0.1:8000/docs` for the interactive Swagger UI.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

### Running Tests

```bash
pytest tests/ -v
```

---

## Evaluation Results

> [!IMPORTANT]
> All numbers below cite the exact dataset and split they were measured on.
> Per project rules, no unqualified accuracy claims are made.

### In-Domain (Celeb-DF-v2, video-ID split)

| Metric | Value |
|--------|-------|
| Accuracy | *pending training* |
| AUC | *pending training* |

### Cross-Dataset (train: Celeb-DF-v2 → eval: DFDC preview, zero fine-tuning)

| Metric | Value |
|--------|-------|
| Accuracy | *pending training* |
| AUC | *pending training* |

> [!NOTE]
> Cross-dataset numbers are expected to be lower than in-domain — this is
> normal and the whole point of reporting them. A model that looks great
> in-domain but falls apart cross-dataset has not learned generalisable
> deepfake artefacts.

---

## Known Limitations

- **Mean aggregation**: video-level verdict is the mean of per-frame scores.
  A short manipulated segment in a mostly-real video gets diluted. Documented
  as a simplification, not hidden.
- **Single largest face**: when multiple faces are detected, only the largest
  is scored (MVP trade-off).
- **Compression-only artefacts**: the model is trained on compressed (c23-level)
  video; it may struggle with novel generation methods that leave different
  artefact signatures.
- **No audio analysis**: video-only; audio deepfakes are out of scope.
- **No real-time streaming**: designed for short pre-recorded clips (≤ 30s by
  default).

---

## Project Structure

```
deepfake-detector/
├── api/
│   ├── __init__.py
│   ├── main.py           # FastAPI app & routes
│   ├── pipeline.py       # Inference pipeline (extract → detect → classify)
│   ├── schemas.py        # Pydantic request/response models
│   └── jobs.py           # Job store (SQLite) + background task logic
├── training/
│   ├── __init__.py
│   ├── preprocess.py     # SINGLE SOURCE OF TRUTH for preprocessing
│   ├── model.py          # DeepfakeDetector (EfficientNet-B0 via timm)
│   ├── datasets.py       # VideoIDSplitter + DeepfakeDataset
│   ├── train.py          # Training loop
│   └── evaluate.py       # Metrics & cross-dataset evaluation
├── frontend/             # React/Next.js web UI
├── tests/
│   ├── __init__.py
│   ├── test_split.py     # Video-ID split integrity (enforces hard rule #1)
│   └── test_pipeline.py  # Preprocessing & model smoke tests
├── config.yaml           # Central configuration (no magic numbers)
├── run.py                # CLI entry point
├── requirements.txt
├── .cursorrules
├── .gitignore
├── ARCHITECTURE.md
├── DESIGN.md
├── PHASES.md
├── PRD.md
└── README.md
```

---

## License

MIT — see [LICENSE](LICENSE) for details.
