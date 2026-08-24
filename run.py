"""
CLI entry point for the Deepfake Face-Swap Detector.

Provides a single-command interface for running inference on a video file
without needing to spin up the full FastAPI server. Useful for quick local
testing, batch scripting, and CI smoke-checks against a known-good video.
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import yaml


def _setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a human-readable console format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_config(config_path: Path) -> dict:
    """
    Load YAML configuration from *config_path*.

    Returns an empty dict (with a warning) if the file doesn't exist, so that
    the CLI still works with pure defaults when no config.yaml is present.
    """
    logger = logging.getLogger(__name__)

    if not config_path.exists():
        logger.warning("Config file %s not found — using defaults.", config_path)
        return {}

    with open(config_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if data is None:
        logger.warning("Config file %s is empty — using defaults.", config_path)
        return {}

    return data


def _detect_device(requested: Optional[str] = None) -> str:
    """
    Resolve the compute device.

    Why auto-detect?  Users on CPU-only machines shouldn't have to remember to
    pass ``--device cpu`` every time — defaulting to 'auto' avoids a confusing
    CUDA error on first run.
    """
    import torch  # deferred so --help stays fast

    if requested and requested != "auto":
        return requested

    return "cuda" if torch.cuda.is_available() else "cpu"


def _build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser with all CLI flags."""
    parser = argparse.ArgumentParser(
        prog="deepfake-detector",
        description=(
            "Run the Deepfake Face-Swap Detector on a single video file. "
            "Prints a structured verdict (real/fake), aggregate score, and "
            "per-frame statistics."
        ),
    )

    parser.add_argument(
        "video_path",
        type=str,
        help="Path to the video file to analyse.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pth",
        help="Path to the model checkpoint (default: checkpoints/best_model.pth).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["cpu", "cuda", "auto"],
        help="Compute device: 'cpu', 'cuda', or 'auto' (default: auto-detect).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold — scores >= this are labelled FAKE (default: 0.5).",
    )

    return parser


def main() -> None:
    """
    Parse CLI arguments, run the inference pipeline, and print results.

    Exit codes:
        0 — success (result printed)
        1 — user error (bad path, missing checkpoint, etc.)
        2 — runtime / inference error
    """
    _setup_logging()
    logger = logging.getLogger(__name__)

    parser = _build_parser()
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Validate inputs
    # ------------------------------------------------------------------
    video_path = Path(args.video_path)
    if not video_path.exists():
        logger.error("Video file not found: %s", video_path)
        sys.exit(1)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        logger.error(
            "Model checkpoint not found: %s  "
            "(train a model first or pass --checkpoint /path/to/weights.pth)",
            checkpoint_path,
        )
        sys.exit(1)

    config = _load_config(Path(args.config))
    device = _detect_device(args.device)

    # Merge CLI threshold into config so the pipeline sees it
    api_config = config.get("api", {})
    api_config["fake_threshold"] = args.threshold
    if "inference_batch_size" not in api_config:
        api_config["inference_batch_size"] = 32

    logger.info("Device  : %s", device)
    logger.info("Video   : %s", video_path)
    logger.info("Checkpoint: %s", checkpoint_path)
    logger.info("Threshold : %.2f", args.threshold)

    # ------------------------------------------------------------------
    # 2. Build pipeline (imports deferred so --help is instant)
    # ------------------------------------------------------------------
    try:
        from api.pipeline import InferencePipeline  # noqa: WPS433
    except ImportError as exc:
        logger.error("Could not import InferencePipeline: %s", exc)
        sys.exit(2)

    try:
        pipeline = InferencePipeline(
            checkpoint_path=checkpoint_path,
            device=device,
            config=api_config,
        )
    except FileNotFoundError as exc:
        logger.error("Checkpoint loading failed: %s", exc)
        sys.exit(1)
    except RuntimeError as exc:
        logger.error("Model initialisation failed: %s", exc)
        sys.exit(2)

    # ------------------------------------------------------------------
    # 3. Run inference
    # ------------------------------------------------------------------
    try:
        result = pipeline.run(video_path)
    except ValueError as exc:
        logger.error("Video processing error: %s", exc)
        sys.exit(1)
    except RuntimeError as exc:
        logger.error("Inference error: %s", exc)
        sys.exit(2)

    # ------------------------------------------------------------------
    # 4. Print results
    # ------------------------------------------------------------------
    print("\n" + "=" * 50)
    print("  DEEPFAKE DETECTION RESULTS")
    print("=" * 50)

    if result.verdict is None:
        print("  Verdict       : INCONCLUSIVE (no faces detected)")
    else:
        label = result.verdict.upper()
        print(f"  Verdict       : {label}")
        print(f"  Score         : {result.score:.4f}")

    print(f"  Frames scored : {result.frames_scored}")
    print(f"  Frames skipped: {result.frames_skipped_no_face}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
