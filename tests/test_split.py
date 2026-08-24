"""
Tests for video-ID-based data splitting.

These tests enforce the **#1 hard rule** from .cursorrules:
    "Split by video ID / identity before extracting frames, never split by
     frame."

A failure here means the entire evaluation pipeline is compromised — frames
from the same video would leak across train / val / test and silently inflate
accuracy.
"""
import math
from pathlib import Path
from typing import Dict, List, Set

import pytest

from training.datasets import VideoIDSplitter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_dummy_videos(tmp_path: Path, video_ids: List[str]) -> Path:
    """
    Create empty .mp4 files inside *tmp_path* so VideoIDSplitter can glob them.

    Each video ID gets a single file; the files are 0 bytes because the
    splitter only cares about filenames, not content.
    """
    for vid_id in video_ids:
        (tmp_path / f"{vid_id}.mp4").touch()
    return tmp_path


def _extract_ids(paths: List[Path]) -> Set[str]:
    """Return a set of video IDs (stems) from a list of paths."""
    return {p.stem for p in paths}


# ---------------------------------------------------------------------------
# Core invariant: zero overlap between any two splits
# ---------------------------------------------------------------------------


class TestVideoIDSplitterNoOverlap:
    """Every split must contain a completely disjoint set of video IDs."""

    @pytest.fixture()
    def sample_splits(self, tmp_path: Path) -> Dict[str, List[Path]]:
        """Create 20 dummy videos and split them."""
        ids = [f"video_{i:03d}" for i in range(20)]
        dataset_dir = _create_dummy_videos(tmp_path, ids)
        splitter = VideoIDSplitter(dataset_dir=dataset_dir, seed=42)
        return splitter.split()

    def test_train_val_no_overlap(self, sample_splits: Dict[str, List[Path]]) -> None:
        """Train and val must share zero video IDs."""
        train_ids = _extract_ids(sample_splits["train"])
        val_ids = _extract_ids(sample_splits["val"])
        overlap = train_ids & val_ids
        assert overlap == set(), f"Train/val overlap: {overlap}"

    def test_train_test_no_overlap(self, sample_splits: Dict[str, List[Path]]) -> None:
        """Train and test must share zero video IDs."""
        train_ids = _extract_ids(sample_splits["train"])
        test_ids = _extract_ids(sample_splits["test"])
        overlap = train_ids & test_ids
        assert overlap == set(), f"Train/test overlap: {overlap}"

    def test_val_test_no_overlap(self, sample_splits: Dict[str, List[Path]]) -> None:
        """Val and test must share zero video IDs."""
        val_ids = _extract_ids(sample_splits["val"])
        test_ids = _extract_ids(sample_splits["test"])
        overlap = val_ids & test_ids
        assert overlap == set(), f"Val/test overlap: {overlap}"


# ---------------------------------------------------------------------------
# Every video appears in exactly one split
# ---------------------------------------------------------------------------


class TestVideoIDSplitterCoverage:
    """All input videos must end up in exactly one split, none dropped."""

    def test_all_videos_assigned(self, tmp_path: Path) -> None:
        """The union of all splits equals the full set of input video IDs."""
        ids = [f"vid_{i}" for i in range(30)]
        dataset_dir = _create_dummy_videos(tmp_path, ids)
        splitter = VideoIDSplitter(dataset_dir=dataset_dir, seed=99)
        splits = splitter.split()

        assigned = (
            _extract_ids(splits["train"])
            | _extract_ids(splits["val"])
            | _extract_ids(splits["test"])
        )
        assert assigned == set(ids), (
            f"Missing IDs: {set(ids) - assigned}; Extra IDs: {assigned - set(ids)}"
        )

    def test_no_duplicates_within_splits(self, tmp_path: Path) -> None:
        """No video ID should appear more than once across all splits combined."""
        ids = [f"clip_{i}" for i in range(25)]
        dataset_dir = _create_dummy_videos(tmp_path, ids)
        splitter = VideoIDSplitter(dataset_dir=dataset_dir, seed=7)
        splits = splitter.split()

        all_stems = [p.stem for split in splits.values() for p in split]
        assert len(all_stems) == len(set(all_stems)), "Duplicate video ID in splits"


# ---------------------------------------------------------------------------
# Split ratios are approximately 70 / 15 / 15
# ---------------------------------------------------------------------------


class TestVideoIDSplitterRatios:
    """Split sizes should be within a reasonable tolerance of the target ratios."""

    @pytest.mark.parametrize("n_videos", [20, 50, 100])
    def test_ratio_approximation(self, tmp_path: Path, n_videos: int) -> None:
        """
        With enough videos, the split sizes should be close to 70/15/15.

        We allow ±10 percentage-point tolerance because integer rounding on
        small datasets can shift things significantly — that's fine, the
        important thing is that we're in the right ballpark.
        """
        ids = [f"v{i}" for i in range(n_videos)]
        dataset_dir = _create_dummy_videos(tmp_path, ids)
        splitter = VideoIDSplitter(dataset_dir=dataset_dir, seed=42)
        splits = splitter.split()

        n_train = len(splits["train"])
        n_val = len(splits["val"])
        n_test = len(splits["test"])
        total = n_train + n_val + n_test

        assert total == n_videos, f"Total mismatch: {total} != {n_videos}"

        train_ratio = n_train / total
        val_ratio = n_val / total
        test_ratio = n_test / total

        tolerance = 0.10
        assert math.isclose(train_ratio, 0.70, abs_tol=tolerance), (
            f"Train ratio {train_ratio:.2f} not close to 0.70"
        )
        assert math.isclose(val_ratio, 0.15, abs_tol=tolerance), (
            f"Val ratio {val_ratio:.2f} not close to 0.15"
        )
        assert math.isclose(test_ratio, 0.15, abs_tol=tolerance), (
            f"Test ratio {test_ratio:.2f} not close to 0.15"
        )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestVideoIDSplitterEdgeCases:
    """Splitter should handle degenerate inputs without crashing."""

    def test_empty_directory(self, tmp_path: Path) -> None:
        """An empty directory should produce empty splits, not an exception."""
        splitter = VideoIDSplitter(dataset_dir=tmp_path, seed=42)
        splits = splitter.split()
        assert splits["train"] == []
        assert splits["val"] == []
        assert splits["test"] == []

    def test_single_video(self, tmp_path: Path) -> None:
        """A single video should land in exactly one split."""
        _create_dummy_videos(tmp_path, ["only_video"])
        splitter = VideoIDSplitter(dataset_dir=tmp_path, seed=42)
        splits = splitter.split()

        total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
        assert total == 1

    def test_deterministic_with_same_seed(self, tmp_path: Path) -> None:
        """Same seed + same data should produce identical splits."""
        ids = [f"det_{i}" for i in range(15)]
        dataset_dir = _create_dummy_videos(tmp_path, ids)

        splits_a = VideoIDSplitter(dataset_dir=dataset_dir, seed=123).split()
        splits_b = VideoIDSplitter(dataset_dir=dataset_dir, seed=123).split()

        for key in ("train", "val", "test"):
            assert _extract_ids(splits_a[key]) == _extract_ids(splits_b[key])
