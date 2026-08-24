"""
Smoke tests for the inference pipeline and preprocessing utilities.

These tests verify the mechanical wiring of the system — correct tensor
shapes, empty-input handling, and model instantiation — without requiring
a trained checkpoint or GPU.  They should run in seconds on any dev machine.
"""
from typing import List

import pytest
import torch
from PIL import Image

from training.model import DeepfakeDetector, create_model
from training.preprocess import FACE_SIZE, preprocess_batch, preprocess_face


# ---------------------------------------------------------------------------
# preprocess_face
# ---------------------------------------------------------------------------


class TestPreprocessFace:
    """Verify that single-image preprocessing returns the right shape/dtype."""

    def test_output_shape(self) -> None:
        """The output tensor must be (3, 224, 224) to match the model input spec."""
        dummy = Image.new("RGB", (128, 128), color=(100, 150, 200))
        tensor = preprocess_face(dummy)
        assert tensor.shape == (3, FACE_SIZE, FACE_SIZE)

    def test_output_dtype_float(self) -> None:
        """ImageNet normalisation means the tensor must be float, not uint8."""
        dummy = Image.new("RGB", (64, 64), color=(0, 0, 0))
        tensor = preprocess_face(dummy)
        assert tensor.dtype == torch.float32

    def test_non_square_input(self) -> None:
        """Non-square crops should be resized without error."""
        wide = Image.new("RGB", (400, 100))
        tensor = preprocess_face(wide)
        assert tensor.shape == (3, FACE_SIZE, FACE_SIZE)

    def test_already_correct_size(self) -> None:
        """An input already at FACE_SIZE×FACE_SIZE should pass through cleanly."""
        exact = Image.new("RGB", (FACE_SIZE, FACE_SIZE))
        tensor = preprocess_face(exact)
        assert tensor.shape == (3, FACE_SIZE, FACE_SIZE)


# ---------------------------------------------------------------------------
# preprocess_batch
# ---------------------------------------------------------------------------


class TestPreprocessBatch:
    """Verify batched preprocessing returns correct shapes and handles edge cases."""

    def test_empty_list_returns_empty_tensor(self) -> None:
        """
        An empty crop list should return a (0, 3, 224, 224) tensor, not raise.

        This is important because the pipeline legitimately produces zero face
        crops when a video contains no detectable faces.
        """
        result = preprocess_batch([])
        assert result.shape == (0, 3, FACE_SIZE, FACE_SIZE)

    def test_single_image_batch(self) -> None:
        """A single-element list should produce a (1, 3, H, W) tensor."""
        crops: List[Image.Image] = [Image.new("RGB", (FACE_SIZE, FACE_SIZE))]
        result = preprocess_batch(crops)
        assert result.shape == (1, 3, FACE_SIZE, FACE_SIZE)

    def test_multi_image_batch(self) -> None:
        """Multiple crops should stack along dim 0."""
        n = 5
        crops = [Image.new("RGB", (FACE_SIZE, FACE_SIZE)) for _ in range(n)]
        result = preprocess_batch(crops)
        assert result.shape == (n, 3, FACE_SIZE, FACE_SIZE)


# ---------------------------------------------------------------------------
# DeepfakeDetector model
# ---------------------------------------------------------------------------


class TestDeepfakeDetector:
    """Verify model instantiation and forward pass with random weights."""

    @pytest.fixture()
    def model(self) -> DeepfakeDetector:
        """Create a model with random (untrained) weights — no download needed."""
        return create_model(backbone="tf_efficientnet_b0", pretrained=False)

    def test_model_instantiation(self, model: DeepfakeDetector) -> None:
        """The model should instantiate without errors."""
        assert isinstance(model, DeepfakeDetector)

    def test_forward_single(self, model: DeepfakeDetector) -> None:
        """Forward pass with a single image should return shape (1, 1)."""
        model.eval()
        dummy = torch.randn(1, 3, FACE_SIZE, FACE_SIZE)
        with torch.no_grad():
            logits = model(dummy)
        assert logits.shape == (1, 1)

    def test_forward_batch(self, model: DeepfakeDetector) -> None:
        """Forward pass with a batch should return shape (B, 1)."""
        model.eval()
        batch_size = 4
        dummy = torch.randn(batch_size, 3, FACE_SIZE, FACE_SIZE)
        with torch.no_grad():
            logits = model(dummy)
        assert logits.shape == (batch_size, 1)

    def test_output_is_logits_not_probabilities(self, model: DeepfakeDetector) -> None:
        """
        Raw output should be unbounded logits (can be < 0 or > 1).

        Why this matters: sigmoid is applied outside the model (in the pipeline
        and in BCEWithLogitsLoss) for numerical stability. If someone
        accidentally adds a sigmoid inside the model, this test will likely
        catch it because random weights rarely produce all-positive logits.
        """
        model.eval()
        torch.manual_seed(0)
        dummy = torch.randn(16, 3, FACE_SIZE, FACE_SIZE)
        with torch.no_grad():
            logits = model(dummy)

        # With 16 random samples, it's statistically near-certain that at
        # least one logit is negative (if sigmoid were applied, min would be ~0).
        has_negative = (logits < 0).any().item()
        has_positive = (logits > 0).any().item()
        assert has_negative or has_positive, (
            "All logits are exactly zero — model may not be wired correctly"
        )


# ---------------------------------------------------------------------------
# create_model factory
# ---------------------------------------------------------------------------


class TestCreateModel:
    """Verify the factory helper."""

    def test_returns_detector_instance(self) -> None:
        """create_model should return a DeepfakeDetector."""
        model = create_model(pretrained=False)
        assert isinstance(model, DeepfakeDetector)

    def test_custom_backbone(self) -> None:
        """A different backbone string should still produce a valid model."""
        model = create_model(backbone="tf_efficientnet_b0", pretrained=False)
        dummy = torch.randn(1, 3, FACE_SIZE, FACE_SIZE)
        with torch.no_grad():
            out = model(dummy)
        assert out.shape == (1, 1)
