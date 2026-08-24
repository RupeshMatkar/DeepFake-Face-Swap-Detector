import logging
from dataclasses import dataclass
from typing import List, Optional, Union
from pathlib import Path

import torch
import numpy as np
from facenet_pytorch import MTCNN

from training.preprocess import extract_frames, detect_and_align_faces, preprocess_batch
from training.model import load_model

logger = logging.getLogger(__name__)

@dataclass
class FrameResult:
    """Result for a single processed frame."""
    frame_index: int
    score: float
    is_fake: bool

@dataclass
class InferenceResult:
    """Structured results from the inference pipeline."""
    score: Optional[float]
    verdict: Optional[str]
    frames_scored: int
    frames_skipped_no_face: int
    frame_results: List[FrameResult]

class InferencePipeline:
    """Pipeline for running deepfake detection inference on videos."""
    
    def __init__(self, checkpoint_path: Union[str, Path], device: str = 'cpu', config: Optional[dict] = None) -> None:
        """
        Initialize the inference pipeline.
        
        Args:
            checkpoint_path: Path to the trained model checkpoint.
            device: Device to run inference on ('cpu' or 'cuda').
            config: Configuration dictionary containing thresholds and batch sizes.
        """
        self.device = torch.device(device)
        self.config = config or {}
        self.batch_size = self.config.get('inference_batch_size', 32)
        self.threshold = self.config.get('fake_threshold', 0.5)
        
        logger.info(f"Loading model from {checkpoint_path} to {self.device}")
        self.model = load_model(checkpoint_path, self.device)
        self.model.eval()
        
        logger.info("Initializing MTCNN face detector")
        self.mtcnn = MTCNN(keep_all=False, select_largest=True, device=self.device)
        
    def run(self, video_path: Union[str, Path]) -> InferenceResult:
        """
        Run the full inference pipeline on a video.
        
        Args:
            video_path: Path to the video file to analyze.
            
        Returns:
            InferenceResult object with aggregate scores and frame details.
            
        Raises:
            ValueError: If the video cannot be read or no frames are extracted.
            RuntimeError: If model inference fails.
        """
        logger.info(f"Starting inference on {video_path}")
        
        # 1. Extract frames
        frames = extract_frames(str(video_path))
        if not frames:
            raise ValueError(f"No frames could be extracted from {video_path}")
            
        frames_skipped_no_face = 0
        face_crops = []
        valid_frame_indices = []
        
        # 2. Detect faces
        for i, frame in enumerate(frames):
            try:
                face = detect_and_align_faces(frame, self.mtcnn)
                if face is not None:
                    face_crops.append(face)
                    valid_frame_indices.append(i)
                else:
                    frames_skipped_no_face += 1
            except Exception as e:
                logger.warning(f"Face detection failed for frame {i}: {e}")
                frames_skipped_no_face += 1
                
        if not face_crops:
            return InferenceResult(
                score=None,
                verdict=None,
                frames_scored=0,
                frames_skipped_no_face=frames_skipped_no_face,
                frame_results=[]
            )
            
        # 3. Preprocess batch
        try:
            tensor_batch = preprocess_batch(face_crops, device=self.device)
        except Exception as e:
            raise RuntimeError(f"Failed to preprocess batch: {e}")
            
        # 4. Batched inference
        all_probs = []
        num_faces = len(face_crops)
        
        with torch.no_grad():
            for i in range(0, num_faces, self.batch_size):
                batch = tensor_batch[i:i + self.batch_size]
                
                try:
                    logits = self.model(batch)
                    # 5. Apply sigmoid to logits
                    probs = torch.sigmoid(logits).cpu().numpy().flatten()
                    all_probs.extend(probs)
                except Exception as e:
                    raise RuntimeError(f"Model forward pass failed: {e}")
                    
        # Construct frame results
        frame_results = []
        for idx, prob in zip(valid_frame_indices, all_probs):
            frame_results.append(FrameResult(
                frame_index=idx,
                score=float(prob),
                is_fake=bool(prob >= self.threshold)
            ))
            
        # 6. Aggregate: mean of per-frame probabilities
        mean_score = float(np.mean(all_probs))
        
        # 7. Verdict
        verdict = 'fake' if mean_score >= self.threshold else 'real'
        
        # 8. Return results
        return InferenceResult(
            score=mean_score,
            verdict=verdict,
            frames_scored=len(all_probs),
            frames_skipped_no_face=frames_skipped_no_face,
            frame_results=frame_results
        )
