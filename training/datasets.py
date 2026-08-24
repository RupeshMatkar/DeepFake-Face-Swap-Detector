"""
Dataset definitions and data preparation orchestration.
"""
import logging
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from facenet_pytorch import MTCNN
from PIL import Image
from torch.utils.data import Dataset

from training.preprocess import detect_and_align_faces, extract_frames, preprocess_face

logger = logging.getLogger(__name__)

class VideoIDSplitter:
    """
    Splits video files into train/val/test splits based on video IDs,
    ensuring no overlap of the same video identity across splits.
    
    Why video ID splitting? If we split by frame, frames from the same video 
    would end up in train and val, causing data leakage and artificially inflated 
    validation metrics.
    """
    def __init__(self, dataset_dir: Path, seed: int = 42):
        self.dataset_dir = dataset_dir
        self.seed = seed
        self.train_ratio = 0.7
        self.val_ratio = 0.15
        self.test_ratio = 0.15
        self.splits: Dict[str, List[Path]] = {}
        
    def _extract_video_id(self, filepath: Path) -> str:
        """Extracts the underlying identity/video ID from the filename."""
        # Simple fallback: use stem. Customize for specific dataset formats if needed.
        return filepath.stem
        
    def split(self) -> Dict[str, List[Path]]:
        """Returns a dictionary with 'train', 'val', 'test' lists of Paths."""
        video_files = list(self.dataset_dir.rglob("*.mp4"))
        
        # Group by ID
        videos_by_id: Dict[str, List[Path]] = {}
        for vf in video_files:
            vid_id = self._extract_video_id(vf)
            if vid_id not in videos_by_id:
                videos_by_id[vid_id] = []
            videos_by_id[vid_id].append(vf)
            
        unique_ids = list(videos_by_id.keys())
        random.seed(self.seed)
        random.shuffle(unique_ids)
        
        n = len(unique_ids)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)
        
        train_ids = set(unique_ids[:n_train])
        val_ids = set(unique_ids[n_train:n_train+n_val])
        
        splits = {"train": [], "val": [], "test": []}
        
        for vid_id, files in videos_by_id.items():
            if vid_id in train_ids:
                splits["train"].extend(files)
            elif vid_id in val_ids:
                splits["val"].extend(files)
            else:
                splits["test"].extend(files)
                
        self.splits = splits
        self.verify_no_overlap()
        return splits
        
    def verify_no_overlap(self) -> None:
        """Raises AssertionError if a video ID is shared between splits."""
        if not self.splits:
            return
            
        train_ids = {self._extract_video_id(p) for p in self.splits["train"]}
        val_ids = {self._extract_video_id(p) for p in self.splits["val"]}
        test_ids = {self._extract_video_id(p) for p in self.splits["test"]}
        
        if train_ids.intersection(val_ids):
            raise AssertionError("Overlap found between train and val splits!")
        if train_ids.intersection(test_ids):
            raise AssertionError("Overlap found between train and test splits!")
        if val_ids.intersection(test_ids):
            raise AssertionError("Overlap found between val and test splits!")

class DeepfakeDataset(Dataset):
    """
    Dataset for loading pre-extracted face crop images.
    """
    def __init__(self, data_dir: Path):
        """
        Args:
            data_dir: Directory containing 'real' and 'fake' subdirectories 
                      with extracted face images.
        """
        self.data_dir = data_dir
        self.samples: List[Tuple[Path, int]] = []
        
        # Label 0: real, Label 1: fake
        real_dir = data_dir / "real"
        fake_dir = data_dir / "fake"
        
        if real_dir.exists():
            for img_path in real_dir.glob("*.jpg"):
                self.samples.append((img_path, 0))
                
        if fake_dir.exists():
            for img_path in fake_dir.glob("*.jpg"):
                self.samples.append((img_path, 1))
                
    def __len__(self) -> int:
        return len(self.samples)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert("RGB")
            tensor = preprocess_face(image)
        except Exception as e:
            logger.warning(f"Error loading {img_path}: {e}")
            tensor = torch.zeros((3, 224, 224))
            
        return tensor, label

def prepare_dataset(raw_dir: Path, processed_dir: Path, split: Dict[str, List[Path]], mtcnn: MTCNN, fps: float = 1.0) -> None:
    """
    Orchestrates extraction of frames and face crops, saving them to a structured directory.
    
    Args:
        raw_dir: Path to raw video directory.
        processed_dir: Path to save processed images.
        split: Dictionary mapping split names (e.g., 'train') to lists of video Paths.
        mtcnn: MTCNN face detector.
        fps: Frames per second to extract.
    """
    for split_name, videos in split.items():
        split_dir = processed_dir / split_name
        real_dir = split_dir / "real"
        fake_dir = split_dir / "fake"
        
        real_dir.mkdir(parents=True, exist_ok=True)
        fake_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Processing split {split_name} ({len(videos)} videos)")
        
        for i, video_path in enumerate(videos):
            if i % 10 == 0:
                logger.info(f"Progress: {i}/{len(videos)} videos in {split_name}")
                
            label_str = "fake" if "fake" in str(video_path).lower() else "real"
            out_dir = fake_dir if label_str == "fake" else real_dir
            
            frames = extract_frames(video_path, fps=fps)
            
            for frame_info in frames:
                frame_idx = frame_info["frame_index"]
                faces = detect_and_align_faces(frame_info["image"], mtcnn)
                
                for face_idx, face_info in enumerate(faces):
                    face_crop = face_info["face_crop"]
                    out_path = out_dir / f"{video_path.stem}_frame{frame_idx}_face{face_idx}.jpg"
                    face_crop.save(out_path)
