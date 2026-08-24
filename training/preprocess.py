"""
Preprocessing single source of truth for training and serving.
Provides frame extraction, face detection, alignment, and tensor preprocessing.
"""
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Union

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from torchvision import transforms

logger = logging.getLogger(__name__)

FACE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MIN_FACE_SIZE = 64

def extract_frames(video_path: Union[str, Path], fps: float = 1.0) -> List[Dict[str, Any]]:
    """
    Extract frames from a video file at a specified FPS using ffmpeg.
    
    Why ffmpeg over cv2.VideoCapture? FFmpeg handles rotation metadata robustly, 
    which is critical for mobile videos where the face might be rotated 90 degrees.
    
    Args:
        video_path: Path to the video file.
        fps: Frames per second to extract.
        
    Returns:
        List of dictionaries containing:
            - 'frame_index' (int): The index of the frame.
            - 'timestamp_sec' (float): The timestamp in seconds.
            - 'image' (np.ndarray): The extracted frame as an RGB numpy array.
    """
    video_path = str(video_path)
    frames = []
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir_path = Path(temp_dir)
        output_pattern = str(temp_dir_path / "frame_%04d.jpg")
        
        # FFmpeg command to extract frames at given fps
        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vf", f"fps={fps}",
            "-vsync", "0",
            "-q:v", "2",
            "-loglevel", "error",
            output_pattern
        ]
        
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg failed for {video_path}: {e.stderr.decode('utf-8', errors='ignore') if e.stderr else 'Unknown error'}")
            return frames
            
        # Read the extracted frames
        frame_files = sorted(temp_dir_path.glob("frame_*.jpg"))
        for i, frame_file in enumerate(frame_files):
            # Read image using cv2, convert BGR to RGB
            img_bgr = cv2.imread(str(frame_file))
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
            timestamp = i / fps
            
            frames.append({
                "frame_index": i,
                "timestamp_sec": timestamp,
                "image": img_rgb
            })
            
    return frames

def detect_and_align_faces(frame: np.ndarray, mtcnn: MTCNN) -> List[Dict[str, Any]]:
    """
    Detects and crops faces from a single RGB frame using MTCNN.
    
    Why MTCNN? It provides simultaneous face detection and facial landmark alignment,
    which provides a tighter and more consistent crop compared to simple Haar cascades.
    Consistent cropping is crucial because deepfake artifacts are localized around 
    facial boundaries.
    
    Args:
        frame: RGB numpy array of the frame.
        mtcnn: Instantiated MTCNN model from facenet_pytorch.
        
    Returns:
        List of dictionaries containing:
            - 'face_crop' (PIL.Image.Image): Cropped face image resized to FACE_SIZE.
            - 'box' (np.ndarray): Bounding box coordinates [x1, y1, x2, y2].
            - 'confidence' (float): Detection confidence score.
        Sorted by bounding box area (largest first).
    """
    try:
        # MTCNN expects PIL Image or numpy array
        boxes, probs = mtcnn.detect(frame)
    except Exception as e:
        logger.error(f"MTCNN detection failed: {e}")
        return []
        
    if boxes is None or probs is None:
        return []
        
    faces_info = []
    pil_frame = Image.fromarray(frame)
    
    for box, prob in zip(boxes, probs):
        if prob is None or box is None:
            continue
            
        x1, y1, x2, y2 = [int(b) for b in box]
        width = x2 - x1
        height = y2 - y1
        
        # Filter out extremely small faces to avoid upsampling noise
        if width < MIN_FACE_SIZE or height < MIN_FACE_SIZE:
            continue
            
        # Ensure coordinates are within image bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(pil_frame.width, x2)
        y2 = min(pil_frame.height, y2)
        
        if x2 <= x1 or y2 <= y1:
            continue
            
        # Crop and resize
        face_crop = pil_frame.crop((x1, y1, x2, y2))
        face_crop = face_crop.resize((FACE_SIZE, FACE_SIZE), Image.Resampling.BILINEAR)
        
        faces_info.append({
            "face_crop": face_crop,
            "box": np.array([x1, y1, x2, y2]),
            "confidence": float(prob)
        })
        
    # Sort faces by area (largest first), which is usually the main subject
    faces_info.sort(key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]), reverse=True)
    
    return faces_info

def preprocess_face(face_crop: Image.Image) -> torch.Tensor:
    """
    Converts a single PIL Image face crop into a model-ready normalized tensor.
    
    Why ImageNet stats? We use a pre-trained EfficientNet backbone which expects 
    inputs normalized with ImageNet mean and std dev.
    
    Args:
        face_crop: PIL Image of the cropped face (HxWxC).
        
    Returns:
        torch.Tensor of shape (3, FACE_SIZE, FACE_SIZE).
    """
    transform = transforms.Compose([
        transforms.Resize((FACE_SIZE, FACE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    return transform(face_crop)

def preprocess_batch(face_crops: List[Image.Image]) -> torch.Tensor:
    """
    Converts a batch of face crops into a single batched tensor.
    
    Args:
        face_crops: List of PIL Images of cropped faces.
        
    Returns:
        torch.Tensor of shape (B, 3, FACE_SIZE, FACE_SIZE).
    """
    if not face_crops:
        return torch.empty((0, 3, FACE_SIZE, FACE_SIZE))
        
    tensors = [preprocess_face(crop) for crop in face_crops]
    return torch.stack(tensors)
