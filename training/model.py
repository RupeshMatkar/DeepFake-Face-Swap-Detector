"""
Model definitions for the Deepfake Face-Swap Detector.
"""
from pathlib import Path
from typing import Union

import timm
import torch
import torch.nn as nn


class DeepfakeDetector(nn.Module):
    """
    Deepfake detection model wrapping an EfficientNet backbone.
    
    Why EfficientNet-B0? It provides a very strong baseline for image classification
    while remaining lightweight enough for real-time video inference without heavy 
    GPU requirements.
    
    Why BCEWithLogitsLoss? Returning logits instead of applying sigmoid inside the 
    model provides better numerical stability during training.
    """
    def __init__(self, backbone: str = 'tf_efficientnet_b0', pretrained: bool = True):
        super().__init__()
        
        # Load backbone without classification head (num_classes=0 returns features)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        
        # Obtain the feature dimension dynamically
        num_features = self.backbone.num_features
        
        # Custom classification head for binary classification (Real vs Fake)
        self.head = nn.Linear(num_features, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            Logits of shape (B, 1)
        """
        features = self.backbone(x)
        logits = self.head(features)
        return logits


def create_model(backbone: str = 'tf_efficientnet_b0', pretrained: bool = True) -> DeepfakeDetector:
    """Factory function for creating a new model."""
    return DeepfakeDetector(backbone=backbone, pretrained=pretrained)


def load_model(checkpoint_path: Union[str, Path], backbone: str = 'tf_efficientnet_b0', device: str = 'cpu') -> DeepfakeDetector:
    """
    Loads a pre-trained model checkpoint.
    
    Args:
        checkpoint_path: Path to the .pt or .pth state dict.
        backbone: The backbone architecture name used.
        device: Device to map the model to.
        
    Returns:
        Loaded DeepfakeDetector model in eval mode.
    """
    model = create_model(backbone=backbone, pretrained=False)
    
    try:
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    except FileNotFoundError:
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    except RuntimeError as e:
        raise RuntimeError(f"Failed to load state dict: {e}")
        
    model.to(device)
    model.eval()
    return model
