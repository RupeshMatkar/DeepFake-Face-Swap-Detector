"""
Main training script for the Deepfake Detector.
"""
import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.datasets import DeepfakeDataset
from training.model import create_model

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_config(config_path: str) -> Dict[str, Any]:
    """Loads YAML configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def train_epoch(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, 
                optimizer: optim.Optimizer, device: str) -> float:
    """Runs one epoch of training."""
    model.train()
    total_loss = 0.0
    
    for batch_idx, (images, labels) in enumerate(tqdm(dataloader, desc="Training")):
        images = images.to(device)
        labels = labels.to(device).float().unsqueeze(1)
        
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(dataloader)

@torch.no_grad()
def validate_epoch(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, device: str) -> Dict[str, float]:
    """Runs validation and computes metrics."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    all_labels = []
    all_preds = []
    
    for images, labels in tqdm(dataloader, desc="Validation"):
        images = images.to(device)
        labels = labels.to(device).float().unsqueeze(1)
        
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item()
        
        preds = torch.sigmoid(logits) > 0.5
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(torch.sigmoid(logits).cpu().numpy())
        
    accuracy = correct / total
    
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(all_labels, all_preds)
    except ImportError:
        logger.warning("sklearn not found, skipping AUC computation")
        auc = 0.0
    except ValueError as e:
        logger.warning(f"Could not compute AUC: {e}")
        auc = 0.0
        
    return {
        "val_loss": total_loss / len(dataloader),
        "val_acc": accuracy,
        "val_auc": auc
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Train Deepfake Detector")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()
    
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        return
        
    config = load_config(args.config)
    
    data_dir = Path(config.get("data_dir", "data/processed"))
    checkpoints_dir = Path(config.get("checkpoints_dir", "checkpoints"))
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    
    batch_size = config.get("batch_size", 32)
    epochs = config.get("epochs", 10)
    lr = config.get("learning_rate", 1e-4)
    backbone = config.get("backbone", "tf_efficientnet_b0")
    num_workers = config.get("num_workers", 4)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    train_dataset = DeepfakeDataset(data_dir / "train")
    val_dataset = DeepfakeDataset(data_dir / "val")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    model = create_model(backbone=backbone, pretrained=True).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_auc": []}
    best_auc = 0.0
    
    for epoch in range(epochs):
        logger.info(f"Epoch {epoch+1}/{epochs}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate_epoch(model, val_loader, criterion, device)
        
        scheduler.step()
        
        val_loss = val_metrics["val_loss"]
        val_acc = val_metrics["val_acc"]
        val_auc = val_metrics["val_auc"]
        
        logger.info(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val AUC: {val_auc:.4f}")
        
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)
        
        if val_auc > best_auc:
            best_auc = val_auc
            checkpoint_path = checkpoints_dir / "best_model.pth"
            torch.save(model.state_dict(), checkpoint_path)
            logger.info(f"Saved new best model to {checkpoint_path} (AUC: {best_auc:.4f})")
            
    with open(checkpoints_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=4)

if __name__ == "__main__":
    main()
