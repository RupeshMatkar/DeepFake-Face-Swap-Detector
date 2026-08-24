"""
Evaluation script for the Deepfake Detector.
"""
import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.datasets import DeepfakeDataset
from training.model import load_model

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@torch.no_grad()
def evaluate_model(model: torch.nn.Module, dataloader: DataLoader, device: str) -> Dict[str, Any]:
    """
    Evaluates the model on a dataset.
    
    Args:
        model: DeepfakeDetector model in eval mode.
        dataloader: DataLoader for the evaluation set.
        device: Device to run evaluation on.
        
    Returns:
        Dict with accuracy, auc, predictions (probs), and labels.
    """
    model.eval()
    all_labels = []
    all_preds = []
    
    for images, labels in tqdm(dataloader, desc="Evaluating"):
        images = images.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()
        
        all_labels.extend(labels.numpy())
        all_preds.extend(probs)
        
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    
    preds_binary = (all_preds > 0.5).astype(int)
    accuracy = (preds_binary == all_labels).mean()
    
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(all_labels, all_preds)
    except ImportError:
        auc = 0.0
    except ValueError:
        auc = 0.0
        
    return {
        "accuracy": float(accuracy),
        "auc": float(auc),
        "predictions": all_preds.tolist(),
        "labels": all_labels.tolist()
    }

def plot_confusion_matrix(labels: list, predictions: list, save_path: Path) -> None:
    """
    Generates and saves a confusion matrix plot.
    """
    try:
        from sklearn.metrics import confusion_matrix
        import seaborn as sns
        
        preds_binary = (np.array(predictions) > 0.5).astype(int)
        cm = confusion_matrix(labels, preds_binary)
        
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
    except ImportError as e:
        logger.warning(f"Could not plot confusion matrix (missing dependencies): {e}")

def cross_dataset_eval(model: torch.nn.Module, dataset_path: Path, device: str) -> Dict[str, Any]:
    """
    Evaluates the model on a different dataset with zero fine-tuning.
    """
    logger.info(f"Running cross-dataset evaluation on {dataset_path}")
    if not dataset_path.exists():
        logger.warning(f"Dataset path {dataset_path} does not exist. Skipping.")
        return {}
        
    dataset = DeepfakeDataset(dataset_path)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    
    return evaluate_model(model, dataloader, device)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--test_dir", type=str, required=True, help="Path to in-domain test dataset")
    parser.add_argument("--cross_dir", type=str, help="Path to out-of-domain dataset for cross eval")
    parser.add_argument("--out_dir", type=str, default="checkpoints", help="Directory to save results")
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Loading model from {args.checkpoint}")
    try:
        model = load_model(args.checkpoint, device=device)
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return
        
    logger.info(f"Evaluating on in-domain test set: {args.test_dir}")
    test_dataset = DeepfakeDataset(Path(args.test_dir))
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
    
    in_domain_results = evaluate_model(model, test_loader, device)
    logger.info(f"In-domain -> Acc: {in_domain_results['accuracy']:.4f} | AUC: {in_domain_results['auc']:.4f}")
    
    plot_confusion_matrix(in_domain_results["labels"], in_domain_results["predictions"], out_dir / "in_domain_cm.png")
    
    results_summary = {
        "in_domain": {
            "accuracy": in_domain_results["accuracy"],
            "auc": in_domain_results["auc"]
        }
    }
    
    if args.cross_dir:
        cross_results = cross_dataset_eval(model, Path(args.cross_dir), device)
        if cross_results:
            logger.info(f"Cross-domain -> Acc: {cross_results['accuracy']:.4f} | AUC: {cross_results['auc']:.4f}")
            plot_confusion_matrix(cross_results["labels"], cross_results["predictions"], out_dir / "cross_domain_cm.png")
            results_summary["cross_domain"] = {
                "accuracy": cross_results["accuracy"],
                "auc": cross_results["auc"]
            }
            
    with open(out_dir / "eval_results.json", "w") as f:
        json.dump(results_summary, f, indent=4)
        
    logger.info(f"Results saved to {out_dir}")

if __name__ == "__main__":
    main()
