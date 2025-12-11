"""
Evaluation Metrics for SCP-Net
==============================
AUC-ROC, F1-Score, and Semantic Consistency metrics
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


def compute_auc_roc(
    predictions: np.ndarray,
    labels: np.ndarray,
    average: str = "macro",
) -> Tuple[float, Dict[str, float]]:
    """
    Compute AUC-ROC for multi-label classification.
    
    Args:
        predictions: Predicted probabilities (N, num_classes)
        labels: Ground truth labels (N, num_classes)
        average: 'macro', 'micro', or 'weighted'
    
    Returns:
        mean_auc: Average AUC across classes
        per_class_auc: Per-class AUC scores
    """
    if not SKLEARN_AVAILABLE:
        return 0.5, {}
    
    num_classes = predictions.shape[1]
    per_class_auc = {}
    valid_aucs = []
    
    for i in range(num_classes):
        if labels[:, i].sum() > 0 and labels[:, i].sum() < len(labels):
            try:
                auc = roc_auc_score(labels[:, i], predictions[:, i])
                per_class_auc[f"class_{i}"] = auc
                valid_aucs.append(auc)
            except ValueError:
                per_class_auc[f"class_{i}"] = 0.5
        else:
            per_class_auc[f"class_{i}"] = 0.5
    
    mean_auc = np.mean(valid_aucs) if valid_aucs else 0.5
    return mean_auc, per_class_auc


def compute_f1_score(
    predictions: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
    average: str = "macro",
) -> Tuple[float, Dict[str, float]]:
    """
    Compute F1-Score for multi-label classification.
    
    Args:
        predictions: Predicted probabilities (N, num_classes)
        labels: Ground truth labels (N, num_classes)
        threshold: Classification threshold
        average: 'macro', 'micro', or 'weighted'
    
    Returns:
        f1: F1 score
        metrics: Additional metrics (precision, recall)
    """
    if not SKLEARN_AVAILABLE:
        return 0.0, {}
    
    binary_preds = (predictions > threshold).astype(int)
    
    f1 = f1_score(labels, binary_preds, average=average, zero_division=0)
    precision = precision_score(labels, binary_preds, average=average, zero_division=0)
    recall = recall_score(labels, binary_preds, average=average, zero_division=0)
    
    return f1, {'precision': precision, 'recall': recall}


def compute_semantic_consistency(
    prototype_embeddings: torch.Tensor,
    concept_embeddings: torch.Tensor,
    prototype_class_identity: torch.Tensor,
) -> Tuple[float, List[float]]:
    """
    Compute semantic consistency score.
    
    Measures how well visual prototypes align with their
    corresponding text concept embeddings.
    
    Args:
        prototype_embeddings: Projected prototype vectors (num_prototypes, embed_dim)
        concept_embeddings: Text concept vectors (num_classes, embed_dim)
        prototype_class_identity: Class assignment (num_classes, num_prototypes)
    
    Returns:
        mean_similarity: Average cosine similarity
        per_prototype_sim: Per-prototype similarity scores
    """
    import torch.nn.functional as F
    
    # Normalize
    prototype_embeddings = F.normalize(prototype_embeddings, p=2, dim=-1)
    concept_embeddings = F.normalize(concept_embeddings, p=2, dim=-1)
    
    num_prototypes = prototype_embeddings.size(0)
    num_classes = concept_embeddings.size(0)
    
    per_prototype_sim = []
    
    for p_idx in range(num_prototypes):
        # Find class for this prototype
        for c_idx in range(num_classes):
            if prototype_class_identity[c_idx, p_idx] > 0:
                sim = F.cosine_similarity(
                    prototype_embeddings[p_idx].unsqueeze(0),
                    concept_embeddings[c_idx].unsqueeze(0),
                    dim=-1
                ).item()
                per_prototype_sim.append(sim)
                break
    
    mean_similarity = np.mean(per_prototype_sim) if per_prototype_sim else 0.0
    return mean_similarity, per_prototype_sim


def compute_prototype_purity(
    activation_indices: List[int],
    ground_truth_labels: np.ndarray,
    prototype_class: int,
) -> float:
    """
    Compute prototype purity - fraction of activations on correct class.
    
    Args:
        activation_indices: Indices of samples that activate this prototype
        ground_truth_labels: Ground truth labels for all samples
        prototype_class: Class this prototype belongs to
    
    Returns:
        purity: Fraction of correct activations
    """
    if len(activation_indices) == 0:
        return 0.0
    
    correct = sum(
        ground_truth_labels[idx, prototype_class] > 0 
        for idx in activation_indices
    )
    return correct / len(activation_indices)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    concept_embeddings: Optional[torch.Tensor],
    device: torch.device,
    class_names: Optional[List[str]] = None,
) -> Dict[str, any]:
    """
    Comprehensive model evaluation.
    
    Args:
        model: SCP-Net model
        dataloader: Evaluation data loader
        concept_embeddings: Text concept embeddings
        device: Torch device
        class_names: Optional class names for reporting
    
    Returns:
        results: Dictionary of evaluation metrics
    """
    model.eval()
    
    all_predictions = []
    all_labels = []
    all_similarities = []
    
    for batch in dataloader:
        images, labels, _, _ = batch
        images = images.to(device)
        
        outputs = model(images)
        probs = torch.sigmoid(outputs['logits']).cpu().numpy()
        
        all_predictions.append(probs)
        all_labels.append(labels.numpy())
        all_similarities.append(outputs['prototype_similarities'].cpu())
    
    predictions = np.concatenate(all_predictions, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    
    # Compute metrics
    mean_auc, per_class_auc = compute_auc_roc(predictions, labels)
    f1, f1_metrics = compute_f1_score(predictions, labels)
    
    # Semantic consistency
    if concept_embeddings is not None:
        prototype_embeddings = model.get_prototype_projections()
        sem_score, per_proto_sim = compute_semantic_consistency(
            prototype_embeddings,
            concept_embeddings.to(device),
            model.prototype_layer.prototype_class_identity,
        )
    else:
        sem_score = 0.0
        per_proto_sim = []
    
    results = {
        'auc_roc': mean_auc,
        'f1_score': f1,
        'precision': f1_metrics.get('precision', 0.0),
        'recall': f1_metrics.get('recall', 0.0),
        'semantic_consistency': sem_score,
        'per_class_auc': per_class_auc,
        'per_prototype_similarity': per_proto_sim,
        'num_samples': len(labels),
    }
    
    # Print summary
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    print(f"AUC-ROC (macro): {mean_auc:.4f}")
    print(f"F1-Score (macro): {f1:.4f}")
    print(f"Precision: {f1_metrics.get('precision', 0):.4f}")
    print(f"Recall: {f1_metrics.get('recall', 0):.4f}")
    print(f"Semantic Consistency: {sem_score:.4f}")
    print("="*50)
    
    return results
