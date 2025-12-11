"""
Visualization for SCP-Net
=========================
Prototype activation maps and interpretable explanations
"""

from typing import Optional, List, Dict, Tuple
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T


def generate_activation_map(
    activation: torch.Tensor,
    image_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """
    Generate heatmap from prototype activation.
    
    Args:
        activation: Activation map (H, W)
        image_size: Target image size
    
    Returns:
        heatmap: RGB heatmap array
    """
    # Normalize activation
    activation = activation.cpu().numpy()
    activation = (activation - activation.min()) / (activation.max() - activation.min() + 1e-8)
    
    # Resize to image size
    from PIL import Image
    act_pil = Image.fromarray((activation * 255).astype(np.uint8))
    act_pil = act_pil.resize(image_size, Image.BILINEAR)
    activation = np.array(act_pil) / 255.0
    
    # Apply colormap (jet-like)
    heatmap = np.zeros((*image_size, 3), dtype=np.float32)
    heatmap[:, :, 0] = np.clip(1.5 - np.abs(activation - 0.75) * 4, 0, 1)  # Red
    heatmap[:, :, 1] = np.clip(1.5 - np.abs(activation - 0.5) * 4, 0, 1)   # Green
    heatmap[:, :, 2] = np.clip(1.5 - np.abs(activation - 0.25) * 4, 0, 1)  # Blue
    
    return heatmap


def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Overlay heatmap on image.
    
    Args:
        image: Original image (H, W, 3) normalized to [0, 1]
        heatmap: Heatmap (H, W, 3) normalized to [0, 1]
        alpha: Blending factor
    
    Returns:
        blended: Blended image
    """
    return (1 - alpha) * image + alpha * heatmap


def denormalize_image(
    image: torch.Tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Denormalize image tensor to [0, 1] numpy array"""
    image = image.cpu().clone()
    for t, m, s in zip(image, mean, std):
        t.mul_(s).add_(m)
    image = torch.clamp(image, 0, 1)
    return image.permute(1, 2, 0).numpy()


@torch.no_grad()
def visualize_prediction(
    model: nn.Module,
    image: torch.Tensor,
    class_names: List[str],
    device: torch.device,
    top_k: int = 3,
    save_path: Optional[str] = None,
) -> Dict:
    """
    Generate interpretable visualization for a single image.
    
    Creates "This Looks Like That" style explanation showing
    which prototypes activated and why.
    
    Args:
        model: SCP-Net model
        image: Input image tensor (3, H, W)
        class_names: List of class names
        device: Torch device
        top_k: Number of top predictions to show
        save_path: Optional path to save visualization
    
    Returns:
        result: Dictionary with predictions and visualizations
    """
    model.eval()
    
    # Add batch dimension
    image_batch = image.unsqueeze(0).to(device)
    
    # Forward pass
    outputs = model(image_batch, return_activations=True)
    logits = outputs['logits'][0]
    similarities = outputs['prototype_similarities'][0]
    activation_maps = outputs['activation_maps'][0]  # (num_prototypes, H, W)
    
    # Get predictions
    probs = torch.sigmoid(logits)
    top_probs, top_classes = probs.topk(top_k)
    
    # Denormalize image
    img_np = denormalize_image(image)
    
    # Find top activating prototypes
    top_proto_indices = similarities.topk(top_k)[1]
    
    visualizations = []
    
    for i, proto_idx in enumerate(top_proto_indices):
        proto_idx = proto_idx.item()
        class_idx = proto_idx // model.prototypes_per_class
        proto_in_class = proto_idx % model.prototypes_per_class
        
        # Generate heatmap
        activation = activation_maps[proto_idx]
        heatmap = generate_activation_map(activation, image.shape[1:])
        overlay = overlay_heatmap(img_np, heatmap, alpha=0.4)
        
        visualizations.append({
            'prototype_idx': proto_idx,
            'class_idx': class_idx,
            'class_name': class_names[class_idx] if class_idx < len(class_names) else f"Class_{class_idx}",
            'prototype_in_class': proto_in_class,
            'similarity': similarities[proto_idx].item(),
            'heatmap': heatmap,
            'overlay': overlay,
        })
    
    result = {
        'predictions': [(class_names[c.item()], p.item()) 
                        for c, p in zip(top_classes, top_probs)],
        'visualizations': visualizations,
        'original_image': img_np,
    }
    
    # Save if path provided
    if save_path:
        save_visualization(result, save_path)
    
    return result


def save_visualization(result: Dict, save_path: str) -> None:
    """Save visualization to file"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    num_viz = len(result['visualizations'])
    fig, axes = plt.subplots(1, num_viz + 1, figsize=(4 * (num_viz + 1), 4))
    
    if num_viz == 0:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    # Original image
    axes[0].imshow(result['original_image'])
    axes[0].set_title('Input Image')
    axes[0].axis('off')
    
    # Add predictions
    pred_text = '\n'.join([f'{name}: {prob:.2%}' for name, prob in result['predictions'][:3]])
    axes[0].text(0.5, -0.15, pred_text, transform=axes[0].transAxes,
                 ha='center', va='top', fontsize=8)
    
    # Prototype visualizations
    for i, viz in enumerate(result['visualizations']):
        axes[i + 1].imshow(viz['overlay'])
        axes[i + 1].set_title(f"Proto {viz['prototype_idx']}\n{viz['class_name']}")
        axes[i + 1].axis('off')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def generate_prototype_gallery(
    model: nn.Module,
    prototype_info: List[Dict],
    dataloader,
    class_names: List[str],
    save_dir: str,
    device: torch.device,
) -> None:
    """
    Generate gallery of all prototypes grouped by class.
    
    Args:
        model: SCP-Net model
        prototype_info: Prototype projection info
        dataloader: Data loader to get source images
        class_names: Class names
        save_dir: Directory to save gallery
        device: Torch device
    """
    os.makedirs(save_dir, exist_ok=True)
    
    num_classes = model.num_classes
    prototypes_per_class = model.prototypes_per_class
    
    # Create summary text
    summary_lines = ["# Prototype Gallery\n"]
    
    for class_idx in range(num_classes):
        class_name = class_names[class_idx] if class_idx < len(class_names) else f"Class_{class_idx}"
        summary_lines.append(f"\n## {class_name}\n")
        
        for proto_idx in range(prototypes_per_class):
            global_idx = class_idx * prototypes_per_class + proto_idx
            info = prototype_info[global_idx] if global_idx < len(prototype_info) else {}
            
            summary_lines.append(f"- Prototype {proto_idx}: ")
            distance = info.get('distance', 'N/A')
            distance_str = f"{distance:.4f}" if isinstance(distance, (int, float)) else str(distance)
            summary_lines.append(f"  Distance: {distance_str}")
            summary_lines.append(f"  Source image: {info.get('image_idx', 'N/A')}\n")
    
    # Save summary
    with open(os.path.join(save_dir, 'prototype_summary.md'), 'w') as f:
        f.write('\n'.join(summary_lines))
    
    print(f"Prototype gallery saved to {save_dir}")


def create_explanation_text(
    predictions: List[Tuple[str, float]],
    top_prototypes: List[Dict],
) -> str:
    """
    Generate natural language explanation for prediction.
    
    Args:
        predictions: List of (class_name, probability) tuples
        top_prototypes: Top activating prototypes info
    
    Returns:
        explanation: Human-readable explanation text
    """
    if not predictions:
        return "No prediction available."
    
    top_pred, top_prob = predictions[0]
    
    explanation = f"Diagnosis: {top_pred} (confidence: {top_prob:.1%})\n\n"
    explanation += "Reasoning:\n"
    
    for i, proto in enumerate(top_prototypes[:3], 1):
        explanation += f"{i}. The image shows similarity to prototype {proto['prototype_idx']} "
        explanation += f"(class: {proto['class_name']}, similarity: {proto['similarity']:.2f})\n"
    
    return explanation
