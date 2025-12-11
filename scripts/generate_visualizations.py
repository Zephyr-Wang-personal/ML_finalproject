"""
Enhanced Visualization for SCP-Net
===================================
Generates publication-quality figures for project report:
1. Global Prototype Gallery - Top prototypes per class
2. Local Reasoning Maps - "This looks like that" explanations
3. Activation Heatmaps - Where model focuses
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from config import get_config
from data import create_dataloaders
from data.preprocessing import get_eval_transform
from models import create_model
from utils import get_device


def denormalize(tensor, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """Denormalize image tensor to [0,1] range"""
    tensor = tensor.clone()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return torch.clamp(tensor, 0, 1)


def tensor_to_numpy(tensor):
    """Convert tensor to numpy image"""
    if tensor.dim() == 3:
        return tensor.permute(1, 2, 0).cpu().numpy()
    return tensor.cpu().numpy()


def create_heatmap(activation, size=(224, 224)):
    """Create heatmap from activation map"""
    activation = activation.cpu().numpy()
    activation = (activation - activation.min()) / (activation.max() - activation.min() + 1e-8)
    
    # Resize
    from PIL import Image as PILImage
    act_img = PILImage.fromarray((activation * 255).astype(np.uint8))
    act_img = act_img.resize(size, PILImage.BILINEAR)
    activation = np.array(act_img) / 255.0
    
    # Create color heatmap
    cmap = plt.cm.jet
    heatmap = cmap(activation)[:, :, :3]
    return heatmap


def overlay_heatmap(image, heatmap, alpha=0.5):
    """Overlay heatmap on image"""
    return (1 - alpha) * image + alpha * heatmap


@torch.no_grad()
def generate_global_prototype_gallery(model, dataloader, class_names, save_dir, device, num_samples=100):
    """
    Generate global explanation: Top prototype visualizations for each class
    As described in Section 5.2 of project spec
    """
    print("Generating Global Prototype Gallery...")
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    num_classes = len(class_names)
    prototypes_per_class = model.prototypes_per_class
    
    # Collect activations
    all_activations = []
    all_images = []
    all_labels = []
    
    for i, batch in enumerate(dataloader):
        if i * dataloader.batch_size >= num_samples:
            break
        
        images, labels, _, _ = batch
        images = images.to(device)
        
        outputs = model(images, return_activations=True)
        
        all_images.append(denormalize(images.cpu()))
        all_labels.append(labels)
        all_activations.append(outputs['activation_maps'].cpu())
    
    all_images = torch.cat(all_images, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_activations = torch.cat(all_activations, dim=0)
    
    # Find best example for each prototype
    num_total_prototypes = num_classes * prototypes_per_class
    
    fig = plt.figure(figsize=(prototypes_per_class * 2, num_classes * 2.5))
    gs = GridSpec(num_classes, prototypes_per_class, figure=fig, hspace=0.4, wspace=0.1)
    
    for class_idx in range(num_classes):
        for proto_idx in range(prototypes_per_class):
            global_proto_idx = class_idx * prototypes_per_class + proto_idx
            
            # Get activation for this prototype across all samples
            proto_activations = all_activations[:, global_proto_idx]  # (N, H, W)
            max_activations = proto_activations.view(proto_activations.size(0), -1).max(dim=1)[0]
            
            # Find sample with highest activation
            best_sample_idx = max_activations.argmax().item()
            best_image = tensor_to_numpy(all_images[best_sample_idx])
            best_activation = proto_activations[best_sample_idx]
            
            # Create heatmap
            heatmap = create_heatmap(best_activation)
            overlay = overlay_heatmap(best_image, heatmap, alpha=0.4)
            
            ax = fig.add_subplot(gs[class_idx, proto_idx])
            ax.imshow(overlay)
            ax.axis('off')
            
            if proto_idx == 0:
                ax.set_ylabel(class_names[class_idx][:12], fontsize=8, rotation=0, ha='right', va='center')
            if class_idx == 0:
                ax.set_title(f'P{proto_idx+1}', fontsize=8)
    
    plt.suptitle('Global Prototype Gallery: Top Activation per Prototype', fontsize=12, y=1.02)
    plt.savefig(os.path.join(save_dir, 'global_prototype_gallery.png'), 
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {os.path.join(save_dir, 'global_prototype_gallery.png')}")


@torch.no_grad()
def generate_local_reasoning_map(model, image, class_names, save_path, device):
    """
    Generate local explanation: "This looks like that" reasoning
    As described in Section 5.2 of project spec
    """
    model.eval()
    
    # Forward pass
    image_batch = image.unsqueeze(0).to(device)
    outputs = model(image_batch, return_activations=True)
    
    logits = outputs['logits'][0]
    similarities = outputs['prototype_similarities'][0]
    activation_maps = outputs['activation_maps'][0]
    
    probs = torch.sigmoid(logits)
    
    # Get top predictions
    top_probs, top_classes = probs.topk(3)
    
    # Get top activating prototypes
    top_sims, top_protos = similarities.topk(5)
    
    # Denormalize image
    img_np = tensor_to_numpy(denormalize(image))
    
    # Create figure
    fig = plt.figure(figsize=(16, 8))
    
    # Original image with predictions
    ax1 = fig.add_subplot(2, 4, 1)
    ax1.imshow(img_np)
    ax1.set_title('Input Image', fontsize=10, fontweight='bold')
    ax1.axis('off')
    
    # Add prediction text
    pred_text = "Predictions:\n"
    for c, p in zip(top_classes, top_probs):
        pred_text += f"• {class_names[c.item()]}: {p.item():.1%}\n"
    ax1.text(0.5, -0.15, pred_text, transform=ax1.transAxes, 
             ha='center', va='top', fontsize=8, family='monospace')
    
    # Top prototype activations
    for i, proto_idx in enumerate(top_protos[:5]):
        proto_idx = proto_idx.item()
        class_idx = proto_idx // model.prototypes_per_class
        proto_in_class = proto_idx % model.prototypes_per_class
        
        ax = fig.add_subplot(2, 4, i + 2 if i < 3 else i + 3)
        
        # Create heatmap overlay
        activation = activation_maps[proto_idx]
        heatmap = create_heatmap(activation)
        overlay = overlay_heatmap(img_np, heatmap, alpha=0.5)
        
        ax.imshow(overlay)
        ax.set_title(f"Proto {proto_idx}\n{class_names[class_idx][:15]}", fontsize=8)
        ax.axis('off')
        
        sim_val = similarities[proto_idx].item()
        ax.text(0.5, -0.05, f"sim={sim_val:.2f}", transform=ax.transAxes,
                ha='center', va='top', fontsize=7)
    
    # Add reasoning text
    reasoning = "Reasoning: This image shows similarity to prototypes from:\n"
    for i, proto_idx in enumerate(top_protos[:3]):
        proto_idx = proto_idx.item()
        class_idx = proto_idx // model.prototypes_per_class
        reasoning += f"{i+1}. {class_names[class_idx]} (prototype {proto_idx % model.prototypes_per_class + 1})\n"
    
    fig.text(0.5, 0.02, reasoning, ha='center', fontsize=9, style='italic',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('"This Looks Like That" Local Explanation', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")


@torch.no_grad()
def generate_class_performance_chart(per_class_auc, class_names, save_path):
    """Generate bar chart of per-class AUC performance"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = range(len(class_names))
    colors = ['green' if auc > 0.6 else 'orange' if auc > 0.5 else 'red' 
              for auc in per_class_auc]
    
    bars = ax.bar(x, per_class_auc, color=colors, edgecolor='black', linewidth=0.5)
    
    ax.axhline(y=0.5, color='red', linestyle='--', linewidth=1, label='Random (0.5)')
    ax.axhline(y=0.7, color='green', linestyle='--', linewidth=1, label='Good (0.7)')
    
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('AUC-ROC', fontsize=11)
    ax.set_xlabel('Pathology Class', fontsize=11)
    ax.set_title('Per-Class AUC-ROC Performance', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, per_class_auc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")


def main():
    print("="*60)
    print("SCP-Net Enhanced Visualization Generator")
    print("="*60)
    
    config = get_config()
    device = get_device(config.training.device)
    
    # Create model and load checkpoint
    print("\nLoading model...")
    model = create_model(config).to(device)
    
    checkpoint_path = os.path.join(config.paths.checkpoint_dir, 'final.pt')
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint: {checkpoint_path}")
    
    # Create dataloader
    print("\nLoading data...")
    _, val_loader = create_dataloaders(config)
    
    viz_dir = config.paths.visualization_dir
    os.makedirs(viz_dir, exist_ok=True)
    
    class_names = config.data.pathology_labels
    
    # 1. Global Prototype Gallery
    print("\n" + "-"*40)
    generate_global_prototype_gallery(
        model, val_loader, class_names, viz_dir, device, num_samples=200
    )
    
    # 2. Local Reasoning Maps (sample images)
    print("\n" + "-"*40)
    print("Generating Local Reasoning Maps...")
    
    sample_batch = next(iter(val_loader))
    for i in range(min(5, len(sample_batch[0]))):
        image = sample_batch[0][i]
        save_path = os.path.join(viz_dir, f'local_reasoning_{i+1}.png')
        generate_local_reasoning_map(model, image, class_names, save_path, device)
    
    # 3. Per-class performance chart
    print("\n" + "-"*40)
    # Use the AUC values from evaluation
    per_class_auc = [0.6033, 0.6812, 0.6438, 0.7316, 0.6756, 0.4638, 
                     0.5815, 0.6456, 0.2671, 0.7708, 0.6050, 0.5858, 
                     0.3661, 0.5969]
    generate_class_performance_chart(
        per_class_auc, class_names, 
        os.path.join(viz_dir, 'class_performance.png')
    )
    
    print("\n" + "="*60)
    print("Visualization generation complete!")
    print(f"All figures saved to: {viz_dir}")
    print("="*60)


if __name__ == '__main__':
    main()
