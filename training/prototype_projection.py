"""
Prototype Projection for SCP-Net
================================
Project abstract prototypes to real image patches
"""

from typing import Optional, Tuple, List, Dict
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def find_nearest_patch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    verbose: bool = True,
    max_batches: Optional[int] = None,
) -> Tuple[torch.Tensor, List[Dict]]:
    """
    Find the nearest training image patch for each prototype.
    OPTIMIZED: Uses fully vectorized GPU operations.
    
    Args:
        model: SCP-Net model
        dataloader: Training data loader
        device: Torch device
        verbose: Show progress bar
        max_batches: Max batches to search (for faster projection)
    
    Returns:
        new_prototypes: Updated prototype vectors
        prototype_info: Info about each prototype's source
    """
    model.eval()
    
    num_prototypes = model.num_prototypes
    prototype_dim = model.prototype_dim
    
    # Storage for best matches
    best_distances = torch.full((num_prototypes,), float('inf'), device=device)
    best_patches = torch.zeros(num_prototypes, prototype_dim, device=device)
    prototype_info = [{'image_idx': -1, 'patch_loc': (0, 0), 'distance': float('inf')} 
                      for _ in range(num_prototypes)]
    
    global_idx = 0
    total_batches = len(dataloader) if max_batches is None else min(max_batches, len(dataloader))
    
    iterator = tqdm(dataloader, desc='Projecting prototypes', total=total_batches) if verbose else dataloader
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(iterator):
            if max_batches and batch_idx >= max_batches:
                break
                
            images = batch[0].to(device)
            batch_size = images.size(0)
            
            # Extract features
            features = model.backbone(images)
            features = model.add_on_layers(features)  # (B, D, H, W)
            
            B, D, H, W = features.shape
            
            # Get current prototypes
            prototypes = model.get_prototypes()  # (num_prototypes, D)
            
            # OPTIMIZED: Reshape features for batch distance computation
            # (B, D, H, W) -> (B, H*W, D)
            features_flat = features.permute(0, 2, 3, 1).reshape(B, H * W, D)
            
            # Compute all distances at once
            # features_flat: (B, H*W, D), prototypes: (P, D)
            # Result: (B, H*W, P)
            distances = torch.cdist(features_flat, prototypes.unsqueeze(0).expand(B, -1, -1))
            
            # Find minimum distance per prototype across all patches in this batch
            # (B, H*W, P) -> (B*H*W, P)
            distances_flat = distances.reshape(-1, num_prototypes)
            
            # Find global minimum for each prototype
            min_dists, min_indices = distances_flat.min(dim=0)  # (P,)
            
            # Update best matches
            improved = min_dists < best_distances
            
            for p in torch.where(improved)[0]:
                p = p.item()
                flat_idx = min_indices[p].item()
                b = flat_idx // (H * W)
                hw = flat_idx % (H * W)
                h = hw // W
                w = hw % W
                
                best_distances[p] = min_dists[p]
                best_patches[p] = features_flat[b, hw]
                prototype_info[p] = {
                    'image_idx': global_idx + b,
                    'patch_loc': (h, w),
                    'distance': min_dists[p].item(),
                    'batch_idx': batch_idx,
                    'in_batch_idx': b,
                }
            
            global_idx += batch_size
            
            # Clear cache periodically
            if batch_idx % 50 == 0:
                torch.cuda.empty_cache()
    
    return best_patches, prototype_info


def project_prototypes(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    verbose: bool = True,
) -> List[Dict]:
    """
    Project prototypes to nearest training patches and update model.
    
    Args:
        model: SCP-Net model (will be modified in-place)
        dataloader: Training data loader
        device: Torch device
        verbose: Show progress
    
    Returns:
        prototype_info: Information about projected prototypes
    """
    print("Starting prototype projection...")
    
    # Find nearest patches
    new_prototypes, prototype_info = find_nearest_patch(
        model, dataloader, device, verbose
    )
    
    # Update model prototypes
    model.set_prototypes(new_prototypes)
    
    # Print summary
    if verbose:
        avg_distance = np.mean([p['distance'] for p in prototype_info])
        print(f"Prototype projection complete!")
        print(f"Average projection distance: {avg_distance:.4f}")
    
    return prototype_info


def visualize_prototype_patches(
    model: nn.Module,
    dataloader: DataLoader,
    prototype_info: List[Dict],
    save_dir: str,
    device: torch.device,
) -> None:
    """
    Save visualizations of prototype source patches.
    
    Args:
        model: SCP-Net model
        dataloader: Data loader
        prototype_info: Prototype projection info
        save_dir: Directory to save visualizations
        device: Torch device
    """
    import os
    from PIL import Image
    import torchvision.transforms as T
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Collect images by batch
    batch_to_images = {}
    for p_idx, info in enumerate(prototype_info):
        batch_idx = info.get('batch_idx', -1)
        if batch_idx >= 0:
            if batch_idx not in batch_to_images:
                batch_to_images[batch_idx] = []
            batch_to_images[batch_idx].append((p_idx, info))
    
    # Get images and save patches
    denorm = T.Compose([
        T.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        )
    ])
    
    for batch_idx, (batch, _) in enumerate(dataloader):
        if batch_idx not in batch_to_images:
            continue
        
        images = batch[0] if isinstance(batch, (list, tuple)) else batch
        
        for p_idx, info in batch_to_images[batch_idx]:
            in_batch_idx = info['in_batch_idx']
            h, w = info['patch_loc']
            
            # Get image
            img = images[in_batch_idx]
            img = denorm(img)
            img = torch.clamp(img, 0, 1)
            
            # Convert to PIL
            img_pil = T.ToPILImage()(img)
            
            # Calculate patch location on original image
            # Assuming 7x7 feature map for 224x224 input
            patch_size = 224 // 7
            x1, y1 = w * patch_size, h * patch_size
            x2, y2 = x1 + patch_size, y1 + patch_size
            
            # Draw rectangle on image
            from PIL import ImageDraw
            draw = ImageDraw.Draw(img_pil)
            draw.rectangle([x1, y1, x2, y2], outline='red', width=3)
            
            # Save
            class_idx = p_idx // model.prototypes_per_class
            proto_in_class = p_idx % model.prototypes_per_class
            save_path = os.path.join(
                save_dir, 
                f'prototype_c{class_idx}_p{proto_in_class}.png'
            )
            img_pil.save(save_path)
    
    print(f"Prototype visualizations saved to {save_dir}")
