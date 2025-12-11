"""
SCP-Net Evaluation Script
=========================
Evaluate trained model and generate reports
"""

import argparse
import os
import sys

import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from data import create_dataloaders
from models import create_model
from models.text_encoder import TextEncoder, ConceptEmbeddings
from evaluation import evaluate_model, generate_prototype_gallery
from utils import get_device


def main(args):
    """Main evaluation function"""
    
    # Load configuration
    config = get_config()
    
    # Get device
    device = get_device(config.training.device)
    print(f"Using device: {device}")
    
    # Create model
    print("\nCreating model...")
    model = create_model(config)
    
    # Load checkpoint
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    else:
        checkpoint_path = os.path.join(config.paths.checkpoint_dir, 'final.pt')
    
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Evaluating with random weights...")
    
    model = model.to(device)
    
    # Create data loaders
    print("\nLoading data...")
    _, val_loader = create_dataloaders(config)
    
    # Load concept embeddings
    try:
        text_encoder = TextEncoder(
            model_name=config.model.text_encoder,
            freeze=True,
        ).to(device)
        
        concept_embeddings = ConceptEmbeddings(
            pathology_descriptions=config.data.pathology_descriptions,
            text_encoder=text_encoder,
            device=device,
        )
        concept_emb_tensor = concept_embeddings.embeddings
    except Exception as e:
        print(f"Warning: Could not load text encoder: {e}")
        concept_emb_tensor = None
    
    # Evaluate
    print("\nEvaluating model...")
    results = evaluate_model(
        model=model,
        dataloader=val_loader,
        concept_embeddings=concept_emb_tensor,
        device=device,
        class_names=config.data.pathology_labels,
    )
    
    # Save results
    results_path = os.path.join(config.paths.log_dir, 'evaluation_results.txt')
    with open(results_path, 'w') as f:
        f.write("SCP-Net Evaluation Results\n")
        f.write("="*50 + "\n\n")
        for key, value in results.items():
            if isinstance(value, (int, float)):
                f.write(f"{key}: {value:.4f}\n")
            elif isinstance(value, dict):
                f.write(f"\n{key}:\n")
                for k, v in value.items():
                    f.write(f"  {k}: {v:.4f}\n")
    
    print(f"\nResults saved to: {results_path}")
    
    # Generate prototype gallery if requested
    if args.visualize:
        print("\nGenerating prototype visualizations...")
        viz_dir = os.path.join(config.paths.visualization_dir, 'prototypes')
        generate_prototype_gallery(
            model=model,
            prototype_info=[],  # Would need to load from projection
            dataloader=val_loader,
            class_names=config.data.pathology_labels,
            save_dir=viz_dir,
            device=device,
        )
    
    return results


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate SCP-Net')
    
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate prototype visualizations')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    main(args)
