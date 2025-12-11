"""
SCP-Net Training Script
=======================
Main entry point for training the model
"""

import argparse
import os
import sys

import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from data import create_dataloaders
from models import SCPNet, create_model
from models.text_encoder import TextEncoder, ConceptEmbeddings
from losses import create_loss_fn
from training import SCPNetTrainer
from utils import set_seed, get_device, setup_logger


def main(args):
    """Main training function"""
    
    # Load configuration
    config = get_config()
    
    # Override config with command line args
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.epochs:
        config.training.joint_epochs = args.epochs
    if args.lr:
        config.training.joint_lr = args.lr
    
    print(config)
    
    # Set seed for reproducibility
    set_seed(config.training.seed)
    
    # Get device
    device = get_device(config.training.device)
    print(f"Using device: {device}")
    
    # Create data loaders
    print("\nLoading data...")
    train_loader, val_loader = create_dataloaders(config)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Create model
    print("\nCreating model...")
    model = create_model(config)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create text encoder and concept embeddings
    print("\nLoading text encoder...")
    try:
        text_encoder = TextEncoder(
            model_name=config.model.text_encoder,
            freeze=config.model.freeze_text_encoder,
        )
        text_encoder = text_encoder.to(device)
        
        concept_embeddings = ConceptEmbeddings(
            pathology_descriptions=config.data.pathology_descriptions,
            text_encoder=text_encoder,
            device=device,
        )
        concept_emb_tensor = concept_embeddings.embeddings
        print(f"Concept embeddings shape: {concept_emb_tensor.shape}")
    except Exception as e:
        print(f"Warning: Could not load text encoder: {e}")
        print("Continuing without semantic consistency loss...")
        concept_emb_tensor = None
    
    # Create loss function
    loss_fn = create_loss_fn(config)
    
    # Setup logger
    logger = setup_logger('scpnet', config.paths.log_dir)
    
    # Create trainer
    trainer = SCPNetTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        concept_embeddings=concept_emb_tensor,
        config=config,
        device=device,
        log_dir=config.paths.log_dir,
        checkpoint_dir=config.paths.checkpoint_dir,
    )
    
    # Load checkpoint if resuming
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    print("\nStarting training...")
    results = trainer.train()
    
    print("\nTraining completed!")
    print(f"Best validation loss: {results['best_val_loss']:.4f}")
    print(f"Checkpoints saved to: {config.paths.checkpoint_dir}")
    
    return results


def parse_args():
    parser = argparse.ArgumentParser(description='Train SCP-Net')
    
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of joint training epochs')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')
    parser.add_argument('--resume', type=str, default=None,
                        help='Checkpoint to resume from')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    main(args)
