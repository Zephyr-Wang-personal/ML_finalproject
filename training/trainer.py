"""
Four-Stage Trainer for SCP-Net
==============================
Implements the multi-stage training strategy
"""

from typing import Optional, Tuple, Dict, List
import os
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .prototype_projection import project_prototypes


class SCPNetTrainer:
    """
    Four-stage trainer for SCP-Net.
    
    Training Stages:
    1. Warm-up: Train only add-on layers, freeze backbone and prototypes
    2. Joint Training: Train all layers with semantic consistency loss
    3. Prototype Projection: Project prototypes to real image patches
    4. Convex Optimization: Fine-tune only the classifier layer
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        loss_fn: nn.Module,
        concept_embeddings: Optional[torch.Tensor],
        config,
        device: torch.device,
        log_dir: str,
        checkpoint_dir: str,
    ):
        """
        Args:
            model: SCP-Net model
            train_loader: Training data loader
            val_loader: Validation data loader
            loss_fn: Total loss function
            concept_embeddings: Text concept embeddings for semantic loss
            config: Training configuration
            device: Torch device
            log_dir: Directory for logs
            checkpoint_dir: Directory for checkpoints
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.concept_embeddings = concept_embeddings
        if concept_embeddings is not None:
            self.concept_embeddings = concept_embeddings.to(device)
        self.config = config
        self.device = device
        self.log_dir = log_dir
        self.checkpoint_dir = checkpoint_dir
        
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.history = {'train_loss': [], 'val_loss': [], 'val_auc': []}
    
    def _create_optimizer(self, stage: str) -> optim.Optimizer:
        """Create optimizer for specific training stage"""
        param_groups = self.model.get_trainable_params(stage)
        return optim.Adam(
            param_groups,
            betas=self.config.training.betas,
            weight_decay=self.config.training.weight_decay,
        )
    
    def _create_scheduler(self, optimizer: optim.Optimizer) -> optim.lr_scheduler._LRScheduler:
        """Create learning rate scheduler"""
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=self.config.training.step_size,
            gamma=self.config.training.gamma,
        )
    
    def train_epoch(
        self,
        optimizer: optim.Optimizer,
        stage: str,
        include_semantic: bool = True,
    ) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0.0
        loss_components = {'ce': 0., 'cluster': 0., 'separation': 0., 'semantic': 0.}
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f'{stage} Epoch {self.current_epoch}')
        
        for batch in pbar:
            images, labels, texts, _ = batch
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            
            # Compute loss
            loss, loss_dict = self.loss_fn(
                outputs, labels, self.model,
                concept_embeddings=self.concept_embeddings,
                include_semantic=include_semantic,
            )
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Accumulate losses
            total_loss += loss_dict['total']
            for key in loss_components:
                if key in loss_dict:
                    loss_components[key] += loss_dict[key]
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': loss_dict['total']})
        
        # Average losses
        avg_loss = total_loss / num_batches
        for key in loss_components:
            loss_components[key] /= num_batches
        
        return {'total': avg_loss, **loss_components}
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate model"""
        self.model.eval()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        num_batches = 0
        
        for batch in self.val_loader:
            images, labels, texts, _ = batch
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            outputs = self.model(images)
            
            loss, _ = self.loss_fn(
                outputs, labels, self.model,
                concept_embeddings=self.concept_embeddings,
                include_semantic=True,
            )
            
            total_loss += loss.item()
            all_preds.append(torch.sigmoid(outputs['logits']).cpu())
            all_labels.append(labels.cpu())
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        # Compute metrics
        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        
        # Simple accuracy (threshold 0.5)
        predictions = (all_preds > 0.5).float()
        accuracy = (predictions == all_labels).float().mean().item()
        
        return {'loss': avg_loss, 'accuracy': accuracy}
    
    def stage_warmup(self) -> None:
        """Stage 1: Warm-up training"""
        print("\n" + "="*50)
        print("Stage 1: WARM-UP")
        print("Training only add-on layers")
        print("="*50)
        
        # Freeze backbone and prototypes
        self.model.freeze_backbone()
        self.model.freeze_prototypes()
        
        optimizer = self._create_optimizer('warmup')
        scheduler = self._create_scheduler(optimizer)
        
        for epoch in range(self.config.training.warmup_epochs):
            self.current_epoch = epoch
            train_metrics = self.train_epoch(optimizer, 'Warmup', include_semantic=False)
            val_metrics = self.validate()
            scheduler.step()
            
            print(f"Epoch {epoch}: Train Loss={train_metrics['total']:.4f}, "
                  f"Val Loss={val_metrics['loss']:.4f}, Val Acc={val_metrics['accuracy']:.4f}")
            
            self.history['train_loss'].append(train_metrics['total'])
            self.history['val_loss'].append(val_metrics['loss'])
    
    def stage_joint_training(self) -> None:
        """Stage 2: Joint training with semantic consistency"""
        print("\n" + "="*50)
        print("Stage 2: JOINT TRAINING")
        print("Training all layers with semantic consistency loss")
        print("="*50)
        
        # Unfreeze all
        self.model.unfreeze_backbone()
        self.model.unfreeze_prototypes()
        
        optimizer = self._create_optimizer('joint')
        scheduler = self._create_scheduler(optimizer)
        
        for epoch in range(self.config.training.joint_epochs):
            self.current_epoch = epoch
            train_metrics = self.train_epoch(optimizer, 'Joint', include_semantic=True)
            val_metrics = self.validate()
            scheduler.step()
            
            print(f"Epoch {epoch}: Train Loss={train_metrics['total']:.4f}, "
                  f"CE={train_metrics['ce']:.4f}, Sem={train_metrics['semantic']:.4f}, "
                  f"Val Loss={val_metrics['loss']:.4f}")
            
            # Save best model
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.save_checkpoint('best_joint.pt')
            
            self.history['train_loss'].append(train_metrics['total'])
            self.history['val_loss'].append(val_metrics['loss'])
    
    def stage_prototype_projection(self, max_batches: Optional[int] = 100) -> List[Dict]:
        """
        Stage 3: Project prototypes to real image patches
        
        Args:
            max_batches: Maximum batches to search (limits time, None = all)
        """
        print("\n" + "="*50)
        print("Stage 3: PROTOTYPE PROJECTION")
        print(f"Projecting prototypes (max_batches={max_batches})")
        print("="*50)
        
        from .prototype_projection import find_nearest_patch
        
        # Use optimized projection with batch limit
        new_prototypes, prototype_info = find_nearest_patch(
            self.model,
            self.train_loader,
            self.device,
            verbose=True,
            max_batches=max_batches,
        )
        
        # Update model prototypes
        self.model.set_prototypes(new_prototypes)
        
        # Print summary
        avg_distance = sum(p['distance'] for p in prototype_info) / len(prototype_info)
        print(f"Prototype projection complete! Avg distance: {avg_distance:.4f}")
        
        self.save_checkpoint('after_projection.pt')
        
        return prototype_info
    
    def stage_finetune(self) -> None:
        """Stage 4: Fine-tune classifier only"""
        print("\n" + "="*50)
        print("Stage 4: CONVEX OPTIMIZATION")
        print("Fine-tuning classifier layer only")
        print("="*50)
        
        # Freeze everything except classifier
        self.model.freeze_backbone()
        self.model.freeze_prototypes()
        
        optimizer = self._create_optimizer('finetune')
        
        for epoch in range(self.config.training.finetune_epochs):
            self.current_epoch = epoch
            train_metrics = self.train_epoch(optimizer, 'Finetune', include_semantic=False)
            val_metrics = self.validate()
            
            print(f"Epoch {epoch}: Train Loss={train_metrics['total']:.4f}, "
                  f"Val Loss={val_metrics['loss']:.4f}, Val Acc={val_metrics['accuracy']:.4f}")
            
            self.history['train_loss'].append(train_metrics['total'])
            self.history['val_loss'].append(val_metrics['loss'])
        
        self.save_checkpoint('final.pt')
    
    def train(self) -> Dict:
        """Run complete four-stage training"""
        print("\nStarting SCP-Net Training Pipeline")
        print("="*50)
        
        # Stage 1: Warm-up
        self.stage_warmup()
        
        # Stage 2: Joint training
        self.stage_joint_training()
        
        # Stage 3: Prototype projection
        prototype_info = self.stage_prototype_projection()
        
        # Stage 4: Fine-tune
        self.stage_finetune()
        
        print("\n" + "="*50)
        print("Training Complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("="*50)
        
        return {
            'history': self.history,
            'prototype_info': prototype_info,
            'best_val_loss': self.best_val_loss,
        }
    
    def save_checkpoint(self, filename: str) -> None:
        """Save model checkpoint"""
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history,
        }, path)
        print(f"Checkpoint saved: {path}")
    
    def load_checkpoint(self, filename: str) -> None:
        """Load model checkpoint"""
        path = os.path.join(self.checkpoint_dir, filename)
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.history = checkpoint.get('history', self.history)
        print(f"Checkpoint loaded: {path}")
