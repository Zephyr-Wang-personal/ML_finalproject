"""
SCP-Net: Semantically Consistent ProtoPNet
==========================================
Main model combining all components
"""

from typing import Optional, Dict, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import get_backbone, DenseNetBackbone
from .prototype_layer import PrototypeLayer, PrototypeClassifier
from .projection_head import ProjectionHead


class SCPNet(nn.Module):
    """
    Semantically Consistent ProtoPNet (SCP-Net)
    
    A prototype-based interpretable model for medical image diagnosis
    with semantic consistency constraints.
    
    Architecture:
    1. Backbone (DenseNet-121): Extract visual features
    2. Adapter (1x1 Conv): Map to prototype dimension
    3. Prototype Layer: Compute prototype similarities
    4. Projection Head: Map prototypes to semantic space
    5. Classifier: Weighted combination of prototype activations
    
    The model supports:
    - Multi-label classification for 14 pathologies
    - Interpretable prototype-based reasoning
    - Semantic alignment with text descriptions
    """
    
    def __init__(
        self,
        num_classes: int = 14,
        prototypes_per_class: int = 10,
        prototype_dim: int = 128,
        backbone: str = "densenet121",
        pretrained: bool = True,
        text_embed_dim: int = 768,
        projection_hidden_dim: int = 256,
    ):
        """
        Args:
            num_classes: Number of output classes
            prototypes_per_class: Number of prototypes per class
            prototype_dim: Dimension of prototype vectors
            backbone: Backbone network name
            pretrained: Use pretrained backbone weights
            text_embed_dim: Text embedding dimension (BioBERT: 768)
            projection_hidden_dim: Projection head hidden dimension
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.prototypes_per_class = prototypes_per_class
        self.num_prototypes = num_classes * prototypes_per_class
        self.prototype_dim = prototype_dim
        
        # 1. Backbone network
        self.backbone = get_backbone(
            name=backbone,
            pretrained=pretrained,
            out_channels=None  # Keep original channels
        )
        backbone_channels = self.backbone.feature_channels
        
        # 2. Feature adapter (1x1 conv to prototype dimension)
        self.add_on_layers = nn.Sequential(
            nn.Conv2d(backbone_channels, prototype_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(prototype_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(prototype_dim, prototype_dim, kernel_size=1, bias=False),
            nn.Sigmoid(),  # Bound features to [0, 1]
        )
        
        # 3. Prototype layer
        self.prototype_layer = PrototypeLayer(
            num_prototypes=self.num_prototypes,
            prototype_dim=prototype_dim,
            num_classes=num_classes,
            prototypes_per_class=prototypes_per_class,
        )
        
        # 4. Projection head (for semantic alignment)
        self.projection_head = ProjectionHead(
            input_dim=prototype_dim,
            output_dim=text_embed_dim,
            hidden_dim=projection_hidden_dim,
            num_layers=2,
            normalize_output=True,
        )
        
        # 5. Classifier
        self.classifier = PrototypeClassifier(
            num_prototypes=self.num_prototypes,
            num_classes=num_classes,
            prototypes_per_class=prototypes_per_class,
        )
        
        # Store prototype shape for visualization
        self.prototype_shape = (self.num_prototypes, prototype_dim, 1, 1)
    
    def forward(
        self,
        x: torch.Tensor,
        return_activations: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input images (B, 3, H, W)
            return_activations: Whether to return activation maps
        
        Returns:
            Dict containing:
                - logits: Classification logits (B, num_classes)
                - prototype_similarities: Prototype activations (B, num_prototypes)
                - activation_maps (optional): Spatial similarity maps
        """
        # Extract features
        features = self.backbone(x)  # (B, C, H, W)
        features = self.add_on_layers(features)  # (B, prototype_dim, H, W)
        
        # Compute prototype similarities
        similarities, activation_maps, _ = self.prototype_layer(
            features, return_distances=False
        )
        
        # Classification
        logits = self.classifier(similarities)
        
        outputs = {
            'logits': logits,
            'prototype_similarities': similarities,
            'features': features,
        }
        
        if return_activations:
            outputs['activation_maps'] = activation_maps
        
        return outputs
    
    def get_prototype_projections(self) -> torch.Tensor:
        """
        Get prototype vectors projected to semantic space.
        
        Returns:
            Projected prototypes (num_prototypes, text_embed_dim)
        """
        prototypes = self.prototype_layer.get_prototype_vectors()
        return self.projection_head(prototypes)
    
    def get_prototypes(self) -> torch.Tensor:
        """Get raw prototype vectors"""
        return self.prototype_layer.get_prototype_vectors()
    
    def set_prototypes(self, new_prototypes: torch.Tensor) -> None:
        """
        Set prototype vectors (used during projection phase).
        
        Args:
            new_prototypes: New prototype vectors (num_prototypes, prototype_dim)
        """
        with torch.no_grad():
            self.prototype_layer.prototypes.data = new_prototypes.view(
                self.num_prototypes, self.prototype_dim, 1, 1
            )
    
    def freeze_backbone(self) -> None:
        """Freeze backbone parameters"""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone parameters"""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def freeze_prototypes(self) -> None:
        """Freeze prototype parameters"""
        self.prototype_layer.prototypes.requires_grad = False
    
    def unfreeze_prototypes(self) -> None:
        """Unfreeze prototype parameters"""
        self.prototype_layer.prototypes.requires_grad = True
    
    def freeze_classifier(self) -> None:
        """Freeze classifier parameters"""
        for param in self.classifier.parameters():
            param.requires_grad = False
    
    def unfreeze_classifier(self) -> None:
        """Unfreeze classifier parameters"""
        for param in self.classifier.parameters():
            param.requires_grad = True
    
    def get_trainable_params(self, stage: str = "joint") -> List[Dict]:
        """
        Get parameter groups for different training stages.
        
        Args:
            stage: Training stage ('warmup', 'joint', 'finetune')
        
        Returns:
            List of parameter group dicts
        """
        if stage == "warmup":
            # Only train add_on_layers
            return [
                {'params': self.add_on_layers.parameters(), 'lr': 1e-3},
            ]
        
        elif stage == "joint":
            # Train all with different learning rates
            return [
                {'params': self.backbone.parameters(), 'lr': 1e-5},  # Lower LR for backbone
                {'params': self.add_on_layers.parameters(), 'lr': 1e-4},
                {'params': self.prototype_layer.parameters(), 'lr': 1e-4},
                {'params': self.projection_head.parameters(), 'lr': 1e-4},
                {'params': self.classifier.parameters(), 'lr': 1e-4},
            ]
        
        elif stage == "finetune":
            # Only train classifier
            return [
                {'params': self.classifier.parameters(), 'lr': 1e-4},
            ]
        
        else:
            raise ValueError(f"Unknown stage: {stage}")


def create_model(config) -> SCPNet:
    """Create SCP-Net model from config"""
    return SCPNet(
        num_classes=config.model.num_classes,
        prototypes_per_class=config.model.prototypes_per_class,
        prototype_dim=config.model.prototype_dim,
        backbone=config.model.backbone,
        pretrained=config.model.pretrained,
        text_embed_dim=config.model.text_embed_dim,
        projection_hidden_dim=config.model.projection_hidden_dim,
    )


if __name__ == "__main__":
    # Test model creation
    model = SCPNet(num_classes=14, prototypes_per_class=10)
    
    # Test forward pass
    x = torch.randn(2, 3, 224, 224)
    outputs = model(x, return_activations=True)
    
    print(f"Model created successfully!")
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"Prototype similarities shape: {outputs['prototype_similarities'].shape}")
    print(f"Activation maps shape: {outputs['activation_maps'].shape}")
    print(f"Number of prototypes: {model.num_prototypes}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
