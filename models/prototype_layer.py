"""
Prototype Layer for SCP-Net
===========================
Core prototype-based classification layer
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeLayer(nn.Module):
    """
    Prototype layer that computes similarity between image features and learnable prototypes.
    
    Each prototype is a 1x1xD vector that represents a prototypical part/pattern.
    The similarity is computed using L2 distance with log transformation.
    
    Similarity formula:
        sim(z_ij, p_k) = log(1 / (||z_ij - p_k||^2 + epsilon))
    """
    
    def __init__(
        self,
        num_prototypes: int,
        prototype_dim: int,
        num_classes: int,
        prototypes_per_class: int = 10,
        epsilon: float = 1e-4,
    ):
        """
        Args:
            num_prototypes: Total number of prototypes (num_classes * prototypes_per_class)
            prototype_dim: Dimension of each prototype vector
            num_classes: Number of output classes
            prototypes_per_class: Number of prototypes assigned to each class
            epsilon: Small constant for numerical stability
        """
        super().__init__()
        
        self.num_prototypes = num_prototypes
        self.prototype_dim = prototype_dim
        self.num_classes = num_classes
        self.prototypes_per_class = prototypes_per_class
        self.epsilon = epsilon
        
        # Learnable prototype vectors: shape (num_prototypes, prototype_dim, 1, 1)
        self.prototypes = nn.Parameter(
            torch.randn(num_prototypes, prototype_dim, 1, 1) * 0.01
        )
        
        # Prototype-to-class assignment matrix
        # Each row is a class, columns are prototypes
        # This is fixed and encodes which prototypes belong to which class
        self.register_buffer(
            'prototype_class_identity',
            self._create_prototype_class_identity()
        )
    
    def _create_prototype_class_identity(self) -> torch.Tensor:
        """Create prototype-to-class assignment matrix"""
        # Shape: (num_classes, num_prototypes)
        identity = torch.zeros(self.num_classes, self.num_prototypes)
        
        for c in range(self.num_classes):
            start_idx = c * self.prototypes_per_class
            end_idx = start_idx + self.prototypes_per_class
            identity[c, start_idx:end_idx] = 1
        
        return identity
    
    def forward(
        self,
        features: torch.Tensor,
        return_distances: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Compute prototype similarities for input features.
        
        Args:
            features: Feature map of shape (B, D, H, W)
            return_distances: Whether to return raw distances
        
        Returns:
            similarities: Global max similarity for each prototype (B, num_prototypes)
            activation_maps: Spatial similarity maps (B, num_prototypes, H, W)
            distances (optional): Raw L2 distances
        """
        batch_size = features.size(0)
        
        # Compute L2 distances between features and prototypes
        # features: (B, D, H, W)
        # prototypes: (num_prototypes, D, 1, 1)
        
        # Using convolution for efficient distance computation
        # ||z - p||^2 = ||z||^2 - 2*z*p + ||p||^2
        
        # ||z||^2: (B, 1, H, W)
        features_sq = torch.sum(features ** 2, dim=1, keepdim=True)
        
        # ||p||^2: (num_prototypes,)
        prototypes_sq = torch.sum(self.prototypes.view(self.num_prototypes, -1) ** 2, dim=1)
        
        # z * p: (B, num_prototypes, H, W) via 1x1 convolution
        cross_term = F.conv2d(features, self.prototypes)
        
        # ||z - p||^2 = ||z||^2 - 2*z*p + ||p||^2
        # Shape: (B, num_prototypes, H, W)
        distances = features_sq - 2 * cross_term + prototypes_sq.view(1, -1, 1, 1)
        
        # Ensure non-negative
        distances = F.relu(distances)
        
        # Convert to similarities using log transform
        # sim = log(1 / (d + epsilon)) = -log(d + epsilon)
        similarities = torch.log((distances + self.epsilon) ** (-1))
        
        # Global max pooling to get prototype activations
        # Shape: (B, num_prototypes)
        max_similarities = F.adaptive_max_pool2d(similarities, 1).view(batch_size, -1)
        
        if return_distances:
            min_distances = F.adaptive_max_pool2d(-distances, 1).view(batch_size, -1)
            min_distances = -min_distances  # Convert back to distances
            return max_similarities, similarities, min_distances
        
        return max_similarities, similarities, None
    
    def get_prototype_vectors(self) -> torch.Tensor:
        """Get prototype vectors as (num_prototypes, prototype_dim)"""
        return self.prototypes.view(self.num_prototypes, self.prototype_dim)
    
    def get_class_prototypes(self, class_idx: int) -> torch.Tensor:
        """Get prototypes belonging to a specific class"""
        start_idx = class_idx * self.prototypes_per_class
        end_idx = start_idx + self.prototypes_per_class
        return self.prototypes[start_idx:end_idx]


class PrototypeClassifier(nn.Module):
    """
    Final classification layer that combines prototype similarities.
    Uses a constrained linear layer where each class only receives
    input from its assigned prototypes.
    """
    
    def __init__(
        self,
        num_prototypes: int,
        num_classes: int,
        prototypes_per_class: int,
        init_weights: bool = True,
    ):
        super().__init__()
        
        self.num_prototypes = num_prototypes
        self.num_classes = num_classes
        self.prototypes_per_class = prototypes_per_class
        
        # Classification weights
        self.fc = nn.Linear(num_prototypes, num_classes, bias=False)
        
        # Mask for class-prototype connections
        self.register_buffer(
            'connection_mask',
            self._create_connection_mask()
        )
        
        if init_weights:
            self._init_weights()
    
    def _create_connection_mask(self) -> torch.Tensor:
        """Create mask for valid prototype-class connections"""
        mask = torch.zeros(self.num_classes, self.num_prototypes)
        
        for c in range(self.num_classes):
            start_idx = c * self.prototypes_per_class
            end_idx = start_idx + self.prototypes_per_class
            mask[c, start_idx:end_idx] = 1
        
        return mask
    
    def _init_weights(self) -> None:
        """Initialize weights with proper connections"""
        with torch.no_grad():
            # Initialize positive weights for correct connections
            # Negative weights for incorrect (will be masked)
            self.fc.weight.data.fill_(-1)
            for c in range(self.num_classes):
                start_idx = c * self.prototypes_per_class
                end_idx = start_idx + self.prototypes_per_class
                self.fc.weight.data[c, start_idx:end_idx] = 1.0 / self.prototypes_per_class
    
    def forward(self, prototype_similarities: torch.Tensor) -> torch.Tensor:
        """
        Compute class logits from prototype similarities.
        
        Args:
            prototype_similarities: Shape (B, num_prototypes)
        
        Returns:
            logits: Shape (B, num_classes)
        """
        # Apply mask to ensure only valid connections
        masked_weight = self.fc.weight * self.connection_mask
        logits = F.linear(prototype_similarities, masked_weight)
        return logits
    
    def get_weight_matrix(self) -> torch.Tensor:
        """Get the masked weight matrix"""
        return self.fc.weight * self.connection_mask
