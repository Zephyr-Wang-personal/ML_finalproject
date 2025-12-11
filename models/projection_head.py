"""
Projection Head for SCP-Net
===========================
Maps visual prototypes to semantic space for alignment
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """
    MLP projection head that maps visual prototype embeddings
    to the text embedding space for semantic alignment.
    
    Used to compute semantic consistency loss between
    visual prototypes and text concept embeddings.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: Optional[int] = None,
        num_layers: int = 2,
        activation: str = "relu",
        normalize_output: bool = True,
        dropout: float = 0.1,
    ):
        """
        Args:
            input_dim: Input dimension (prototype dimension)
            output_dim: Output dimension (text embedding dimension)
            hidden_dim: Hidden layer dimension
            num_layers: Number of layers (1, 2, or 3)
            activation: Activation function ('relu', 'gelu', or 'tanh')
            normalize_output: Whether to L2 normalize output
            dropout: Dropout rate
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim or (input_dim + output_dim) // 2
        self.normalize_output = normalize_output
        
        # Activation function
        if activation == "relu":
            act_fn = nn.ReLU(inplace=True)
        elif activation == "gelu":
            act_fn = nn.GELU()
        elif activation == "tanh":
            act_fn = nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Build layers
        layers = []
        
        if num_layers == 1:
            layers.append(nn.Linear(input_dim, output_dim))
        elif num_layers == 2:
            layers.extend([
                nn.Linear(input_dim, self.hidden_dim),
                nn.BatchNorm1d(self.hidden_dim),
                act_fn,
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, output_dim),
            ])
        elif num_layers == 3:
            layers.extend([
                nn.Linear(input_dim, self.hidden_dim),
                nn.BatchNorm1d(self.hidden_dim),
                act_fn,
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.BatchNorm1d(self.hidden_dim),
                act_fn,
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, output_dim),
            ])
        else:
            raise ValueError(f"num_layers must be 1, 2, or 3, got {num_layers}")
        
        self.projector = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Initialize weights using Xavier initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project visual embeddings to semantic space.
        
        Args:
            x: Input tensor of shape (B, input_dim) or (N, input_dim)
        
        Returns:
            Projected tensor of shape (B, output_dim) or (N, output_dim)
        """
        projected = self.projector(x)
        
        if self.normalize_output:
            projected = F.normalize(projected, p=2, dim=-1)
        
        return projected


class DualProjectionHead(nn.Module):
    """
    Dual projection heads for both visual and text modalities.
    Projects both to a shared embedding space.
    """
    
    def __init__(
        self,
        visual_dim: int,
        text_dim: int,
        shared_dim: int,
        hidden_dim: Optional[int] = None,
    ):
        """
        Args:
            visual_dim: Visual feature dimension
            text_dim: Text embedding dimension
            shared_dim: Shared embedding space dimension
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.visual_projector = ProjectionHead(
            input_dim=visual_dim,
            output_dim=shared_dim,
            hidden_dim=hidden_dim,
            normalize_output=True,
        )
        
        self.text_projector = ProjectionHead(
            input_dim=text_dim,
            output_dim=shared_dim,
            hidden_dim=hidden_dim,
            normalize_output=True,
        )
    
    def project_visual(self, visual: torch.Tensor) -> torch.Tensor:
        """Project visual features"""
        return self.visual_projector(visual)
    
    def project_text(self, text: torch.Tensor) -> torch.Tensor:
        """Project text features"""
        return self.text_projector(text)
    
    def forward(
        self,
        visual: torch.Tensor,
        text: torch.Tensor
    ) -> tuple:
        """Project both modalities"""
        return self.project_visual(visual), self.project_text(text)
