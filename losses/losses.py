"""
Loss Functions for SCP-Net
==========================
Classification, clustering, separation, and semantic consistency losses
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClusterLoss(nn.Module):
    """
    Cluster loss that pulls features closer to their class prototypes.
    
    Minimizes the distance between image features and prototypes
    of the correct class.
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(
        self,
        min_distances: torch.Tensor,
        labels: torch.Tensor,
        prototype_class_identity: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            min_distances: Minimum distances to each prototype (B, num_prototypes)
            labels: Multi-hot label tensor (B, num_classes)
            prototype_class_identity: Prototype-class assignment (num_classes, num_prototypes)
        
        Returns:
            Cluster loss value (log-scaled for numerical stability)
        """
        batch_size = min_distances.size(0)
        loss = 0.0
        count = 0
        
        for i in range(batch_size):
            # Get classes present for this sample
            positive_classes = labels[i].nonzero(as_tuple=True)[0]
            
            for cls in positive_classes:
                # Get prototypes for this class
                class_prototype_mask = prototype_class_identity[cls] > 0
                class_distances = min_distances[i][class_prototype_mask]
                
                # Minimum distance to any prototype of this class
                min_dist = class_distances.min()
                # Use log(1 + d) to prevent exploding loss for large distances
                loss += torch.log1p(min_dist)
                count += 1
        
        if count > 0:
            return loss / count
        return torch.tensor(0.0, device=min_distances.device)


class SeparationLoss(nn.Module):
    """
    Separation loss that pushes features away from wrong class prototypes.
    
    Uses max-margin formulation: max(0, margin - distance)
    When distance > margin, loss is 0 (already separated enough)
    When distance < margin, loss is positive (need more separation)
    """
    
    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin
    
    def forward(
        self,
        min_distances: torch.Tensor,
        labels: torch.Tensor,
        prototype_class_identity: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            min_distances: Minimum distances to each prototype (B, num_prototypes)
            labels: Multi-hot label tensor (B, num_classes)
            prototype_class_identity: Prototype-class assignment (num_classes, num_prototypes)
        
        Returns:
            Separation loss value (always positive)
        """
        batch_size = min_distances.size(0)
        num_classes = labels.size(1)
        loss = 0.0
        count = 0
        
        for i in range(batch_size):
            # Get classes NOT present for this sample
            negative_classes = (labels[i] == 0).nonzero(as_tuple=True)[0]
            
            for cls in negative_classes:
                # Get prototypes for this negative class
                class_prototype_mask = prototype_class_identity[cls] > 0
                class_distances = min_distances[i][class_prototype_mask]
                
                # Minimum distance to any prototype of this wrong class
                min_dist = class_distances.min()
                # Max-margin loss: want distance > margin
                # Loss = max(0, margin - distance)
                margin_loss = F.relu(self.margin - min_dist)
                loss += margin_loss
                count += 1
        
        if count > 0:
            return loss / count
        return torch.tensor(0.0, device=min_distances.device)


class SemanticConsistencyLoss(nn.Module):
    """
    Semantic consistency loss for aligning visual prototypes with text concepts.
    
    This is the core innovation of SCP-Net. It enforces that visual prototypes
    are close to their corresponding text concept embeddings in a shared
    semantic space.
    
    L_sem = sum_k (1 - cos_sim(phi(p_k), T_c(k)))
    
    where:
    - p_k: visual prototype k
    - phi: projection head
    - T_c(k): text embedding of class c(k) that prototype k belongs to
    """
    
    def __init__(self, temperature: float = 1.0):
        """
        Args:
            temperature: Temperature for similarity scaling
        """
        super().__init__()
        self.temperature = temperature
    
    def forward(
        self,
        projected_prototypes: torch.Tensor,
        concept_embeddings: torch.Tensor,
        prototype_class_identity: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            projected_prototypes: Prototypes projected to text space (num_prototypes, embed_dim)
            concept_embeddings: Text embeddings for each class (num_classes, embed_dim)
            prototype_class_identity: Prototype-class assignment (num_classes, num_prototypes)
        
        Returns:
            Semantic consistency loss
        """
        num_prototypes = projected_prototypes.size(0)
        num_classes = concept_embeddings.size(0)
        
        # Normalize embeddings
        projected_prototypes = F.normalize(projected_prototypes, p=2, dim=-1)
        concept_embeddings = F.normalize(concept_embeddings, p=2, dim=-1)
        
        loss = 0.0
        
        for p_idx in range(num_prototypes):
            # Find which class this prototype belongs to
            for c_idx in range(num_classes):
                if prototype_class_identity[c_idx, p_idx] > 0:
                    # Compute cosine similarity
                    cos_sim = F.cosine_similarity(
                        projected_prototypes[p_idx].unsqueeze(0),
                        concept_embeddings[c_idx].unsqueeze(0),
                        dim=-1
                    )
                    # Loss: 1 - similarity (want to maximize similarity)
                    loss += (1 - cos_sim) / self.temperature
                    break
        
        return loss / num_prototypes


class L1RegularizationLoss(nn.Module):
    """
    L1 regularization on classifier weights.
    Encourages sparse prototype-class connections.
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, weight_matrix: torch.Tensor) -> torch.Tensor:
        """
        Args:
            weight_matrix: Classifier weight matrix
        
        Returns:
            L1 norm of weights
        """
        return weight_matrix.abs().sum()


class TotalLoss(nn.Module):
    """
    Combined loss function for SCP-Net training.
    
    L_total = λ_ce * L_ce + λ_clst * L_clst + λ_sep * L_sep + λ_sem * L_sem + λ_l1 * L_l1
    """
    
    def __init__(
        self,
        lambda_ce: float = 1.0,
        lambda_clst: float = 0.8,
        lambda_sep: float = 0.08,
        lambda_sem: float = 0.5,
        lambda_l1: float = 1e-4,
    ):
        """
        Args:
            lambda_ce: Weight for cross-entropy loss
            lambda_clst: Weight for cluster loss
            lambda_sep: Weight for separation loss
            lambda_sem: Weight for semantic consistency loss
            lambda_l1: Weight for L1 regularization
        """
        super().__init__()
        
        self.lambda_ce = lambda_ce
        self.lambda_clst = lambda_clst
        self.lambda_sep = lambda_sep
        self.lambda_sem = lambda_sem
        self.lambda_l1 = lambda_l1
        
        # Loss components
        self.ce_loss = nn.BCEWithLogitsLoss()  # Multi-label
        self.cluster_loss = ClusterLoss()
        self.separation_loss = SeparationLoss()
        self.semantic_loss = SemanticConsistencyLoss()
        self.l1_loss = L1RegularizationLoss()
    
    def forward(
        self,
        outputs: dict,
        labels: torch.Tensor,
        model: nn.Module,
        concept_embeddings: Optional[torch.Tensor] = None,
        include_semantic: bool = True,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute total loss.
        
        Args:
            outputs: Model outputs dict
            labels: Ground truth labels (B, num_classes)
            model: SCP-Net model (for accessing prototypes)
            concept_embeddings: Text concept embeddings
            include_semantic: Whether to include semantic loss
        
        Returns:
            total_loss: Combined loss value
            loss_dict: Individual loss components
        """
        logits = outputs['logits']
        similarities = outputs['prototype_similarities']
        
        # Cross-entropy loss
        ce = self.ce_loss(logits, labels)
        
        # Get prototype-class identity matrix
        prototype_class_identity = model.prototype_layer.prototype_class_identity
        
        # For cluster and separation, we need distances (convert from similarities)
        # similarities are log(1/(d^2 + eps)), so d^2 ≈ exp(-sim)
        # Keep gradients flowing for these losses
        min_distances = torch.exp(-similarities)
        
        # Cluster loss
        clst = self.cluster_loss(min_distances, labels, prototype_class_identity)
        
        # Separation loss
        sep = self.separation_loss(min_distances, labels, prototype_class_identity)
        
        # L1 regularization
        classifier_weights = model.classifier.get_weight_matrix()
        l1 = self.l1_loss(classifier_weights)
        
        # Semantic consistency loss
        if include_semantic and concept_embeddings is not None:
            projected_prototypes = model.get_prototype_projections()
            sem = self.semantic_loss(
                projected_prototypes,
                concept_embeddings,
                prototype_class_identity
            )
        else:
            sem = torch.tensor(0.0, device=logits.device)
        
        # Total loss
        total = (
            self.lambda_ce * ce +
            self.lambda_clst * clst +
            self.lambda_sep * sep +
            self.lambda_sem * sem +
            self.lambda_l1 * l1
        )
        
        loss_dict = {
            'total': total.item(),
            'ce': ce.item(),
            'cluster': clst.item(),
            'separation': sep.item(),
            'semantic': sem.item() if isinstance(sem, torch.Tensor) else sem,
            'l1': l1.item(),
        }
        
        return total, loss_dict


def create_loss_fn(config) -> TotalLoss:
    """Create loss function from config"""
    return TotalLoss(
        lambda_ce=config.loss.lambda_ce,
        lambda_clst=config.loss.lambda_clst,
        lambda_sep=config.loss.lambda_sep,
        lambda_sem=config.loss.lambda_sem,
        lambda_l1=config.loss.lambda_l1,
    )
