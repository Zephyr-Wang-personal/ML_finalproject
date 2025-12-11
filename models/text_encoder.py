"""
Text Encoder for SCP-Net
========================
BioBERT-based text encoding for semantic alignment
"""

from typing import List, Optional, Dict

import torch
import torch.nn as nn

try:
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class TextEncoder(nn.Module):
    """
    Text encoder using BioBERT for semantic embedding.
    
    Uses frozen pretrained BioBERT to extract semantic embeddings
    from medical text descriptions.
    """
    
    def __init__(
        self,
        model_name: str = "dmis-lab/biobert-base-cased-v1.1",
        freeze: bool = True,
        pooling: str = "cls",  # 'cls', 'mean', or 'max'
        max_length: int = 128,
    ):
        """
        Args:
            model_name: HuggingFace model name
            freeze: Whether to freeze encoder weights
            pooling: Pooling strategy for token embeddings
            max_length: Maximum sequence length
        """
        super().__init__()
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "transformers package required. Install with: pip install transformers"
            )
        
        self.model_name = model_name
        self.pooling = pooling
        self.max_length = max_length
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        
        self.embed_dim = self.encoder.config.hidden_size  # 768 for base models
        
        # Freeze weights if specified
        if freeze:
            self.freeze()
    
    def freeze(self) -> None:
        """Freeze all encoder parameters"""
        for param in self.encoder.parameters():
            param.requires_grad = False
    
    def unfreeze(self) -> None:
        """Unfreeze all encoder parameters"""
        for param in self.encoder.parameters():
            param.requires_grad = True
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass with pre-tokenized inputs.
        
        Args:
            input_ids: Token IDs (B, seq_len)
            attention_mask: Attention mask (B, seq_len)
        
        Returns:
            embeddings: Text embeddings (B, embed_dim)
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        
        if self.pooling == "cls":
            # Use [CLS] token embedding
            embeddings = outputs.last_hidden_state[:, 0, :]
        elif self.pooling == "mean":
            # Mean pooling over non-padded tokens
            mask = attention_mask.unsqueeze(-1).float()
            embeddings = (outputs.last_hidden_state * mask).sum(1) / mask.sum(1)
        elif self.pooling == "max":
            # Max pooling
            mask = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size())
            masked = outputs.last_hidden_state.masked_fill(mask == 0, -1e9)
            embeddings = masked.max(1)[0]
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")
        
        return embeddings
    
    def encode_texts(
        self,
        texts: List[str],
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """
        Encode a list of text strings.
        
        Args:
            texts: List of text strings
            device: Target device
        
        Returns:
            embeddings: Text embeddings (len(texts), embed_dim)
        """
        if device is None:
            device = next(self.parameters()).device
        
        # Tokenize
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        
        # Forward pass
        with torch.no_grad():
            embeddings = self.forward(input_ids, attention_mask)
        
        return embeddings


class ConceptEmbeddings(nn.Module):
    """
    Precomputed concept embeddings for pathology classes.
    
    Stores fixed text embeddings for each pathology concept
    to be used as targets for semantic alignment.
    """
    
    def __init__(
        self,
        pathology_descriptions: Dict[str, str],
        text_encoder: TextEncoder,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            pathology_descriptions: Dict mapping pathology names to descriptions
            text_encoder: TextEncoder instance for embedding computation
            device: Target device
        """
        super().__init__()
        
        self.pathology_names = list(pathology_descriptions.keys())
        self.descriptions = list(pathology_descriptions.values())
        
        # Compute embeddings
        with torch.no_grad():
            embeddings = text_encoder.encode_texts(self.descriptions, device)
        
        # Store as buffer (not a parameter)
        self.register_buffer('embeddings', embeddings)
        self.embed_dim = embeddings.size(1)
    
    def get_embedding(self, pathology_name: str) -> torch.Tensor:
        """Get embedding for a specific pathology"""
        idx = self.pathology_names.index(pathology_name)
        return self.embeddings[idx]
    
    def get_class_embedding(self, class_idx: int) -> torch.Tensor:
        """Get embedding by class index"""
        return self.embeddings[class_idx]
    
    def forward(self) -> torch.Tensor:
        """Return all embeddings"""
        return self.embeddings


class MockTextEncoder(nn.Module):
    """
    Mock text encoder for testing without transformers.
    Generates random but consistent embeddings.
    """
    
    def __init__(self, embed_dim: int = 768, num_concepts: int = 14):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Fixed random embeddings
        self.register_buffer(
            'concept_embeddings',
            torch.randn(num_concepts, embed_dim)
        )
        # Normalize
        self.concept_embeddings = F.normalize(self.concept_embeddings, dim=-1)
    
    def encode_texts(self, texts: List[str], device=None) -> torch.Tensor:
        """Return random embeddings"""
        return torch.randn(len(texts), self.embed_dim)
    
    def forward(self, input_ids, attention_mask) -> torch.Tensor:
        batch_size = input_ids.size(0)
        return torch.randn(batch_size, self.embed_dim, device=input_ids.device)


# Import F for MockTextEncoder
import torch.nn.functional as F
