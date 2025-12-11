"""
Dataset classes for SCP-Net
===========================
MIMIC-CXR dataset loading via Hugging Face
"""

from typing import Optional, Tuple, Dict, List, Callable
import numpy as np
from PIL import Image
from io import BytesIO

import torch
from torch.utils.data import Dataset, DataLoader

try:
    from datasets import load_dataset
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

from .preprocessing import MedicalImageTransform, TextPreprocessor


class MIMICCXRDataset(Dataset):
    """
    MIMIC-CXR Dataset loaded from Hugging Face
    https://huggingface.co/datasets/itsanmolgupta/mimic-cxr-dataset
    
    Returns:
        image: torch.Tensor of shape (C, H, W)
        labels: torch.Tensor of multi-hot encoded labels
        text: str - radiology report text
        sample_id: int - sample index
    """
    
    PATHOLOGY_LABELS = [
        "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
        "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion",
        "Lung Opacity", "No Finding", "Pleural Effusion",
        "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices"
    ]
    
    def __init__(
        self,
        split: str = "train",
        transform: Optional[Callable] = None,
        text_preprocessor: Optional[TextPreprocessor] = None,
        max_samples: Optional[int] = None,
        dataset_name: str = "itsanmolgupta/mimic-cxr-dataset",
    ):
        """
        Args:
            split: Dataset split ('train' or 'test')
            transform: Image transform
            text_preprocessor: Text preprocessing function
            max_samples: Maximum number of samples to load (for debugging)
            dataset_name: Hugging Face dataset name
        """
        if not HF_AVAILABLE:
            raise ImportError(
                "datasets package is required. Install with: pip install datasets"
            )
        
        self.split = split
        self.transform = transform or MedicalImageTransform(is_training=(split == "train"))
        self.text_preprocessor = text_preprocessor or TextPreprocessor()
        
        # Load dataset from Hugging Face
        print(f"Loading MIMIC-CXR dataset from {dataset_name}...")
        self.dataset = load_dataset(dataset_name, split=split)
        
        if max_samples is not None:
            self.dataset = self.dataset.select(range(min(max_samples, len(self.dataset))))
        
        print(f"Loaded {len(self.dataset)} samples for {split} split")
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, int]:
        """
        Get a single sample.
        
        Returns:
            image: Transformed image tensor
            labels: Multi-hot encoded label tensor
            text: Report text
            idx: Sample index
        """
        sample = self.dataset[idx]
        
        # Process image
        image = sample.get('image')
        if image is None:
            # Create dummy image if not available
            image = Image.new('RGB', (224, 224), color='black')
        elif isinstance(image, bytes):
            image = Image.open(BytesIO(image))
        elif not isinstance(image, Image.Image):
            image = Image.fromarray(np.array(image))
        
        if self.transform:
            image = self.transform(image)
        
        # Process labels - handle various possible column names
        labels = self._extract_labels(sample)
        
        # Process text
        text = sample.get('report', sample.get('text', ''))
        if self.text_preprocessor:
            processed = self.text_preprocessor(text)
            text = processed['text']
        
        return image, labels, text, idx
    
    def _extract_labels(self, sample: Dict) -> torch.Tensor:
        """
        Extract labels from findings/impression text using CheXbert-style labeler.
        Handles negation, uncertainty, and medical synonyms properly.
        """
        from .chexbert_labeler import SimpleCheXbertLabeler
        
        # Use cached labeler
        if not hasattr(self, '_labeler'):
            self._labeler = SimpleCheXbertLabeler()
        
        # Combine findings and impression
        text = ""
        if 'findings' in sample and sample['findings']:
            text += sample['findings'] + " "
        if 'impression' in sample and sample['impression']:
            text += sample['impression']
        
        return self._labeler.extract_labels(text)
    
    def get_label_names(self) -> List[str]:
        """Get list of pathology label names"""
        return self.PATHOLOGY_LABELS.copy()


class DemoDataset(Dataset):
    """
    Demo dataset for testing without Hugging Face access.
    Generates synthetic data.
    """
    
    def __init__(
        self,
        num_samples: int = 100,
        num_classes: int = 14,
        image_size: Tuple[int, int] = (224, 224),
        transform: Optional[Callable] = None,
    ):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.image_size = image_size
        self.transform = transform
        
        # Generate random labels
        self.labels = torch.randint(0, 2, (num_samples, num_classes)).float()
        
        # Sample texts
        self.texts = [
            "No acute cardiopulmonary abnormality.",
            "Mild cardiomegaly. Clear lungs.",
            "Right lower lobe consolidation consistent with pneumonia.",
            "Small left pleural effusion.",
            "Bilateral pulmonary edema.",
        ]
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, int]:
        # Generate random grayscale image
        image = torch.randn(3, *self.image_size) * 0.1 + 0.5
        image = torch.clamp(image, 0, 1)
        
        labels = self.labels[idx]
        text = self.texts[idx % len(self.texts)]
        
        return image, labels, text, idx


def create_dataloaders(
    config,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders.
    
    Args:
        config: Configuration object
        train_transform: Training image transform
        val_transform: Validation image transform
    
    Returns:
        train_loader, val_loader
    """
    from .preprocessing import get_train_transform, get_eval_transform
    
    if train_transform is None:
        train_transform = get_train_transform(config)
    if val_transform is None:
        val_transform = get_eval_transform(config)
    
    text_preprocessor = TextPreprocessor()
    
    # Try to load real dataset, fall back to demo
    try:
        train_dataset = MIMICCXRDataset(
            split="train",
            transform=train_transform,
            text_preprocessor=text_preprocessor,
            dataset_name=config.data.dataset_name,
        )
        
        # Split for validation
        train_size = int(len(train_dataset) * (1 - config.data.val_split))
        val_size = len(train_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size]
        )
        
    except Exception as e:
        print(f"Could not load MIMIC-CXR dataset: {e}")
        print("Using demo dataset instead...")
        
        train_dataset = DemoDataset(
            num_samples=1000,
            num_classes=config.model.num_classes,
            image_size=config.model.input_size,
        )
        val_dataset = DemoDataset(
            num_samples=200,
            num_classes=config.model.num_classes,
            image_size=config.model.input_size,
        )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.eval_batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader
