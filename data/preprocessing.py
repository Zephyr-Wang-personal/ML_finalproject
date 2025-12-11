"""
Data preprocessing for SCP-Net
==============================
Image and text preprocessing pipelines
"""

from typing import Tuple, Optional, List, Dict
import numpy as np
from PIL import Image

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF


class MedicalImageTransform:
    """
    Medical image preprocessing transform.
    Implements CLAHE enhancement and medical-specific augmentations.
    Note: Vertical flip is PROHIBITED for medical chest X-rays!
    """
    
    def __init__(
        self,
        size: Tuple[int, int] = (224, 224),
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        is_training: bool = True,
        rotation_range: float = 10.0,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        translate_range: float = 0.05,
        horizontal_flip: bool = True,
    ):
        self.size = size
        self.mean = mean
        self.std = std
        self.is_training = is_training
        self.rotation_range = rotation_range
        self.scale_range = scale_range
        self.translate_range = translate_range
        self.horizontal_flip = horizontal_flip
        
        # Build transforms
        self._build_transforms()
    
    def _build_transforms(self) -> None:
        """Build transform pipeline"""
        if self.is_training:
            self.transform = T.Compose([
                T.Resize(self.size),
                T.RandomAffine(
                    degrees=self.rotation_range,
                    translate=(self.translate_range, self.translate_range),
                    scale=self.scale_range,
                ),
                T.RandomHorizontalFlip(p=0.5) if self.horizontal_flip else T.Lambda(lambda x: x),
                # NO vertical flip - prohibited for medical images!
                T.ToTensor(),
                T.Normalize(mean=self.mean, std=self.std),
            ])
        else:
            self.transform = T.Compose([
                T.Resize(self.size),
                T.ToTensor(),
                T.Normalize(mean=self.mean, std=self.std),
            ])
    
    def __call__(self, image: Image.Image) -> torch.Tensor:
        """Apply transforms to image"""
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return self.transform(image)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    for enhanced contrast in medical images.
    
    Args:
        image: Input image as numpy array (grayscale or color)
        clip_limit: Threshold for contrast limiting
        tile_grid_size: Size of grid for histogram equalization
    
    Returns:
        Enhanced image
    """
    try:
        import cv2
        
        if len(image.shape) == 3:
            # Convert to LAB color space for color images
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
            l = clahe.apply(l)
            
            lab = cv2.merge([l, a, b])
            result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
            result = clahe.apply(image)
        
        return result
    except ImportError:
        # Fallback if cv2 not available
        return image


class TextPreprocessor:
    """
    Text preprocessing for radiology reports.
    Extracts medical entities and prepares text for BioBERT encoding.
    """
    
    # Common medical findings terms
    MEDICAL_ENTITIES = [
        "atelectasis", "cardiomegaly", "consolidation", "edema",
        "enlarged cardiomediastinum", "fracture", "lung lesion",
        "lung opacity", "pleural effusion", "pneumonia", "pneumothorax",
        "nodule", "mass", "infiltrate", "opacity", "effusion",
        "cardiac silhouette", "hilum", "mediastinum", "diaphragm"
    ]
    
    def __init__(self, max_length: int = 128):
        self.max_length = max_length
    
    def extract_findings(self, report: str) -> str:
        """
        Extract findings section from radiology report.
        
        Args:
            report: Full radiology report text
        
        Returns:
            Findings section text
        """
        report_lower = report.lower()
        
        # Try to find findings section
        findings_markers = ['findings:', 'finding:', 'findings :', 'impression:']
        
        for marker in findings_markers:
            if marker in report_lower:
                start_idx = report_lower.find(marker) + len(marker)
                # Find end of section (next header or end)
                end_markers = ['impression:', 'conclusion:', 'recommendation:']
                end_idx = len(report)
                for end_marker in end_markers:
                    if end_marker in report_lower[start_idx:]:
                        end_idx = min(end_idx, start_idx + report_lower[start_idx:].find(end_marker))
                
                return report[start_idx:end_idx].strip()
        
        # If no section found, return full report
        return report.strip()
    
    def extract_entities(self, text: str) -> List[str]:
        """
        Extract medical entities from text.
        
        Args:
            text: Input text
        
        Returns:
            List of found medical entities
        """
        text_lower = text.lower()
        found_entities = []
        
        for entity in self.MEDICAL_ENTITIES:
            if entity in text_lower:
                found_entities.append(entity)
        
        return found_entities
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove extra whitespace
        text = ' '.join(text.split())
        # Remove common artifacts
        text = text.replace('___', ' ')
        text = text.replace('...', '.')
        return text.strip()
    
    def __call__(self, report: str) -> Dict[str, any]:
        """
        Process radiology report.
        
        Args:
            report: Full radiology report
        
        Returns:
            Dict with processed text and entities
        """
        findings = self.extract_findings(report)
        cleaned = self.clean_text(findings)
        entities = self.extract_entities(cleaned)
        
        return {
            'text': cleaned[:self.max_length * 10],  # Rough limit
            'entities': entities,
            'original': report
        }


def get_train_transform(config) -> MedicalImageTransform:
    """Get training transform from config"""
    return MedicalImageTransform(
        size=config.model.input_size,
        mean=config.data.mean,
        std=config.data.std,
        is_training=True,
        rotation_range=config.data.rotation_range,
        scale_range=config.data.scale_range,
        translate_range=config.data.translate_range,
        horizontal_flip=config.data.horizontal_flip,
    )


def get_eval_transform(config) -> MedicalImageTransform:
    """Get evaluation transform from config"""
    return MedicalImageTransform(
        size=config.model.input_size,
        mean=config.data.mean,
        std=config.data.std,
        is_training=False,
    )
