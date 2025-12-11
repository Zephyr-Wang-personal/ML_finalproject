"""
SCP-Net Configuration
=====================
Hyperparameters and settings for Semantically Consistent ProtoPNet
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    # Backbone
    backbone: str = "densenet121"
    pretrained: bool = True
    
    # Input
    input_size: Tuple[int, int] = (224, 224)
    in_channels: int = 3
    
    # Prototype layer
    prototype_dim: int = 128
    prototypes_per_class: int = 10
    num_classes: int = 14  # MIMIC-CXR pathologies
    
    # Text encoder
    text_encoder: str = "dmis-lab/biobert-base-cased-v1.1"
    text_embed_dim: int = 768
    freeze_text_encoder: bool = True
    
    # Projection head
    projection_hidden_dim: int = 256


@dataclass
class TrainingConfig:
    """Training configuration"""
    # General
    seed: int = 42
    device: str = "cuda"
    num_workers: int = 4
    
    # Batch sizes
    batch_size: int = 32
    eval_batch_size: int = 64
    
    # Epochs for each stage
    warmup_epochs: int = 5
    joint_epochs: int = 30
    finetune_epochs: int = 10
    
    # Learning rates
    warmup_lr: float = 1e-3
    joint_lr: float = 1e-4
    finetune_lr: float = 1e-4
    backbone_lr_multiplier: float = 0.1
    
    # Optimizer
    optimizer: str = "adam"
    betas: Tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 1e-5
    
    # Scheduler
    scheduler: str = "step"
    step_size: int = 10
    gamma: float = 0.5
    
    # Checkpointing
    save_freq: int = 5
    log_freq: int = 100


@dataclass
class LossConfig:
    """Loss function weights"""
    lambda_ce: float = 1.0       # Cross entropy
    lambda_clst: float = 0.01    # Cluster loss (reduced to handle large distances)
    lambda_sep: float = 0.01     # Separation loss
    lambda_sem: float = 0.1      # Semantic consistency loss
    lambda_l1: float = 1e-4      # L1 regularization on last layer


@dataclass
class DataConfig:
    """Data configuration"""
    # Dataset
    dataset_name: str = "itsanmolgupta/mimic-cxr-dataset"
    train_split: str = "train"
    val_split: float = 0.1  # Use portion of train as validation
    
    # Image preprocessing
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    
    # Augmentation
    rotation_range: float = 10.0
    scale_range: Tuple[float, float] = (0.9, 1.1)
    translate_range: float = 0.05
    horizontal_flip: bool = True
    vertical_flip: bool = False  # Prohibited for medical images!
    
    # Pathology labels (MIMIC-CXR 14 pathologies)
    pathology_labels: List[str] = field(default_factory=lambda: [
        "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
        "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion",
        "Lung Opacity", "No Finding", "Pleural Effusion",
        "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices"
    ])
    
    # Text descriptions for each pathology (for semantic alignment)
    pathology_descriptions: dict = field(default_factory=lambda: {
        "Atelectasis": "lung collapse with volume loss and increased opacity",
        "Cardiomegaly": "enlarged cardiac silhouette and heart size",
        "Consolidation": "air space opacity with obscured vessels",
        "Edema": "pulmonary edema with interstitial thickening and fluid",
        "Enlarged Cardiomediastinum": "widened mediastinum and enlarged heart",
        "Fracture": "bone fracture with discontinuity",
        "Lung Lesion": "lung nodule or mass lesion",
        "Lung Opacity": "increased lung opacity and haziness",
        "No Finding": "normal chest radiograph without abnormality",
        "Pleural Effusion": "pleural fluid collection with blunting",
        "Pleural Other": "pleural abnormality",
        "Pneumonia": "infectious infiltrate and consolidation",
        "Pneumothorax": "air in pleural space with lung collapse",
        "Support Devices": "medical devices and tubes"
    })


@dataclass
class PathConfig:
    """Path configuration"""
    root_dir: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    checkpoint_dir: str = field(default="")
    log_dir: str = field(default="")
    visualization_dir: str = field(default="")
    
    def __post_init__(self):
        self.checkpoint_dir = os.path.join(self.root_dir, "checkpoints")
        self.log_dir = os.path.join(self.root_dir, "logs")
        self.visualization_dir = os.path.join(self.root_dir, "visualizations")
        
        # Create directories
        for dir_path in [self.checkpoint_dir, self.log_dir, self.visualization_dir]:
            os.makedirs(dir_path, exist_ok=True)


@dataclass
class Config:
    """Main configuration class"""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    
    def __str__(self) -> str:
        return f"""
SCP-Net Configuration
=====================
Model: {self.model.backbone}, {self.model.num_classes} classes, {self.model.prototypes_per_class} prototypes/class
Training: batch_size={self.training.batch_size}, joint_epochs={self.training.joint_epochs}
Loss weights: CE={self.loss.lambda_ce}, Clst={self.loss.lambda_clst}, Sep={self.loss.lambda_sep}, Sem={self.loss.lambda_sem}
Dataset: {self.data.dataset_name}
"""


def get_config() -> Config:
    """Get default configuration"""
    return Config()


if __name__ == "__main__":
    config = get_config()
    print(config)
