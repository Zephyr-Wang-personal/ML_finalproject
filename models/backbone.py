"""
Visual Backbone Network for SCP-Net
====================================
DenseNet-121 feature extractor
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models


class DenseNetBackbone(nn.Module):
    """
    DenseNet-121 backbone for feature extraction.
    
    Outputs feature map of shape (B, C, H, W) where:
    - B: batch size
    - C: number of channels (1024 for DenseNet-121)
    - H, W: spatial dimensions (7x7 for 224x224 input)
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        out_channels: Optional[int] = None,
    ):
        """
        Args:
            pretrained: Use ImageNet pretrained weights
            out_channels: If specified, add 1x1 conv to reduce channels
        """
        super().__init__()
        
        # Load pretrained DenseNet-121
        if pretrained:
            weights = models.DenseNet121_Weights.IMAGENET1K_V1
            densenet = models.densenet121(weights=weights)
        else:
            densenet = models.densenet121(weights=None)
        
        # Remove classifier, keep feature extractor
        self.features = densenet.features
        self.feature_channels = 1024  # DenseNet-121 output channels
        
        # Optional channel reduction
        self.out_channels = out_channels or self.feature_channels
        if out_channels and out_channels != self.feature_channels:
            self.channel_adapter = nn.Sequential(
                nn.Conv2d(self.feature_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        else:
            self.channel_adapter = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
        
        Returns:
            Feature map of shape (B, out_channels, H', W')
        """
        features = self.features(x)
        features = self.channel_adapter(features)
        return features
    
    def get_output_shape(self, input_size: Tuple[int, int] = (224, 224)) -> Tuple[int, int, int]:
        """Get output feature map shape"""
        # For 224x224 input, output is 7x7
        h, w = input_size[0] // 32, input_size[1] // 32
        return (self.out_channels, h, w)


class ResNetBackbone(nn.Module):
    """
    ResNet-50 backbone (alternative to DenseNet).
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        out_channels: Optional[int] = None,
    ):
        super().__init__()
        
        if pretrained:
            weights = models.ResNet50_Weights.IMAGENET1K_V2
            resnet = models.resnet50(weights=weights)
        else:
            resnet = models.resnet50(weights=None)
        
        # Remove avgpool and fc
        self.features = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        )
        self.feature_channels = 2048
        
        self.out_channels = out_channels or self.feature_channels
        if out_channels and out_channels != self.feature_channels:
            self.channel_adapter = nn.Sequential(
                nn.Conv2d(self.feature_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        else:
            self.channel_adapter = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        features = self.channel_adapter(features)
        return features
    
    def get_output_shape(self, input_size: Tuple[int, int] = (224, 224)) -> Tuple[int, int, int]:
        h, w = input_size[0] // 32, input_size[1] // 32
        return (self.out_channels, h, w)


def get_backbone(
    name: str = "densenet121",
    pretrained: bool = True,
    out_channels: Optional[int] = None,
) -> nn.Module:
    """
    Get backbone network by name.
    
    Args:
        name: Backbone name ('densenet121' or 'resnet50')
        pretrained: Use pretrained weights
        out_channels: Output channels (None to keep original)
    
    Returns:
        Backbone module
    """
    name = name.lower()
    
    if name in ['densenet121', 'densenet', 'dense']:
        return DenseNetBackbone(pretrained=pretrained, out_channels=out_channels)
    elif name in ['resnet50', 'resnet', 'res']:
        return ResNetBackbone(pretrained=pretrained, out_channels=out_channels)
    else:
        raise ValueError(f"Unknown backbone: {name}. Choose 'densenet121' or 'resnet50'.")
