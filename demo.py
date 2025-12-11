"""
SCP-Net Demo Script
===================
Demonstrate model prediction and interpretation
"""

import argparse
import os
import sys

import torch
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from data.preprocessing import MedicalImageTransform
from models import SCPNet, create_model
from evaluation.visualization import visualize_prediction, create_explanation_text
from utils import get_device


def demo_single_image(model, image_path, config, device):
    """Run demo on a single image"""
    
    # Load and preprocess image
    transform = MedicalImageTransform(
        size=config.model.input_size,
        mean=config.data.mean,
        std=config.data.std,
        is_training=False,
    )
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image)
    
    # Generate visualization
    result = visualize_prediction(
        model=model,
        image=image_tensor,
        class_names=config.data.pathology_labels,
        device=device,
        top_k=3,
        save_path=os.path.join(config.paths.visualization_dir, 'demo_output.png'),
    )
    
    # Generate explanation
    explanation = create_explanation_text(
        predictions=result['predictions'],
        top_prototypes=result['visualizations'],
    )
    
    print("\n" + "="*50)
    print("SCP-Net Prediction")
    print("="*50)
    print(explanation)
    
    return result


def demo_synthetic():
    """Demo with synthetic data (no real images needed)"""
    
    print("\n" + "="*50)
    print("SCP-Net Demo (Synthetic Data)")
    print("="*50)
    
    config = get_config()
    device = get_device('cuda')
    
    # Create model
    print("\nCreating SCP-Net model...")
    model = create_model(config)
    model = model.to(device)
    model.eval()
    
    # Test with random input
    print("\nTesting forward pass...")
    x = torch.randn(1, 3, 224, 224).to(device)
    
    with torch.no_grad():
        outputs = model(x, return_activations=True)
    
    print(f"✓ Input shape: {x.shape}")
    print(f"✓ Logits shape: {outputs['logits'].shape}")
    print(f"✓ Prototype similarities shape: {outputs['prototype_similarities'].shape}")
    print(f"✓ Activation maps shape: {outputs['activation_maps'].shape}")
    
    # Show predictions
    probs = torch.sigmoid(outputs['logits'][0])
    top_probs, top_indices = probs.topk(3)
    
    print("\nTop predictions (random weights):")
    for prob, idx in zip(top_probs, top_indices):
        class_name = config.data.pathology_labels[idx]
        print(f"  {class_name}: {prob.item():.2%}")
    
    # Test prototype projections
    print("\nTesting prototype projections...")
    projected = model.get_prototype_projections()
    print(f"✓ Projected prototypes shape: {projected.shape}")
    
    print("\n" + "="*50)
    print("Demo completed successfully!")
    print("="*50)
    
    return True


def test_components():
    """Test all model components"""
    print("\nTesting SCP-Net Components...")
    print("="*50)
    
    # Test imports
    try:
        from config import Config, get_config
        print("✓ Config module")
    except ImportError as e:
        print(f"✗ Config module: {e}")
        return False
    
    try:
        from data import MIMICCXRDataset, DemoDataset
        print("✓ Data module")
    except ImportError as e:
        print(f"✗ Data module: {e}")
        return False
    
    try:
        from models import SCPNet, DenseNetBackbone, PrototypeLayer
        print("✓ Models module")
    except ImportError as e:
        print(f"✗ Models module: {e}")
        return False
    
    try:
        from losses import TotalLoss, SemanticConsistencyLoss
        print("✓ Losses module")
    except ImportError as e:
        print(f"✗ Losses module: {e}")
        return False
    
    try:
        from training import SCPNetTrainer
        print("✓ Training module")
    except ImportError as e:
        print(f"✗ Training module: {e}")
        return False
    
    try:
        from evaluation import evaluate_model, visualize_prediction
        print("✓ Evaluation module")
    except ImportError as e:
        print(f"✗ Evaluation module: {e}")
        return False
    
    print("\nAll components loaded successfully!")
    return True


def main(args):
    """Main demo function"""
    
    if args.test:
        # Run component tests
        success = test_components()
        if success:
            demo_synthetic()
        return
    
    if args.image:
        # Demo with real image
        config = get_config()
        device = get_device(args.device)
        
        model = create_model(config)
        
        if args.checkpoint and os.path.exists(args.checkpoint):
            checkpoint = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        model = model.to(device)
        model.eval()
        
        demo_single_image(model, args.image, config, device)
    else:
        # Synthetic demo
        demo_synthetic()


def parse_args():
    parser = argparse.ArgumentParser(description='SCP-Net Demo')
    
    parser.add_argument('--image', type=str, default=None,
                        help='Path to input image')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    parser.add_argument('--test', action='store_true',
                        help='Run component tests')
    
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    main(args)
