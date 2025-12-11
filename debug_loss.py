"""
Diagnostic script to analyze loss components
"""
import sys
sys.path.insert(0, '.')

import torch
from config import get_config
from data import create_dataloaders
from models import create_model
from models.text_encoder import TextEncoder, ConceptEmbeddings
from losses import create_loss_fn
from utils import get_device

print("Loading components...")
config = get_config()
device = get_device(config.training.device)

# Create model
model = create_model(config).to(device)

# Create data loader (small sample)
from data.dataset import MIMICCXRDataset, DemoDataset
from data.preprocessing import get_eval_transform
from torch.utils.data import DataLoader

try:
    dataset = MIMICCXRDataset(split="train", transform=get_eval_transform(config), max_samples=100)
except:
    dataset = DemoDataset(num_samples=100)

loader = DataLoader(dataset, batch_size=8, shuffle=False)

# Create text embeddings
try:
    text_encoder = TextEncoder(config.model.text_encoder, freeze=True).to(device)
    concept_emb = ConceptEmbeddings(config.data.pathology_descriptions, text_encoder, device)
    concept_vectors = concept_emb.embeddings
except Exception as e:
    print(f"Could not load text encoder: {e}")
    concept_vectors = None

# Create loss function
loss_fn = create_loss_fn(config)

print("\nAnalyzing loss components on one batch...")
print("="*60)

# Get one batch
batch = next(iter(loader))
images, labels, texts, _ = batch
images = images.to(device)
labels = labels.to(device)

# Forward pass
model.eval()
with torch.no_grad():
    outputs = model(images)
    
    # Print output statistics
    print(f"\nModel outputs:")
    print(f"  Logits: mean={outputs['logits'].mean():.4f}, std={outputs['logits'].std():.4f}")
    print(f"  Prototype similarities: mean={outputs['prototype_similarities'].mean():.4f}, std={outputs['prototype_similarities'].std():.4f}")
    
    # Convert to distances
    similarities = outputs['prototype_similarities']
    min_distances = torch.exp(-similarities)
    print(f"  Min distances (exp(-sim)): mean={min_distances.mean():.4f}, std={min_distances.std():.4f}")
    
    # Compute loss with breakdown
    loss, loss_dict = loss_fn(outputs, labels, model, concept_vectors, include_semantic=True)
    
    print(f"\nLoss breakdown:")
    print(f"  Cross-entropy loss (CE):     {loss_dict['ce']:.4f} × {config.loss.lambda_ce} = {loss_dict['ce'] * config.loss.lambda_ce:.4f}")
    print(f"  Cluster loss:                {loss_dict['cluster']:.4f} × {config.loss.lambda_clst} = {loss_dict['cluster'] * config.loss.lambda_clst:.4f}")
    print(f"  Separation loss:             {loss_dict['separation']:.4f} × {config.loss.lambda_sep} = {loss_dict['separation'] * config.loss.lambda_sep:.4f}")
    print(f"  Semantic consistency loss:   {loss_dict['semantic']:.4f} × {config.loss.lambda_sem} = {loss_dict['semantic'] * config.loss.lambda_sem:.4f}")
    print(f"  L1 regularization:           {loss_dict['l1']:.4f} × {config.loss.lambda_l1} = {loss_dict['l1'] * config.loss.lambda_l1:.6f}")
    print(f"  -------------------------------------------------------")
    print(f"  TOTAL LOSS:                  {loss_dict['total']:.4f}")
    
    # Check label distribution
    print(f"\nLabel statistics:")
    print(f"  Labels per sample: {labels.sum(dim=1).mean():.1f}")
    print(f"  Non-zero labels: {(labels > 0).sum().item()} / {labels.numel()}")
