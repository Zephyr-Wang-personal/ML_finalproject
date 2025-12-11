"""
Debug script to verify CheXbert label extraction from MIMIC-CXR dataset
"""
import sys
sys.path.insert(0, '.')

from data.dataset import MIMICCXRDataset
from data.preprocessing import MedicalImageTransform
from data.chexbert_labeler import SimpleCheXbertLabeler
import torch

# Test labeler directly first
print("="*60)
print("Testing CheXbert-style Labeler")
print("="*60)

labeler = SimpleCheXbertLabeler()

test_reports = [
    "No acute cardiopulmonary process. The lungs are clear.",
    "There is a right lower lobe consolidation consistent with pneumonia.",
    "No pneumothorax or pleural effusion. Mild cardiomegaly noted.",
    "Bilateral pulmonary edema. Cannot rule out pneumonia.",
    "The lungs are clear. No consolidation, effusion, or pneumothorax.",
]

LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion",
    "Lung Opacity", "No Finding", "Pleural Effusion",
    "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices"
]

for report in test_reports:
    labels = labeler.extract_labels(report)
    active = [LABELS[i] for i in range(14) if labels[i] > 0]
    print(f"\nReport: {report[:60]}...")
    print(f"Labels: {active}")

# Now test on dataset
print("\n" + "="*60)
print("Testing on MIMIC-CXR Dataset")
print("="*60)

transform = MedicalImageTransform(is_training=False)
dataset = MIMICCXRDataset(split="train", transform=transform, max_samples=1000)

print(f"\nDataset size: {len(dataset)}")

# Check label distribution
label_counts = torch.zeros(14)
for i in range(len(dataset)):
    _, labels, _, _ = dataset[i]
    label_counts += labels

print("\nLabel Distribution (first 1000 samples)")
print("-"*50)
for i, name in enumerate(LABELS):
    count = int(label_counts[i].item())
    pct = count / len(dataset) * 100
    print(f"  {name:30s}: {count:5d} ({pct:5.1f}%)")

# Show sample extractions
print("\n" + "-"*50)
print("Sample label extractions:")
for i in range(3):
    sample = dataset.dataset[i]
    _, labels, _, _ = dataset[i]
    
    active_labels = [LABELS[j] for j in range(14) if labels[j] > 0]
    impression = sample.get('impression', '')[:80]
    print(f"\n--- Sample {i} ---")
    print(f"Impression: {impression}...")
    print(f"Extracted labels: {active_labels}")
