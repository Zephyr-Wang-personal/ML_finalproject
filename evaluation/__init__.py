# Evaluation module
from .metrics import (
    compute_auc_roc,
    compute_f1_score,
    compute_semantic_consistency,
    compute_prototype_purity,
    evaluate_model
)
from .visualization import (
    generate_activation_map,
    overlay_heatmap,
    visualize_prediction,
    generate_prototype_gallery,
    create_explanation_text
)

__all__ = [
    "compute_auc_roc",
    "compute_f1_score",
    "compute_semantic_consistency",
    "compute_prototype_purity",
    "evaluate_model",
    "generate_activation_map",
    "overlay_heatmap",
    "visualize_prediction",
    "generate_prototype_gallery",
    "create_explanation_text"
]
