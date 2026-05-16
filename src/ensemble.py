"""
ensemble.py
Combines ResNet18 deep learning prediction with 5 ML classifiers
via weighted majority voting to produce a final ensemble result.
"""

import numpy as np

CLASSES = ["NORMAL", "PNEUMONIA"]

# How much each model's vote counts
# ResNet18 gets higher weight as it's the primary model
WEIGHTS = {
    "ResNet18":            3,
    "SVM":                 2,
    "Logistic Regression": 1,
    "Random Forest":       2,
    "KNN":                 1,
    "Naive Bayes":         1,
}


def ensemble_predict(resnet_probs, ml_votes):
    """
    Combine ResNet18 softmax probabilities with ML classifier votes
    using weighted majority voting.

    Args:
        resnet_probs : list/tensor [normal_prob, pneumonia_prob]  (0-1 range)
        ml_votes     : dict from ml_classifier.predict_all()
                       {name: {"label": str, "confidence": float}}

    Returns:
        result : dict with keys:
            final_label      : str   "NORMAL" or "PNEUMONIA"
            final_confidence : float (0-100)
            all_votes        : dict  {model: {label, confidence}}
            agreement        : str   "High" / "Moderate" / "Low"
            weighted_score   : float pneumonia weighted score
    """

    all_votes = {}

    # ── ResNet18 vote ────────────────────────────────────────────────
    resnet_pred_idx = int(np.argmax(resnet_probs))
    resnet_label    = CLASSES[resnet_pred_idx]
    resnet_conf     = float(resnet_probs[resnet_pred_idx]) * 100

    all_votes["ResNet18"] = {
        "label":      resnet_label,
        "confidence": round(resnet_conf, 2)
    }

    # ── ML votes ─────────────────────────────────────────────────────
    all_votes.update(ml_votes)

    # ── Weighted scoring ─────────────────────────────────────────────
    pneumonia_score = 0.0
    normal_score    = 0.0
    total_weight    = 0

    for model_name, vote in all_votes.items():
        w    = WEIGHTS.get(model_name, 1)
        conf = vote["confidence"] / 100.0   # back to 0-1
        if vote["label"] == "PNEUMONIA":
            pneumonia_score += w * conf
        else:
            normal_score    += w * conf
        total_weight += w

    # Normalize
    pneumonia_score /= total_weight
    normal_score    /= total_weight

    final_label = "PNEUMONIA" if pneumonia_score > normal_score else "NORMAL"
    final_conf  = max(pneumonia_score, normal_score) * 100

    # ── Agreement level ──────────────────────────────────────────────
    pneumonia_votes = sum(
        1 for v in all_votes.values() if v["label"] == "PNEUMONIA"
    )
    total_models = len(all_votes)
    agree_ratio  = pneumonia_votes / total_models

    if agree_ratio >= 5/6 or agree_ratio <= 1/6:
        agreement = "High"
    elif agree_ratio >= 4/6 or agree_ratio <= 2/6:
        agreement = "Moderate"
    else:
        agreement = "Low"

    return {
        "final_label":      final_label,
        "final_confidence": round(final_conf, 2),
        "all_votes":        all_votes,
        "agreement":        agreement,
        "weighted_score":   round(pneumonia_score * 100, 2),
    }
