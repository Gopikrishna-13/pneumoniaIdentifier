"""
evaluate.py — Full evaluation suite for the Pneumonia Detection model.

Outputs:
  • Console  : classification report + AUC
  • model/   : confusion_matrix.png, roc_curve.png
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
)

from data_loader import get_dataloaders
from model import get_model

# ─────────────── Setup ────────────────────────────────────────────
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "../model/pneumonia_model.pth"
DATA_DIR   = "../data"
CLASSES    = ["Normal", "Pneumonia"]
os.makedirs("../model", exist_ok=True)

# ─────────────── Load model ───────────────────────────────────────
_, val_loader = get_dataloaders(DATA_DIR)

model = get_model()
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# ─────────────── Inference ───────────────────────────────────────
all_preds  = []
all_labels = []
all_probs  = []   # softmax probabilities for class 1 (Pneumonia)

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(DEVICE)
        outputs = model(images)
        probs   = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())   # P(Pneumonia)

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs  = np.array(all_probs)

# ─────────────── Console report ──────────────────────────────────
print("=" * 55)
print("Classification Report")
print("=" * 55)
print(classification_report(all_labels, all_preds, target_names=CLASSES))

auc = roc_auc_score(all_labels, all_probs)
print(f"ROC-AUC Score : {auc:.4f}")
print("=" * 55)

# ─────────────── Confusion matrix plot ───────────────────────────
cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")
plt.tight_layout()
plt.savefig("../model/confusion_matrix.png", dpi=150)
print("📊  Confusion matrix saved → model/confusion_matrix.png")

# ─────────────── ROC curve plot ──────────────────────────────────
fpr, tpr, _ = roc_curve(all_labels, all_probs)
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Pneumonia Detection")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("../model/roc_curve.png", dpi=150)
print("📊  ROC curve saved → model/roc_curve.png")
