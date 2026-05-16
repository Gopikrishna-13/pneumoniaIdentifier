"""
train.py
1. Trains ResNet18 (with partial unfreezing, LR scheduling, early stopping)
2. Extracts ResNet18 features from train/val sets
3. Trains 5 ML classifiers on those features
4. Saves training curves
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader       import get_dataloaders
from model             import get_model, count_trainable_params
from feature_extractor import FeatureExtractor
from ml_classifier     import train_ml_classifiers

# ─────────────────────────── Config ─────────────────────────────────
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR   = "../data"
MODEL_PATH = "../model/pneumonia_model.pth"
NUM_EPOCHS = 20
PATIENCE   = 5

os.makedirs("../model", exist_ok=True)
print(f"Device: {DEVICE}\n")

# ─────────────────────────── Data ───────────────────────────────────
train_loader, val_loader = get_dataloaders(DATA_DIR)

# ─────────────────────────── Model ──────────────────────────────────
model = get_model(num_classes=2, unfreeze_last_n_layers=1)
model = model.to(DEVICE)
count_trainable_params(model)

# ─────────────────────────── Training setup ──────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3, weight_decay=1e-4
)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=3
)

# ─────────────────────────── Training loop ───────────────────────────
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_acc     = 0.0
patience_counter = 0

for epoch in range(NUM_EPOCHS):

    # Train
    model.train()
    t_loss, t_correct, t_total = 0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        t_loss    += loss.item()
        _, preds   = torch.max(outputs, 1)
        t_correct += (preds == labels).sum().item()
        t_total   += labels.size(0)

    train_acc = t_correct / t_total

    # Validate
    model.eval()
    v_loss, v_correct, v_total = 0, 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            v_loss    += loss.item()
            _, preds   = torch.max(outputs, 1)
            v_correct += (preds == labels).sum().item()
            v_total   += labels.size(0)

    val_acc = v_correct / v_total
    scheduler.step(val_acc)

    history["train_loss"].append(t_loss / len(train_loader))
    history["train_acc"].append(train_acc)
    history["val_loss"].append(v_loss / len(val_loader))
    history["val_acc"].append(val_acc)

    print(f"Epoch [{epoch+1:02d}/{NUM_EPOCHS}]  "
          f"Train Loss: {t_loss/len(train_loader):.4f}  Acc: {train_acc:.4f}  |  "
          f"Val Loss: {v_loss/len(val_loader):.4f}  Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"  💾  Best model saved  (val_acc={val_acc:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"\n  Early stopping after epoch {epoch+1}.")
            break

print(f"\nResNet18 training complete!  Best val accuracy: {best_val_acc:.4f}")

# Training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history["train_loss"], label="Train Loss")
ax1.plot(history["val_loss"],   label="Val Loss")
ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend()
ax2.plot(history["train_acc"], label="Train Acc")
ax2.plot(history["val_acc"],   label="Val Acc")
ax2.set_title("Accuracy"); ax2.set_xlabel("Epoch"); ax2.legend()
plt.tight_layout()
plt.savefig("../model/training_curves.png", dpi=150)
print("Training curves saved.")

# ML Classifiers
print("\n" + "="*55)
print("  Extracting ResNet18 features for ML classifiers...")
print("="*55)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

extractor = FeatureExtractor(model, DEVICE)

print("Extracting train features...")
train_feats, train_labels = extractor.extract(train_loader)

print("Extracting val features...")
val_feats, val_labels = extractor.extract(val_loader)

print(f"Feature shape: {train_feats.shape}")

train_ml_classifiers(train_feats, train_labels, val_feats, val_labels)

print("\nAll done! Models saved in ../model/")
print("Run: streamlit run ../app.py")
