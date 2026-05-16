# 🫁 Pneumonia Detection from Chest X-Ray

ResNet18-based binary classifier (Normal vs Pneumonia) with Grad-CAM explainability,
confidence scores, ROC-AUC evaluation, and a Streamlit web app.

---

## Project structure

```
pneumonia-detection/
├── app.py                  # Streamlit UI
├── requirements.txt
├── model/
│   └── pneumonia_model.pth # trained weights (after running train.py)
│   └── training_curves.png # loss & accuracy plots
│   └── confusion_matrix.png
│   └── roc_curve.png
├── data/
│   └── train/
│       ├── NORMAL/
│       └── PNEUMONIA/
└── src/
    ├── model.py            # ResNet18 definition (with partial unfreezing)
    ├── data_loader.py      # DataLoaders with separate train/val augmentation
    ├── train.py            # Training loop (LR scheduler + early stopping)
    ├── evaluate.py         # Full eval: report, confusion matrix, ROC-AUC
    ├── gradcam.py          # Grad-CAM implementation
    └── test_data.py        # Quick sanity-check for data pipeline
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Dataset

Download the **Chest X-Ray Images (Pneumonia)** dataset from Kaggle:
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Place the `train/` folder inside `data/`:
```
data/train/NORMAL/      ← normal chest X-rays
data/train/PNEUMONIA/   ← pneumonia X-rays
```

---

## Train

```bash
cd src
python train.py
```

Key improvements over the baseline:
- **Partial unfreezing**: `layer4` of ResNet18 is fine-tuned (not just the head)
- **Dropout** added to the classifier head to reduce overfitting
- **ReduceLROnPlateau** scheduler — halves LR when val accuracy stalls
- **Early stopping** — stops after 5 epochs without improvement
- **Training curves** saved to `model/training_curves.png`

---

## Evaluate

```bash
cd src
python evaluate.py
```

Outputs:
- Classification report (precision, recall, F1 per class)
- ROC-AUC score
- `model/confusion_matrix.png`
- `model/roc_curve.png`

---

## Run the app

```bash
streamlit run app.py
```

### App features
| Feature | Details |
|---|---|
| Upload | JPG / PNG / JPEG |
| Prediction | Normal or Pneumonia with confidence % |
| Grad-CAM | Heatmap overlay highlighting decision regions |
| Probability bars | Per-class softmax probabilities |
| Download | Save Grad-CAM overlay as PNG |

---

## What is Grad-CAM?

Gradient-weighted Class Activation Mapping (Grad-CAM) uses the gradients of the
predicted class flowing into the final convolutional layer to produce a coarse
localization map of the regions that most influenced the decision. Warmer colours
(red/yellow) = more important regions.

---

## Disclaimer

This tool is for **educational and research purposes only**.
It is not a certified medical device and must not replace professional diagnosis.
