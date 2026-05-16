"""
feature_extractor.py
Extracts 512-dim feature vectors from ResNet18's penultimate layer
for use by the ML classifiers.
"""

import torch
import torch.nn as nn
import numpy as np
from torchvision import models


class FeatureExtractor:
    """
    Wraps a trained ResNet18 and exposes the 512-d vector
    just before the final linear layer.
    """

    def __init__(self, model, device):
        self.device = device
        # Remove the final FC layer → output is (B, 512)
        self.backbone = nn.Sequential(*list(model.children())[:-1])
        self.backbone.to(device)
        self.backbone.eval()

    @torch.no_grad()
    def extract(self, dataloader):
        """
        Runs the entire dataloader through the backbone.

        Returns:
            features : np.ndarray  (N, 512)
            labels   : np.ndarray  (N,)
        """
        all_features = []
        all_labels   = []

        for images, labels in dataloader:
            images = images.to(self.device)
            feats  = self.backbone(images)          # (B, 512, 1, 1)
            feats  = feats.squeeze(-1).squeeze(-1)  # (B, 512)
            all_features.append(feats.cpu().numpy())
            all_labels.append(labels.numpy())

        return np.vstack(all_features), np.concatenate(all_labels)

    @torch.no_grad()
    def extract_single(self, img_tensor):
        """
        Extract features from a single (1, C, H, W) tensor.

        Returns:
            np.ndarray of shape (1, 512)
        """
        img_tensor = img_tensor.to(self.device)
        feats = self.backbone(img_tensor)           # (1, 512, 1, 1)
        feats = feats.squeeze(-1).squeeze(-1)       # (1, 512)
        return feats.cpu().numpy()
