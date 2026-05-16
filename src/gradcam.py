"""
gradcam.py — Gradient-weighted Class Activation Mapping for ResNet18

Usage:
    cam = GradCAM(model, target_layer=model.layer4[-1])
    heatmap = cam(input_tensor)          # numpy array (H, W) in [0, 1]
    overlay = cam.overlay(pil_image, heatmap)   # PIL Image with heatmap
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.cm as cm


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self._activations = None
        self._gradients   = None
        self._hooks = []
        self._register_hooks()

    # ── Hook registration ────────────────────────────────────────────
    def _register_hooks(self):
        def fwd_hook(module, input, output):
            self._activations = output.detach()

        def bwd_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._hooks.append(
            self.target_layer.register_forward_hook(fwd_hook)
        )
        self._hooks.append(
            self.target_layer.register_full_backward_hook(bwd_hook)
        )

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ── Main call ────────────────────────────────────────────────────
    def __call__(self, input_tensor, class_idx=None):
        """
        Args:
            input_tensor : (1, C, H, W) tensor on the same device as model
            class_idx    : which class to explain; None → argmax (predicted)

        Returns:
            heatmap : numpy array (H, W) normalised to [0, 1]
        """
        self.model.eval()
        self.model.zero_grad()

        output = self.model(input_tensor)           # forward
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Backward for the chosen class
        score = output[0, class_idx]
        score.backward()

        # Pool gradients across spatial dims → channel weights
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activation maps
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        # Normalise to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam  # (h, w)  —  h/w are feature-map dims (e.g. 7×7 for ResNet18)

    # ── Overlay helper ───────────────────────────────────────────────
    @staticmethod
    def overlay(pil_image, heatmap, alpha=0.45, colormap="jet"):
        """
        Blend a (H, W) heatmap onto a PIL image.

        Returns:
            PIL Image (RGB)
        """
        w, h = pil_image.size

        # Upsample heatmap to image size
        heatmap_resized = np.uint8(
            Image.fromarray(np.uint8(heatmap * 255))
                 .resize((w, h), Image.BILINEAR)
        )

        # Apply colormap
        cmap      = cm.get_cmap(colormap)
        heatmap_c = np.uint8(cmap(heatmap_resized / 255.0) * 255)[..., :3]  # RGB
        heatmap_p = Image.fromarray(heatmap_c)

        # Blend
        base  = pil_image.convert("RGB")
        blend = Image.blend(base, heatmap_p, alpha=alpha)
        return blend
