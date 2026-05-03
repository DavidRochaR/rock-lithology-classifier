"""
Grad-CAM Visualization
========================

Gradient-weighted Class Activation Mapping for model interpretability.
Shows which regions of thin-section images the CNN focuses on.

Reference: Selvaraju et al. (2017) — Grad-CAM: Visual Explanations
from Deep Networks via Gradient-based Localization.

Author: David Rocha
"""

import numpy as np
from typing import Optional

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class GradCAM:
    """
    Grad-CAM implementation for CNN interpretability.

    Computes heatmaps showing which spatial regions of the input
    image contribute most to a given class prediction.
    """

    def __init__(self, model, target_layer: str = None):
        """
        Parameters
        ----------
        model : LithologyClassifier
            Trained classifier.
        target_layer : str, optional
            Name of the layer to extract gradients from.
            Defaults to last conv layer.
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required")

        self.model = model.model
        self.device = model.device
        self.target_layer = self._get_target_layer(target_layer)
        self.gradients = None
        self.activations = None

        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _get_target_layer(self, name: Optional[str]):
        """Get the target layer for Grad-CAM."""
        if name:
            for n, m in self.model.named_modules():
                if n == name:
                    return m
            raise ValueError(f"Layer '{name}' not found")

        # Default: last conv layer
        last_conv = None
        for module in self.model.modules():
            if isinstance(module, torch.nn.Conv2d):
                last_conv = module
        if last_conv is None:
            raise ValueError("No Conv2d layer found")
        return last_conv

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image_tensor: "torch.Tensor",
                 target_class: int = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.

        Parameters
        ----------
        image_tensor : torch.Tensor
            Preprocessed image (1, C, H, W).
        target_class : int, optional
            Class to generate heatmap for. Defaults to predicted class.

        Returns
        -------
        np.ndarray : Heatmap (H, W) with values 0-1.
        """
        self.model.eval()
        image = image_tensor.to(self.device).requires_grad_(True)

        # Forward pass
        output = self.model(image)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass for target class
        self.model.zero_grad()
        output[0, target_class].backward()

        # Compute Grad-CAM
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # Global average pool
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)  # Only positive contributions

        # Resize to input image size
        cam = F.interpolate(cam, size=(image.shape[2], image.shape[3]),
                            mode="bilinear", align_corners=False)

        # Normalize to 0-1
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam

    @staticmethod
    def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray,
                        alpha: float = 0.4) -> np.ndarray:
        """
        Overlay Grad-CAM heatmap on original image.

        Parameters
        ----------
        image : np.ndarray
            Original image (H, W, 3), uint8.
        heatmap : np.ndarray
            Grad-CAM heatmap (H, W), float 0-1.
        alpha : float
            Blending factor.

        Returns
        -------
        np.ndarray : Blended image (H, W, 3), uint8.
        """
        import cv2

        # Apply colormap to heatmap
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap), cv2.COLORMAP_JET
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Resize heatmap to match image
        if heatmap_colored.shape[:2] != image.shape[:2]:
            heatmap_colored = cv2.resize(heatmap_colored,
                                          (image.shape[1], image.shape[0]))

        # Blend
        blended = np.uint8(alpha * heatmap_colored + (1 - alpha) * image)
        return blended
