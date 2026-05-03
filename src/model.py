"""
Model Architecture
===================

Transfer learning models for lithology classification:
ResNet50 and EfficientNet-B0 with custom classification heads.

Author: David Rocha
"""

import numpy as np
from typing import Optional, Tuple

try:
    import torch
    import torch.nn as nn
    from torchvision import models
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class LithologyClassifier:
    """
    CNN classifier for rock thin-section images using transfer learning.

    Supports:
    - ResNet50 (default): Good balance of accuracy and speed
    - EfficientNet-B0: Higher accuracy with fewer parameters
    """

    SUPPORTED_MODELS = {
        "resnet50": {
            "description": "ResNet50 — 25.6M params, proven architecture",
            "input_size": 224,
        },
        "efficientnet_b0": {
            "description": "EfficientNet-B0 — 5.3M params, efficient architecture",
            "input_size": 224,
        },
    }

    def __init__(self, model_name: str = "resnet50", n_classes: int = 8,
                 pretrained: bool = True, dropout: float = 0.3,
                 freeze_backbone: bool = True):
        """
        Parameters
        ----------
        model_name : str
            'resnet50' or 'efficientnet_b0'.
        n_classes : int
            Number of rock classes to classify.
        pretrained : bool
            Use ImageNet pre-trained weights.
        dropout : float
            Dropout rate in classification head.
        freeze_backbone : bool
            If True, freeze feature extractor weights (train only head).
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required. Install: pip install torch torchvision")

        self.model_name = model_name
        self.n_classes = n_classes
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = self._build_model(model_name, n_classes, pretrained,
                                        dropout, freeze_backbone)
        self.model = self.model.to(self.device)

    def _build_model(self, name: str, n_classes: int, pretrained: bool,
                     dropout: float, freeze: bool):
        """Build transfer learning model with custom head."""
        if name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            backbone = models.resnet50(weights=weights)

            if freeze:
                for param in backbone.parameters():
                    param.requires_grad = False

            # Replace classifier head
            in_features = backbone.fc.in_features
            backbone.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, 256),
                nn.ReLU(),
                nn.BatchNorm1d(256),
                nn.Dropout(dropout / 2),
                nn.Linear(256, n_classes),
            )
            return backbone

        elif name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            backbone = models.efficientnet_b0(weights=weights)

            if freeze:
                for param in backbone.features.parameters():
                    param.requires_grad = False

            in_features = backbone.classifier[1].in_features
            backbone.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, 256),
                nn.ReLU(),
                nn.BatchNorm1d(256),
                nn.Dropout(dropout / 2),
                nn.Linear(256, n_classes),
            )
            return backbone

        else:
            raise ValueError(f"Unknown model: {name}. Options: {list(self.SUPPORTED_MODELS)}")

    def predict(self, image_tensor: "torch.Tensor",
                class_names: list = None) -> Tuple[str, float]:
        """
        Predict rock type from preprocessed image tensor.

        Parameters
        ----------
        image_tensor : torch.Tensor
            4D tensor (1, C, H, W) from load_and_preprocess().
        class_names : list, optional
            Class name mapping.

        Returns
        -------
        tuple : (predicted_class, confidence)
        """
        from .data_loader import ROCK_CLASSES
        names = class_names or ROCK_CLASSES

        self.model.eval()
        with torch.no_grad():
            tensor = image_tensor.to(self.device)
            outputs = self.model(tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, idx = torch.max(probs, dim=1)

        return names[idx.item()], confidence.item()

    def predict_top_k(self, image_tensor: "torch.Tensor",
                       k: int = 3, class_names: list = None) -> list:
        """Return top-k predictions with confidence scores."""
        from .data_loader import ROCK_CLASSES
        names = class_names or ROCK_CLASSES

        self.model.eval()
        with torch.no_grad():
            tensor = image_tensor.to(self.device)
            outputs = self.model(tensor)
            probs = torch.softmax(outputs, dim=1)
            top_probs, top_idxs = torch.topk(probs, k, dim=1)

        results = []
        for prob, idx in zip(top_probs[0], top_idxs[0]):
            results.append({
                "class": names[idx.item()],
                "confidence": prob.item(),
            })
        return results

    def unfreeze_backbone(self, layers: int = None) -> None:
        """
        Unfreeze backbone layers for fine-tuning.

        Parameters
        ----------
        layers : int, optional
            Number of layers from the end to unfreeze. None = all.
        """
        if layers is None:
            for param in self.model.parameters():
                param.requires_grad = True
        else:
            params = list(self.model.parameters())
            for param in params[-layers:]:
                param.requires_grad = True

    def count_parameters(self) -> dict:
        """Count trainable and total parameters."""
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "frozen_params": total - trainable,
            "trainable_pct": trainable / total * 100,
        }

    def save_weights(self, path: str) -> None:
        """Save model weights."""
        torch.save(self.model.state_dict(), path)

    def load_weights(self, path: str) -> None:
        """Load model weights."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))

    def summary(self) -> dict:
        """Model summary."""
        params = self.count_parameters()
        return {
            "model_name": self.model_name,
            "n_classes": self.n_classes,
            "device": str(self.device),
            **params,
        }


if __name__ == "__main__":
    # Demo model creation (CPU only for demo)
    try:
        model = LithologyClassifier("resnet50", n_classes=8, pretrained=False)
        print("=== Model Summary ===")
        for k, v in model.summary().items():
            print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}")
    except ImportError as e:
        print(f"PyTorch not available: {e}")
        print("Install with: pip install torch torchvision")
