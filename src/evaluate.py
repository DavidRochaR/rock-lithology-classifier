"""
Model Evaluation
=================

Confusion matrix, per-class metrics, ROC curves, and error analysis.

Author: David Rocha
"""

import numpy as np
import pandas as pd
from typing import List, Optional

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score,
)


class ModelEvaluator:
    """Comprehensive model evaluation on test data."""

    def __init__(self, model, test_loader, class_names: List[str]):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required")

        self.model_obj = model
        self.model = model.model
        self.device = model.device
        self.test_loader = test_loader
        self.class_names = class_names
        self.y_true = []
        self.y_pred = []
        self.y_probs = []
        self._evaluated = False

    def run(self) -> None:
        """Run inference on test set."""
        self.model.eval()
        self.y_true, self.y_pred, self.y_probs = [], [], []

        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)

                self.y_true.extend(labels.cpu().numpy())
                self.y_pred.extend(predicted.cpu().numpy())
                self.y_probs.extend(probs.cpu().numpy())

        self.y_true = np.array(self.y_true)
        self.y_pred = np.array(self.y_pred)
        self.y_probs = np.array(self.y_probs)
        self._evaluated = True

    def accuracy(self) -> float:
        self._check()
        return accuracy_score(self.y_true, self.y_pred)

    def classification_report(self) -> str:
        self._check()
        return classification_report(
            self.y_true, self.y_pred,
            target_names=self.class_names, digits=3
        )

    def confusion_matrix(self) -> np.ndarray:
        self._check()
        return confusion_matrix(self.y_true, self.y_pred)

    def per_class_metrics(self) -> pd.DataFrame:
        """Per-class precision, recall, F1."""
        self._check()
        report = classification_report(
            self.y_true, self.y_pred,
            target_names=self.class_names,
            output_dict=True
        )
        rows = []
        for name in self.class_names:
            if name in report:
                rows.append({
                    "class": name,
                    "precision": report[name]["precision"],
                    "recall": report[name]["recall"],
                    "f1_score": report[name]["f1-score"],
                    "support": int(report[name]["support"]),
                })
        return pd.DataFrame(rows)

    def misclassified_samples(self) -> pd.DataFrame:
        """Identify misclassified samples for error analysis."""
        self._check()
        errors = []
        for i in range(len(self.y_true)):
            if self.y_true[i] != self.y_pred[i]:
                errors.append({
                    "index": i,
                    "true_class": self.class_names[self.y_true[i]],
                    "predicted_class": self.class_names[self.y_pred[i]],
                    "confidence": self.y_probs[i][self.y_pred[i]],
                    "true_class_prob": self.y_probs[i][self.y_true[i]],
                })
        return pd.DataFrame(errors)

    def summary(self) -> dict:
        self._check()
        return {
            "accuracy": self.accuracy(),
            "macro_f1": f1_score(self.y_true, self.y_pred, average="macro"),
            "weighted_f1": f1_score(self.y_true, self.y_pred, average="weighted"),
            "n_test_samples": len(self.y_true),
            "n_classes": len(self.class_names),
            "n_misclassified": (self.y_true != self.y_pred).sum(),
        }

    def _check(self):
        if not self._evaluated:
            raise ValueError("Run evaluate.run() first")
