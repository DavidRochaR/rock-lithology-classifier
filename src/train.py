"""
Training Pipeline
==================

Training loop with early stopping, learning rate scheduling,
and experiment tracking for lithology classification.

Author: David Rocha
"""

import numpy as np
import os
import time
from typing import Optional

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class Trainer:
    """Training pipeline with early stopping and LR scheduling."""

    def __init__(self, model, train_loader, val_loader,
                 learning_rate: float = 1e-3,
                 weight_decay: float = 1e-4,
                 patience: int = 10,
                 save_dir: str = "models"):
        """
        Parameters
        ----------
        model : LithologyClassifier
            Model instance.
        train_loader : DataLoader
            Training data loader.
        val_loader : DataLoader
            Validation data loader.
        learning_rate : float
            Initial learning rate.
        patience : int
            Early stopping patience (epochs without improvement).
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required")

        self.model = model.model
        self.device = model.device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.save_dir = save_dir
        self.patience = patience

        os.makedirs(save_dir, exist_ok=True)

        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=learning_rate, weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=5
        )

        self.history = {"train_loss": [], "val_loss": [],
                        "train_acc": [], "val_acc": [], "lr": []}

    def train_epoch(self) -> dict:
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in self.train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        return {
            "loss": running_loss / total,
            "accuracy": correct / total,
        }

    def validate(self) -> dict:
        """Run validation."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        return {
            "loss": running_loss / total,
            "accuracy": correct / total,
        }

    def fit(self, epochs: int = 50, verbose: bool = True) -> dict:
        """
        Full training loop with early stopping.

        Returns
        -------
        dict with training history.
        """
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            start = time.time()

            train_metrics = self.train_epoch()
            val_metrics = self.validate()

            # Update scheduler
            self.scheduler.step(val_metrics["loss"])
            current_lr = self.optimizer.param_groups[0]["lr"]

            # Record history
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["val_acc"].append(val_metrics["accuracy"])
            self.history["lr"].append(current_lr)

            elapsed = time.time() - start

            if verbose:
                print(f"Epoch {epoch:>3d}/{epochs} | "
                      f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.3f} | "
                      f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.3f} | "
                      f"LR: {current_lr:.2e} | {elapsed:.1f}s")

            # Early stopping
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                patience_counter = 0
                torch.save(self.model.state_dict(),
                           os.path.join(self.save_dir, "best_model.pth"))
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"\nEarly stopping at epoch {epoch}")
                    break

        return self.history

    def get_training_summary(self) -> dict:
        """Summary of training run."""
        if not self.history["val_acc"]:
            return {"status": "Not trained yet"}

        return {
            "epochs_trained": len(self.history["train_loss"]),
            "best_val_accuracy": max(self.history["val_acc"]),
            "best_val_loss": min(self.history["val_loss"]),
            "final_train_accuracy": self.history["train_acc"][-1],
            "final_val_accuracy": self.history["val_acc"][-1],
            "final_learning_rate": self.history["lr"][-1],
        }
