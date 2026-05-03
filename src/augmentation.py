"""
Data Augmentation Pipeline
============================

Specialized augmentation strategies for thin-section petrographic images.
Includes geometric, colour, and elastic deformation transforms.

Author: David Rocha
"""

import numpy as np
from typing import List, Tuple

try:
    from torchvision import transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class PetrographicAugmentation:
    """
    Augmentation strategies tailored for petrographic thin-section images.

    Key considerations:
    - Thin sections are viewed under microscope → rotation-invariant
    - Colour is critical for mineral identification → careful colour jitter
    - Scale can vary between microscope objectives → multi-scale crops
    """

    @staticmethod
    def light_augmentation(image_size: int = 224) -> "transforms.Compose":
        """Minimal augmentation — good for initial training."""
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @staticmethod
    def standard_augmentation(image_size: int = 224) -> "transforms.Compose":
        """Standard augmentation pipeline for training."""
        return transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=180),  # Full rotation invariance
            transforms.ColorJitter(brightness=0.15, contrast=0.15,
                                   saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @staticmethod
    def heavy_augmentation(image_size: int = 224) -> "transforms.Compose":
        """Aggressive augmentation for small datasets."""
        return transforms.Compose([
            transforms.Resize((image_size + 64, image_size + 64)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=180),
            transforms.ColorJitter(brightness=0.25, contrast=0.25,
                                   saturation=0.15, hue=0.03),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1),
                                    scale=(0.85, 1.15)),
            transforms.RandomGrayscale(p=0.05),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
        ])

    @staticmethod
    def test_time_augmentation(image_size: int = 224, n_augments: int = 5) -> list:
        """
        Generate multiple augmented versions for test-time augmentation (TTA).

        Averages predictions across augmented versions for improved accuracy.
        """
        augments = [
            transforms.Compose([  # Original
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]),
            transforms.Compose([  # Horizontal flip
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]),
            transforms.Compose([  # Vertical flip
                transforms.Resize((image_size, image_size)),
                transforms.RandomVerticalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]),
            transforms.Compose([  # 90° rotation
                transforms.Resize((image_size, image_size)),
                transforms.RandomRotation(degrees=(90, 90)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]),
            transforms.Compose([  # Slight zoom
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]),
        ]
        return augments[:n_augments]

    @staticmethod
    def describe() -> str:
        """Describe the augmentation strategy rationale."""
        return """
Petrographic Augmentation Rationale:

1. ROTATION (0-360°): Thin sections have no preferred orientation under
   the microscope. Full rotation invariance is geologically valid.

2. FLIP (H + V): Mirror images represent valid mineral textures.
   Crystallographic symmetry supports this augmentation.

3. COLOUR JITTER (conservative): Mineral colour is diagnostic
   (e.g., plagioclase vs K-feldspar). Excessive colour changes
   could confuse mineral identification. Keep hue shift < 0.03.

4. SCALE (crop + resize): Different microscope objectives (4x, 10x, 40x)
   produce different scales. Multi-scale crops simulate this.

5. ELASTIC DEFORMATION (optional): Can simulate slight focus variations
   and sample preparation artifacts. Use sparingly.

6. NO EXTREME COLOUR SHIFTS: Unlike natural images, petrographic colour
   carries mineralogical information. Avoid aggressive hue changes.
"""
