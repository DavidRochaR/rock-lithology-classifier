"""
Data Loading & Preprocessing
==============================

Image loading, preprocessing, and dataset management for
thin-section petrographic images.

Author: David Rocha
"""

import numpy as np
import os
from typing import Tuple, Optional, List

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Standard ImageNet normalization (used with pre-trained models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Rock classes
ROCK_CLASSES = [
    "andesite", "basalt", "gneiss", "granite",
    "limestone", "marble", "sandstone", "shale",
]


def get_transforms(mode: str = "train", image_size: int = 224) -> "transforms.Compose":
    """
    Get image transforms for training or inference.

    Parameters
    ----------
    mode : str
        'train' — includes augmentation (flip, rotation, colour jitter)
        'val' or 'test' — resize and normalize only
    image_size : int
        Target image size (224 for ResNet/EfficientNet).
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch and torchvision required")

    if mode == "train":
        return transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=90),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.2, hue=0.05),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


def load_and_preprocess(image_path: str,
                        image_size: int = 224) -> "torch.Tensor":
    """
    Load and preprocess a single image for inference.

    Returns a 4D tensor (1, C, H, W) ready for model input.
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch required")

    transform = get_transforms("test", image_size)
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0)  # Add batch dimension
    return tensor


class RockDataset:
    """
    Rock thin-section image dataset.

    Expects directory structure:
        root/
        ├── granite/
        │   ├── img001.jpg
        │   └── ...
        ├── basalt/
        └── ...
    """

    def __init__(self, root_dir: str, mode: str = "train",
                 image_size: int = 224, classes: List[str] = None):
        """
        Parameters
        ----------
        root_dir : str
            Path to dataset root directory.
        mode : str
            'train', 'val', or 'test'.
        classes : list, optional
            Subset of classes to use. Defaults to all ROCK_CLASSES.
        """
        self.root_dir = root_dir
        self.mode = mode
        self.classes = classes or ROCK_CLASSES
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = get_transforms(mode, image_size) if TORCH_AVAILABLE else None
        self.samples = self._scan_directory()

    def _scan_directory(self) -> list:
        """Scan directory for image files organized by class."""
        samples = []
        valid_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

        for class_name in self.classes:
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            for fname in sorted(os.listdir(class_dir)):
                ext = os.path.splitext(fname)[1].lower()
                if ext in valid_extensions:
                    samples.append({
                        "path": os.path.join(class_dir, fname),
                        "class_name": class_name,
                        "class_idx": self.class_to_idx[class_name],
                    })

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        """Return (image_tensor, label) for PyTorch DataLoader."""
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required for __getitem__")

        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, sample["class_idx"]

    def class_distribution(self) -> dict:
        """Count samples per class."""
        dist = {}
        for s in self.samples:
            name = s["class_name"]
            dist[name] = dist.get(name, 0) + 1
        return dist

    def summary(self) -> dict:
        """Dataset summary statistics."""
        dist = self.class_distribution()
        return {
            "total_samples": len(self.samples),
            "n_classes": len(dist),
            "classes": list(dist.keys()),
            "class_counts": dist,
            "min_class_count": min(dist.values()) if dist else 0,
            "max_class_count": max(dist.values()) if dist else 0,
            "mode": self.mode,
        }


class SyntheticDataGenerator:
    """
    Generate synthetic thin-section-like images for demonstration.

    Creates simple geometric patterns that mimic mineral textures:
    - Granite: large irregular polygons (coarse grains)
    - Basalt: fine dots (aphanitic texture)
    - Sandstone: medium rounded shapes (clastic texture)
    - etc.
    """

    COLOR_PALETTES = {
        "granite": [(200, 180, 170), (160, 140, 130), (220, 200, 190), (140, 120, 110)],
        "basalt": [(60, 60, 70), (80, 80, 90), (50, 50, 60), (70, 70, 80)],
        "sandstone": [(210, 190, 150), (190, 170, 130), (230, 210, 170), (180, 160, 120)],
        "limestone": [(220, 220, 210), (200, 200, 190), (240, 240, 230), (210, 210, 200)],
        "shale": [(100, 100, 90), (120, 120, 110), (90, 90, 80), (110, 110, 100)],
        "marble": [(240, 240, 240), (230, 230, 235), (245, 240, 245), (235, 235, 240)],
        "gneiss": [(150, 140, 130), (170, 160, 150), (130, 120, 110), (160, 150, 140)],
        "andesite": [(140, 130, 120), (160, 150, 140), (120, 110, 100), (150, 140, 130)],
    }

    TEXTURE_PARAMS = {
        "granite": {"grain_size": (15, 40), "n_grains": (100, 200)},
        "basalt": {"grain_size": (2, 6), "n_grains": (800, 1500)},
        "sandstone": {"grain_size": (5, 15), "n_grains": (300, 500)},
        "limestone": {"grain_size": (8, 20), "n_grains": (200, 400)},
        "shale": {"grain_size": (1, 3), "n_grains": (1000, 2000)},
        "marble": {"grain_size": (20, 50), "n_grains": (50, 100)},
        "gneiss": {"grain_size": (10, 25), "n_grains": (150, 300)},
        "andesite": {"grain_size": (3, 10), "n_grains": (400, 700)},
    }

    @classmethod
    def generate_image(cls, rock_type: str, size: int = 224,
                       seed: int = None) -> np.ndarray:
        """Generate a single synthetic thin-section image."""
        if seed is not None:
            np.random.seed(seed)

        img = np.zeros((size, size, 3), dtype=np.uint8)
        palette = cls.COLOR_PALETTES[rock_type]
        params = cls.TEXTURE_PARAMS[rock_type]

        # Background
        bg_color = palette[0]
        img[:, :] = bg_color

        # Generate grains
        n_grains = np.random.randint(*params["n_grains"])
        for _ in range(n_grains):
            cx = np.random.randint(0, size)
            cy = np.random.randint(0, size)
            rx = np.random.randint(*params["grain_size"])
            ry = np.random.randint(*params["grain_size"])
            color = palette[np.random.randint(len(palette))]

            # Add variation
            color = tuple(min(255, max(0, c + np.random.randint(-20, 20))) for c in color)

            # Draw elliptical grain
            y, x = np.ogrid[-cy:size - cy, -cx:size - cx]
            mask = (x ** 2 / max(rx ** 2, 1) + y ** 2 / max(ry ** 2, 1)) <= 1
            img[mask] = color

        # Add noise
        noise = np.random.normal(0, 8, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        return img

    @classmethod
    def generate_dataset(cls, output_dir: str, n_per_class: int = 50,
                          size: int = 224, seed: int = 42) -> dict:
        """
        Generate a complete synthetic dataset.

        Parameters
        ----------
        output_dir : str
            Root directory for the dataset.
        n_per_class : int
            Number of images per class.
        size : int
            Image size in pixels.

        Returns
        -------
        dict with class counts and total.
        """
        np.random.seed(seed)
        counts = {}

        for rock_type in ROCK_CLASSES:
            class_dir = os.path.join(output_dir, rock_type)
            os.makedirs(class_dir, exist_ok=True)

            for i in range(n_per_class):
                img = cls.generate_image(rock_type, size, seed=seed + i)
                filepath = os.path.join(class_dir, f"{rock_type}_{i:04d}.png")

                # Save using PIL
                try:
                    from PIL import Image as PILImage
                    PILImage.fromarray(img).save(filepath)
                except ImportError:
                    # Fallback: save as raw numpy
                    np.save(filepath.replace(".png", ".npy"), img)

            counts[rock_type] = n_per_class

        return {"classes": len(counts), "per_class": n_per_class,
                "total": sum(counts.values()), "counts": counts}


if __name__ == "__main__":
    # Generate demo dataset
    gen = SyntheticDataGenerator()
    result = gen.generate_dataset("data/demo_dataset", n_per_class=10, size=224)
    print("=== Synthetic Dataset Generated ===")
    for k, v in result.items():
        print(f"  {k}: {v}")
