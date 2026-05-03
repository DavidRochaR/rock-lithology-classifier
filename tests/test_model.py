"""Tests for model and data modules."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

def test_rock_classes():
    from data_loader import ROCK_CLASSES
    assert len(ROCK_CLASSES) == 8
    assert "granite" in ROCK_CLASSES
    assert "basalt" in ROCK_CLASSES

def test_synthetic_generator():
    from data_loader import SyntheticDataGenerator
    img = SyntheticDataGenerator.generate_image("granite", size=64, seed=42)
    assert img.shape == (64, 64, 3)
    assert img.dtype.name == "uint8"

def test_texture_params():
    from data_loader import SyntheticDataGenerator
    for rock_type in ["granite", "basalt", "sandstone", "shale"]:
        params = SyntheticDataGenerator.TEXTURE_PARAMS[rock_type]
        assert params["grain_size"][0] < params["grain_size"][1]

def test_model_info():
    from model import LithologyClassifier
    assert "resnet50" in LithologyClassifier.SUPPORTED_MODELS
    assert "efficientnet_b0" in LithologyClassifier.SUPPORTED_MODELS

if __name__ == "__main__":
    test_rock_classes()
    test_synthetic_generator()
    test_texture_params()
    test_model_info()
    print("All tests passed!")
