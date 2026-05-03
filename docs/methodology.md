# Methodology

## Transfer Learning for Petrographic Classification

### Why Transfer Learning?
Petrographic datasets are typically small (hundreds to low thousands).
Transfer learning leverages features learned from ImageNet (millions of images)
and adapts them to geological textures. Low-level features (edges, textures)
transfer well; high-level features are retrained for rock classification.

### Architecture
1. **Backbone**: ResNet50 or EfficientNet-B0 (ImageNet pre-trained)
2. **Feature extraction**: Freeze backbone, train custom head
3. **Fine-tuning**: Gradually unfreeze layers for domain adaptation
4. **Custom head**: GlobalAvgPool → Dropout → Dense(256) → Dense(n_classes)

### Augmentation Strategy
Petrographic images are rotation-invariant (no preferred orientation).
Colour jitter is kept conservative since mineral colour is diagnostic.
See `src/augmentation.py` for detailed rationale.

### Evaluation
- Confusion matrix for inter-class error analysis
- Per-class precision/recall/F1
- Grad-CAM for interpretability (verifying mineralogical focus)

### References
1. Selvaraju et al. (2017) — Grad-CAM
2. He et al. (2016) — Deep Residual Learning
3. Tan & Le (2019) — EfficientNet
4. Lima et al. (2019) — CNN for petrographic classification
