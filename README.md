# efficientnetv2-playing-cards-classifier

> 53-class playing card classifier using EfficientNetV2B0 — transfer learning + gradual fine-tuning pipeline achieving **78.5% Top-1** and **95.5% Top-5** accuracy on 7.6K images.

---

## Results

| Phase | Test Accuracy | Top-5 Accuracy | Test Loss |
|---|---|---|---|
| Phase 1 — Frozen Base | 69.81% | 92.08% | 1.026 |
| Fine-tune v1 (15 epochs) | 74.34% | 93.21% | 0.890 |
| Fine-tune v2 (15 epochs) | 75.85% | 94.34% | 0.817 |
| **Fine-tune v3 (30 epochs)** | **77.74%** | **95.47%** | **0.734** |

**+7.93% Top-1 gain** from frozen baseline to final model.

![Training History](assets/training_history.png)

---

## Architecture

```
Input (224×224×3)
    → EfficientNetV2B0 (pretrained on ImageNet, include_preprocessing=True)
    → GlobalAveragePooling2D
    → Dropout(0.2)
    → Dense(53, dtype='float32')
```

Key design decisions:
- **Minimal head** — follows the *Less is More* principle (Kornblith et al., 2019); EfficientNetV2B0 already contains internal Dropout and produces well-normalized features
- **`include_preprocessing=True`** — rescaling delegated to the model internally
- **`from_logits=True`** — numerically stable loss computation
- **`dtype='float32'` on output layer** — required for mixed precision (`mixed_float16`) stability

---

## Training Strategy

### Phase 1 — Feature Extraction
- Backbone fully **frozen**
- Only the classification head is trained
- LR: `1e-3`, up to 50 epochs with EarlyStopping

### Phase 2 — Gradual Fine-Tuning
- Top **30 layers** of backbone unfrozen
- All `BatchNormalization` layers remain **frozen** to preserve pretrained statistics
- LR: `1e-5` (100× reduction to prevent catastrophic forgetting)
- `ReduceLROnPlateau` stepped LR down to `5e-6` near convergence
- 3 rounds of continued training (v1 → v2 → v3, 60 epochs total)

### Callbacks
| Callback | Config |
|---|---|
| `ModelCheckpoint` | saves best `val_loss`, `.keras` format |
| `ReduceLROnPlateau` | factor=0.5, patience=5, min_lr=1e-7 |
| `EarlyStopping` | patience=10, restore_best_weights=True |

---

## Dataset

[Cards Image Dataset — Classification](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification)

- **53 classes** (standard playing cards)
- **~7,648 images** total
- Pre-split into train / validation / test directories
- Nearly balanced distribution (~144 images/class)

---

## Run the Notebook

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/mazen0x/efficientnetv2b0-transfer-learning-fine-tuning)

```bash
pip install -r requirements.txt
```

---

## Limitations

- **Small dataset** — 7.6K images across 53 classes creates a performance ceiling around 75–78%; the train/test accuracy gap (~17%) reflects residual overfitting
- **Single backbone** — only EfficientNetV2B0 was evaluated; larger variants (V2-S, V2-M) or alternative architectures (ConvNeXt, ViT) may yield higher accuracy
- **No data augmentation** — adding RandAugment / MixUp / CutMix is the most direct path to pushing past 80%

---

## Future Work

- [ ] Data augmentation (RandAugment, MixUp, CutMix)
- [ ] Grad-CAM visualizations for model interpretability
- [ ] Benchmark against EfficientNetV2-S and ConvNeXt-Small
- [ ] Ensemble predictions across multiple fine-tuned checkpoints

---

## Tech Stack

`Python` · `TensorFlow / Keras` · `EfficientNetV2B0` · `scikit-learn` · `NumPy` · `Matplotlib` · `Seaborn`

---

## References

- Tan, M., & Le, Q. V. (2021). [EfficientNetV2: Smaller Models and Faster Training](https://arxiv.org/abs/2104.00298). *ICML 2021.*
- Kornblith, S., et al. (2019). [Do Better ImageNet Models Transfer Better?](https://arxiv.org/abs/1805.08974). *CVPR 2019.*
