# PetSegNet 🐾

**Joint Pet Segmentation and Breed Classification using U-Net Architectures on the Oxford-IIIT Pet Dataset**

---

## Overview

PetSegNet is a deep learning project that simultaneously performs **binary foreground segmentation** (pet vs. background) and **37-class breed classification** on pet images, using a shared encoder-decoder U-Net backbone. Two architectures are implemented and compared:

- **Base U-Net + Classifier** — standard U-Net with a classification head attached at the bottleneck
- **Attention U-Net + Classifier** — same structure enhanced with attention gates at every decoder skip connection

Both models are trained end-to-end with a combined segmentation + classification loss on the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).

---

## Project Structure

```
PetSegNet/
├── g6-hhhhfgf7.ipynb          # Main training and evaluation notebook
├── best_base_unet_classifier.pth       # Saved weights — Base U-Net
├── best_attention_unet_classifier.pth  # Saved weights — Attention U-Net
└── README.md
```

---

## Dataset

**Oxford-IIIT Pet Dataset**

| Property | Detail |
|---|---|
| Images | ~7,400 pet images |
| Classes | 37 breeds (12 cat, 25 dog) |
| Annotations | Trimap segmentation masks (foreground / background / boundary) |
| Mask conversion | Boundary pixels merged into foreground → binary masks (0 = bg, 1 = fg) |

**Splits (stratified by class):**

| Split | Proportion |
|---|---|
| Train | 70% |
| Validation | 15% |
| Test | 15% |

---

## Model Architectures

### Base U-Net + Classifier

A standard 4-level encoder-decoder U-Net (64 → 128 → 256 → 512 → 1024 channels) with a classification head (`AdaptiveAvgPool → FC(1024→512→256→37)`) branching off the bottleneck. Skip connections concatenate encoder features into the decoder.

### Attention U-Net + Classifier

Identical to Base U-Net, but each skip connection passes through an **Attention Gate** that computes a spatial attention map from the decoder query and encoder key. This allows the model to selectively focus on relevant regions during upsampling.

---

## Loss Function

The total loss combines segmentation and classification objectives:

```
Total Loss = Seg Loss + Cls Loss

Seg Loss  = 0.5 × Dice Loss + 0.5 × CrossEntropy Loss
Cls Loss  = CrossEntropy Loss
```

The Dice Loss is computed per-sample over the foreground channel, then averaged across the batch.

---

## Metrics

**Segmentation**
- Mean IoU (foreground + background, averaged)
- Dice Score (foreground)
- Pixel Accuracy

**Classification**
- Accuracy
- Macro Precision, Recall, F1

---

## Training Details

| Hyperparameter | Value |
|---|---|
| Image size | 256 × 256 |
| Batch size | 8 |
| Optimizer | AdamW (lr=3e-4, weight decay=1e-4) |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=5) |
| Early stopping | Patience=15, monitors `val_mIoU + val_F1` |
| Gradient clipping | max_norm=1.0 |
| Seed | 42 |

**Data Augmentation (training only):**
RandomResizedCrop, HorizontalFlip, VerticalFlip, RandomRotate90, ShiftScaleRotate, ElasticTransform, GridDistortion, RandomBrightnessContrast, HueSaturationValue, CLAHE, RandomGamma, GaussianBlur, GaussNoise — all via [Albumentations](https://albumentations.ai/).

---

## Requirements

```bash
pip install torch==2.1.2 torchvision==0.16.2
pip install albumentations==1.4.6 albucore==0.0.16
pip install timm opencv-python pillow
pip install pandas==2.2.2 numpy==1.26.4
pip install scikit-learn matplotlib tqdm
```

---

## Usage

### Training

Open `g6-hhhhfgf7.ipynb` on Kaggle and run all cells. Checkpoints are saved to `/kaggle/working/` and resume automatically if a checkpoint already exists.

```python
base_unet_model, base_history = train_model(
    model=base_unet_model,
    train_loader=train_loader,
    val_loader=val_loader,
    epochs=80,
    lr=3e-4,
    resume_training=True,
    checkpoint_path=BASE_CHECKPOINT_PATH
)
```

### Inference on a Custom Image

```python
show_prediction_from_path(
    model=attention_unet_model,
    image_path="/path/to/your/image.jpg",
    true_class_name="Bengal"   # optional
)
```

This displays three panels: the original image, the original image (no ground truth for external images), and the predicted segmentation mask overlaid with the predicted breed label.

---

## Results

Both models are evaluated on the held-out test set across all segmentation and classification metrics. A comparison table (`comparison_df`) is generated at the end of the notebook summarising mIoU, Dice, Pixel Accuracy, Accuracy, Precision, Recall, and F1 for both architectures side-by-side.

---

## Acknowledgements

- [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) — O. M. Parkhi et al., 2012
- [Attention U-Net](https://arxiv.org/abs/1804.03999) — O. Oktay et al., 2018
- [Albumentations](https://albumentations.ai/) for augmentation pipelines
