# PetSegNet — Oxford-IIIT Pet Segmentation & Classification

**Multi-Task U-Net vs. Attention U-Net Semantic Segmentation & 37-Breed Classification**

![PyTorch](https://img.shields.io/badge/Deep_Learning-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Albumentations](https://img.shields.io/badge/Augmentation-Albumentations-150458?style=flat-square&logo=python&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Oxford--IIIT_Pet_(37_Breeds)-0A7EA4?style=flat-square)

PetSegNet investigates semantic trimap segmentation and fine-grained breed classification on the **Oxford-IIIT Pet Dataset** (~7,400 images across 37 dog and cat breeds), systematically comparing a standard **Base U-Net** against an **Attention U-Net with a multi-task classification head**.

> **Note on Visual Outputs:** All training curves, segmentation mask overlays, and evaluation metrics live inside [oxford-pet-segmentation-using-deep-learning.ipynb](oxford-pet-segmentation-using-deep-learning.ipynb) (`0` extracted static PNG cell outputs saved in git). Open the notebook in Jupyter or Google Colab to view or re-run visual plots.

---

## Architecture Comparison

```mermaid
flowchart TB
    Input["Input RGB Image (256 x 256)"] --> Enc["Shared U-Net Encoder"]
    Enc --> Bottleneck["Bottleneck Features"]

    subgraph Base["Model 1: Base U-Net"]
        Bottleneck -->|"Direct Skip Connections"| Dec1["U-Net Decoder"]
        Dec1 --> Mask1["3-Class Pixel Trimap Mask"]
    end

    subgraph AttMulti["Model 2: Attention U-Net + Classifier"]
        Bottleneck -->|"Attention Gates (Spatial Focus)"| Dec2["Attention U-Net Decoder"]
        Bottleneck -->|"Global Pooling + MLP"| Cls["37-Breed Classification Head"]
        Dec2 --> Mask2["3-Class Pixel Trimap Mask"]
    end
```

---

## Experimental Setup & Highlights

- **Dataset & Split**: Oxford-IIIT Pet Dataset (~7,400 images, 37 cat/dog breeds) partitioned into a **70% / 15% / 15%** train / validation / test split at `256 x 256` resolution with batch size `8`.
- **Data Augmentation**: Spatial and intensity transforms powered by **Albumentations** alongside synchronized mask resizing.
- **Hybrid Multi-Task Loss**: Combines region overlap and pixel-level classification with breed supervision:

$$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{Dice}} + 0.5 \cdot \mathcal{L}_{\text{CE}}^{\text{seg}} + \mathcal{L}_{\text{CE}}^{\text{cls}}$$

- **Optimization**: Trained with **AdamW** (`lr = 3e-4`) and evaluated across Mean IoU, Dice score, pixel accuracy, and 37-way breed accuracy.

---

## Configuration Summary

| Parameter | Setting |
| :--- | :--- |
| **Notebook** | `oxford-pet-segmentation-using-deep-learning.ipynb` |
| **Dataset** | Oxford-IIIT Pet Dataset (~7,400 images, 37 breeds) |
| **Data Split** | 70% Train / 15% Validation / 15% Test |
| **Input Resolution** | `256 x 256` |
| **Batch Size** | `8` |
| **Optimizer** | `AdamW` (`lr = 3e-4`) |
| **Segmentation Targets** | 3-Class Trimap (Foreground Pet, Background, Boundary) |
| **Segmentation Loss** | `0.5 * Dice + 0.5 * CrossEntropy` (+ Classification `CrossEntropy` for Multi-Task) |

---

## Project Structure

```text
PetSegNet-Oxford-Pet-Segmentation-using-Deep-Learning/
├── oxford-pet-segmentation-using-deep-learning.ipynb   # Full end-to-end training & evaluation notebook
└── README.md
```

---

## Local Setup

### Prerequisites

- Python 3.9+
- PyTorch (GPU/CUDA recommended)
- `albumentations`, `torchvision`, `numpy`, `matplotlib`, `jupyter`

### Running the Notebook

```bash
git clone https://github.com/IFTI-KAR/PetSegNet-Oxford-Pet-Segmentation-using-Deep-Learning.git
cd PetSegNet-Oxford-Pet-Segmentation-using-Deep-Learning

# Launch Jupyter Notebook / JupyterLab
jupyter notebook oxford-pet-segmentation-using-deep-learning.ipynb
```
