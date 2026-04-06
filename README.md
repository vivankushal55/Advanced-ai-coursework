# CSC8645 – Advanced AI Coursework

This repository contains the coursework submission for the **Advanced AI** module (CSC8645). The project covers two tasks: a three-stage progressive food image segmentation pipeline and a four-stage multimodal idiomaticity representation system.

**Student:** Vivan Kushal Heneger  
**Student ID:** 250469037

---

## Repository Structure

```
├── CSC8645_Adv_AI__Task1.ipynb    # Task 1: Food Image Segmentation
├── CSC8645_Adv_AI__Task2.ipynb    # Task 2: Multimodal Idiomaticity Representation
├── Advanced_AI_Report.pdf         # Full Technical Report
└── README.md
```

> **Note:** Model checkpoints and the FoodSeg103 dataset must be downloaded separately before running inference. See instructions below.

---

## Task 1 – Food Image Segmentation

### Overview

A three-stage progressive segmentation pipeline trained on the **FoodSeg103** benchmark (7,118 annotated images, 104 ingredient classes) for automated dietary monitoring in hospitals and care homes. Each stage introduces an architecturally justified improvement in Mean Intersection over Union (mIoU).

### Pipeline

```
Input: Food Image (JPEG/PNG)
    ↓
Pre-processing
    Resize 512×512 · ImageNet normalisation
    Stage 1: flip, brightness | Stages 2&3: + rotate, hue, noise, dropout
    ↓
┌─────────────────┬──────────────────────┬──────────────────────┐
│    Stage 1      │       Stage 2        │       Stage 3        │
│    U-Net        │    DeepLabV3+        │    SegFormer-B2      │
│  ResNet-50      │  EfficientNet-B4     │    MiT-B2 (ViT)      │
│   CE Loss       │   CE + Dice Loss     │   CE + Dice Loss     │
│    No TTA       │       TTA ✓          │       TTA ✓          │
│ mIoU: 22.08%   │   mIoU: 25.21%      │   mIoU: 30.80%      │
└─────────────────┴──────────────────────┴──────────────────────┘
    ↓
Post-processing
    Argmax over logits · colour mapping · 55% image + 45% mask overlay
    ↓
Output: Segmented image · detected ingredients list · mIoU · mAcc · per-class IoU
```

### Model Comparison

| Method | Encoder | Loss | TTA | mIoU (%) | mAcc (%) |
|---|---|---|---|---|---|
| Stage 1 — U-Net (Baseline) | ResNet-50 | CE | No | 22.08 | 30.95 |
| Stage 2 — DeepLabV3+ | EfficientNet-B4 | CE+Dice | Yes | 25.21 | 34.59 |
| **Stage 3 — SegFormer (Best)** | **MiT-B2 (ViT)** | **CE+Dice** | **Yes** | **30.80** | **41.26** |
| FPN-ResNet50 [literature] | ResNet-50 | CE | No | 27.80 | 38.20 |
| CCNet-ResNet50 [literature] | ResNet-50 | CE | No | 35.50 | 45.30 |
| ViT-16/B + MLA [literature] | ViT-16/B | CE | No | 45.10 | 57.40 |

> Stage 3 (SegFormer-B2) surpasses the published FPN-ResNet50 baseline by +3.00% mIoU.

### Stage Design Rationale

- **Stage 1 (U-Net + ResNet-50):** Skip connections preserve fine ingredient boundary detail. CE loss only. Establishes the baseline at 22.08% mIoU.
- **Stage 2 (DeepLabV3+ + EfficientNet-B4):** ASPP module attends at dilation rates 6, 12, 18 for multi-scale context. CE+Dice Loss handles 103-class imbalance. TTA adds +0.2% at zero training cost.
- **Stage 3 (SegFormer-B2 / ViT):** MiT-B2 replaces local convolutions with global self-attention, capturing long-range ingredient co-occurrence patterns. Pre-trained on ADE20K, fine-tuned with OneCycleLR and layer-wise learning rates (encoder 1e-5, decoder 1e-4).

### How to Run

1. Download the **FoodSeg103** dataset and place it in the path specified in the notebook.
2. Open `CSC8645_Adv_AI__Task1.ipynb` in Google Colab or Jupyter.
3. To **train** all three stages, run all cells from the top.
4. To **evaluate** with pre-trained weights, place the checkpoint files in the paths specified in the notebook and run the evaluation cells only.

```bash
# Install dependencies
pip install torch torchvision segmentation-models-pytorch transformers albumentations opencv-python
```

> All random seeds are fixed for reproducibility. Each stage trains for 30 epochs.

---

## Task 2 – Multimodal Idiomaticity Representation

### Overview

A four-stage pipeline for multimodal idiomaticity representation evaluated on the **SemEval-2022 Task 2** benchmark. Given an idiomatic nominal compound (e.g. *hot potato*, *bad apple*) in a context sentence and three candidate images with captions, the model predicts which image best represents the intended idiomatic sense.

### Pipeline

```
Input: compound + context sentence + 3 image captions
    ↓
Stage 1 — NLP Exploratory Data Analysis
    Tokenisation · POS tagging · NER · WordNet synset analysis
    77 unique compounds · 231 train / 27 val / 27 test · 33.3% random baseline
    ↓
Stage 2 — LLM-Based Data Augmentation
    Gemini 2.0 Flash: 2 paraphrases per compound sentence
    231 → 693 training rows (3× increase, label-balanced)
    ↓
Stage 3a — Zero-Shot CLIP           Stage 3b — Fine-Tuning
    CLIP ViT-B/32 text encoder           all-MiniLM-L6-v2 embeddings
    Cosine similarity · no training      Logistic Regression (balanced)
                                         Ranking variant: highest prob per triplet
    ↓
Stage 4 — Evaluation
    Accuracy · F1 score · Confusion matrix · Classification report
    ↓
Output: predicted image label (0/1)
```

### Results

| Method | Val Acc | Val F1 | Test Acc | Test F1 |
|---|---|---|---|---|
| Random Baseline | 33.3% | 0.33 | 33.3% | 0.33 |
| Zero-Shot CLIP | 40.7% | 0.11 | 40.7% | 0.11 |
| Fine-Tuned LR (binary) | 63.0% | 0.50 | 85.2% | 0.75 |
| **Fine-Tuned LR (ranking)** | **70.4%** | **0.56** | **85.2%** | **0.78** |

> Best method (Fine-Tuned LR ranking) achieves **85.2% test accuracy** — more than 2.5× the random baseline.

### Key Design Decisions

- **Why LLM augmentation?** The training set contains only 77 unique idiomatic compounds (231 triplets). Gemini 2.0 Flash generated syntactically varied paraphrases that preserved idiomatic meaning, reducing overfitting.
- **Why sentence transformers over CLIP?** CLIP encodes partial idiomatic knowledge (40.7%) but struggles with figurative language ambiguity. Sentence-transformer embeddings (all-MiniLM-L6-v2) better capture semantic alignment between compound+context and captions (85.2%).
- **Why a ranking variant?** Binary classification allows multiple candidates to be labelled correct. The ranking variant enforces the 1-of-3 mutual exclusivity constraint, eliminating false-positive errors (F1: 0.75 → 0.78).

### How to Run

1. Download the SemEval-2022 Task 2 dataset and place it in the path specified in the notebook.
2. Open `CSC8645_Adv_AI__Task2.ipynb` in Google Colab or Jupyter.
3. Add your **Google AI Studio API key** in the Gemini augmentation cell.
4. Run all cells sequentially to reproduce the full pipeline.

```bash
# Install dependencies
pip install torch transformers sentence-transformers nltk scikit-learn google-generativeai matplotlib seaborn
```

---

## Requirements

- Python 3.8+
- Google Colab (recommended) or local Jupyter environment with GPU
- Google AI Studio API key (Task 2 augmentation only)

### Task 1 Libraries
`torch`, `torchvision`, `segmentation-models-pytorch`, `transformers`, `albumentations`, `opencv-python`

### Task 2 Libraries
`torch`, `transformers`, `sentence-transformers`, `nltk`, `scikit-learn`, `google-generativeai`, `matplotlib`, `seaborn`

---

## Reproducibility

All random seeds are fixed throughout both notebooks. To exactly reproduce reported results, use the provided model checkpoints and run evaluation cells only — do not retrain from scratch.

---

## References

1. Wu et al. — FoodSeg103: A large-scale benchmark for food image segmentation (ACM MM, 2021)
2. Chen et al. — DeepLabV3+: Encoder-decoder with atrous separable convolution (ECCV, 2018)
3. Tayyar Madabushi et al. — SemEval-2022 Task 2: Multilingual idiomaticity detection (SemEval, 2022)
4. Radford et al. — CLIP: Learning transferable visual models from natural language supervision (ICML, 2021)
5. Xie et al. — SegFormer: Simple and efficient design for semantic segmentation with transformers (NeurIPS, 2021)
6. Ronneberger et al. — U-Net: Convolutional networks for biomedical image segmentation (MICCAI, 2015)
