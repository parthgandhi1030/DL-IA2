# ☀️ Solar Panel Defect Detection using Deep Learning

> Multi-class image classification for detecting defects on solar panel surfaces using Transfer Learning with MobileNetV2.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/16WzFHSpri824MK4lj5y1yx3Nd1ToQty5?usp=sharing)
[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Table of Contents

- [About the Project](#about-the-project)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Installation & Usage](#installation--usage)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)
- [Authors](#authors)

---

## About the Project

Solar panel efficiency is significantly affected by surface contaminants like dust, snow, and bird droppings, as well as physical and electrical damage. Manual inspection of large solar farms is costly and time-consuming.

This project builds a **deep learning classifier** that automatically detects and categorizes six types of solar panel conditions from images, enabling automated monitoring and maintenance scheduling.

### Key Highlights

- 🧠 **Transfer Learning** with MobileNetV2 pre-trained on ImageNet
- 🖼️ **6-class classification** of solar panel surface conditions
- 📊 **Comprehensive evaluation** with accuracy/loss plots and confusion matrix
- ⚡ **Google Colab ready** — run the entire pipeline with free GPU

---

## Dataset

**Source:** [Solar Panel Images — Kaggle](https://www.kaggle.com/datasets/pythonafroz/solar-panel-images)

The dataset contains images scraped from the internet, categorized into six classes:

| Class | Description |
|-------|-------------|
| **Clean** | Panels in normal, unobstructed condition |
| **Dusty** | Panels with dust accumulation |
| **Bird-drop** | Panels with bird droppings |
| **Electrical-damage** | Panels with hot spots or electrical faults |
| **Physical-Damage** | Panels with cracks or scratches |
| **Snow-Covered** | Panels covered with snow |

> ⚠️ The dataset has a slight class imbalance since images were web-scraped.

---

## Model Architecture

```
MobileNetV2 (frozen, ImageNet weights)
        │
        ▼
GlobalAveragePooling2D
        │
        ▼
Dense(128, ReLU)
        │
        ▼
Dropout(0.5)
        │
        ▼
Dense(6, Softmax) → Output
```

| Component | Details |
|-----------|---------|
| Base Model | MobileNetV2 (include_top=False) |
| Input Shape | 224 × 224 × 3 |
| Optimizer | Adam |
| Loss | Categorical Crossentropy |
| Epochs | 10 |
| Batch Size | 32 |

### Data Augmentation (Training Only)

- Rotation: ±20°
- Zoom: ±20%
- Horizontal flip

---

## Results

### Training & Validation Accuracy

<p align="center">
  <img src="assets/accuracy.jpeg" width="500" alt="Model Accuracy"/>
</p>

- **Training accuracy** reaches ~99.5% within a few epochs
- **Validation accuracy** fluctuates between 50%–93%, indicating overfitting

### Training & Validation Loss

<p align="center">
  <img src="assets/loss.jpeg" width="500" alt="Model Loss"/>
</p>

- **Training loss** drops to near zero
- **Validation loss** spikes up to ~29, confirming severe overfitting

### Confusion Matrix

<p align="center">
  <img src="assets/confusion_matrix.jpeg" width="550" alt="Confusion Matrix"/>
</p>

| Class | Correct Classification |
|-------|----------------------|
| Paper | 10% |
| Rock | 20% |
| Scissors | 69% |

The model shows a strong prediction bias toward one class and struggles to generalize across all categories.

---

## Installation & Usage

### Option 1: Google Colab (Recommended)

Click the badge below to open and run the notebook directly:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/16WzFHSpri824MK4lj5y1yx3Nd1ToQty5?usp=sharing)

### Option 2: Run Locally

```bash
# Clone the repository
git clone https://github.com/parthgandhi1030/DL-IA2.git
cd DL-IA2

# Install dependencies
pip install tensorflow numpy matplotlib seaborn scikit-learn

# Download the dataset from Kaggle
# https://www.kaggle.com/datasets/pythonafroz/solar-panel-images

# Run the notebook
jupyter notebook
```

### Requirements

- Python 3.8+
- TensorFlow 2.x
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## Project Structure

```
DL-IA2/
├── assets/
│   ├── accuracy.jpeg
│   ├── loss.jpeg
│   └── confusion_matrix.jpeg
├── Solar_Panel_Classification.ipynb    # Main Colab notebook
├── Solar_Panel_Classification_Report.docx
├── README.md
└── LICENSE
```

---

## Future Improvements

| Area | Approach |
|------|----------|
| Fine-tuning | Unfreeze top layers of MobileNetV2 with low learning rate (1e-5) |
| Regularization | Add L2 regularization, early stopping, increase dropout |
| Augmentation | Use Mixup, CutMix, or AutoAugment |
| Architecture | Try EfficientNet, ResNet50, or Vision Transformers |
| Class Balancing | Apply class weights or oversampling (SMOTE) |
| LR Scheduling | ReduceLROnPlateau or cosine annealing |
| More Data | Expand dataset with real-world or synthetic images |

---

## Authors

| Name | Roll Number |
|------|-------------|
| **Parth Gandhi** | 16014223059 |
| **Raj Tripathi** | 16014223062 |

**Institution:** K.J. Somaiya School of Engineering — TY AI&DS

---

## 📄 License

This project is for academic purposes as part of the Deep Learning coursework at K.J. Somaiya School of Engineering.

---

<p align="center">
  <b>⭐ If you found this useful, consider giving it a star!</b>
</p>
