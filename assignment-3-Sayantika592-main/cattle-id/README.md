NAME: SAYANTIKA CHAKRABORTY    ROLL NO.: ME22B190

# Reproducible Cattle Biometrics Pipeline

This project implements a **reproducible machine learning pipeline** for identifying cattle using **muzzle images**, which act as unique biometric identifiers similar to fingerprints.

The system evaluates multiple machine learning approaches and ensures full **experiment reproducibility using DVC (Data Version Control)**.

# Problem Statement

Cattle muzzles contain unique patterns that can be used for biometric identification. The goal of this project is to build a classification system that can identify cattle based on muzzle images.

The project explores three different modeling approaches:

1. Traditional Machine Learning
2. Shallow Neural Network
3. Transfer Learning using CNN

All experiments are tracked using **DVC pipelines** to ensure reproducibility.

# Dataset

The dataset consists of cattle muzzle images where:

- Each **folder represents one cattle identity (class)**.
- Classes containing **fewer than 3 images are ignored**.
- Images are resized to **224 × 224 pixels**.

## Dataset Split

A deterministic split is used:

| Split | Percentage |
|------|------|
| Train | 80% |
| Validation | 10% |
| Test | 10% |

The **test set is never used during training**, ensuring unbiased evaluation.

# Project Structure
```
.
├── data/
│   ├── raw.dvc
│   ├── processed.dvc
│   └── processed_v2.dvc
│
├── src/
│   ├── prepare.py
│   ├── transform.py
│   ├── train_svm.py
│   ├── train_mlp.py
│   ├── train_cnn.py
│   ├── evaluate.py
│   └── features.py
│
├── models/
│
├── metrics/
│   ├── metrics.json
│   └── metrics.csv
│
├── params.yaml
├── dvc.yaml
└── README.md
```

# DVC Pipeline

The entire workflow is implemented as a **DVC pipeline** consisting of four stages.

| Stage | Description |
|------|------|
| prepare | Resize images and perform dataset split |
| transform | Perform data augmentation |
| train | Train selected model |
| evaluate | Evaluate model performance |

## Running the Pipeline

The full pipeline can be executed using:

```bash
dvc repro
```

# Dataset Versions

Two dataset versions were created:

### Version 1 – Processed Dataset

Images are resized and split into: data/processed/

### Version 2 – Augmented Dataset

Images are resized and split into: data/processed_v2/

# Models Implemented

Three types of models were implemented.

## 1. Support Vector Machine (SVM)

Feature extraction:

- Histogram of Oriented Gradients (HOG)

Pipeline:

Image → HOG Features → SVM

Parameters are defined in `params.yaml`.

## 2. Multi Layer Perceptron (MLP)

Feature extraction:

- RGB Color Histogram
- 32 bins per channel

Pipeline:

Image → Color Histogram → MLP

## 3. Convolutional Neural Network (CNN)

A pretrained **EfficientNet-B0** model was used for transfer learning.

Steps:

1. Load pretrained weights
2. Replace final classifier layer
3. Fine-tune on the cattle dataset

# Evaluation Metrics

Models were evaluated using the following metrics:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1 Score
- Micro F1 Score
- Weighted F1 Score

Macro F1 was used as the primary metric because it treats all classes equally.

# Experiment Tracking with DVC

Experiments were tracked using:

dvc metrics show
dvc metrics diff
dvc plots diff

# Reproducibility

All experiments are reproducible.

To reproduce the results:

```bash
git clone <repository-url>

cd cattle-biometrics

dvc pull
dvc repro
```

