# Car Damage Classification System using CNN & ResNet18

## Overview

This project implements a deep learning-based vehicle damage classification system designed for insurance claim inspection and damage assessment automation.

The solution classifies vehicle damage images into multiple categories using both a custom CNN architecture and transfer learning with ResNet18.

---

## Problem Statement

The objective was to automate classification of vehicle damage images into categories such as:

- bumper_dent
- bumper_scratch
- door_dent
- door_scratch
- glass_shatter
- head_lamp
- tail_lamp
- unknown

This type of solution can help accelerate insurance claim processing and reduce manual inspection efforts.

- Dataset: Car Damage Assessment Dataset 
- Source: Kaggle
- Total Images: ~1500 (approximately)Image Type: RGB car images
- The dataset contains labeled images categorized into 8 damage classes.


---

## Key Technical Features

- Custom CNN implementation using PyTorch
- Transfer learning using pretrained ResNet18
- ROC/AUC evaluation
- Confusion matrix analysis
- Per-class accuracy evaluation
- GPU-supported training
- Production-oriented architecture considerations

---

## Tech Stack

- Python
- PyTorch
- CNN
- ResNet18
- Transfer Learning
- NumPy
- Matplotlib
- Scikit-learn

---

## Architecture Highlights

The project follows a modular deep learning workflow:

1. Image preprocessing
2. Data normalization and augmentation
3. CNN / ResNet inference
4. Prediction service layer
5. Monitoring and evaluation pipeline

---

## Model Approach

Initially, a custom CNN model was implemented as a baseline.

To improve generalization performance on limited datasets, transfer learning was applied using ResNet18 pretrained on ImageNet. Fine-tuning of the final residual block and classifier head improved convergence stability and validation accuracy.

---

## Results

- Strong classification performance across most categories
- ROC AUC scores above 0.90 for most classes
- Improved convergence using transfer learning
- Reduced overfitting through normalization and augmentation

---

