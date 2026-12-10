# COMP 30043.1 - Machine Intelligence Systems (CW2 Assignment)

**Student:** Ahmed Moammed Almalki (22F23034)  
**Session:** Session-A (Fall 2026)  
**Faculty:** Dhanalakshmi Venugopal, Department of Computing, Middle East College  

## Project Overview

Comparative evaluation of an entropy-based **Decision Tree** classifier and a standardized Euclidean **K-Nearest Neighbour (KNN)** classifier on the combined four-hospital **UCI Heart Disease** dataset (Cleveland, Hungarian, Switzerland, and VA Long Beach; 920 raw / 918 unique patient records).

## Repository Contents

- heart_disease_dt_knn.py - Complete, commented Python script covering ingestion, leak-free preprocessing, 10-fold CV hyperparameter selection, model evaluation, and figure generation.
- heart_disease_dt_knn.ipynb - Pre-executed Jupyter Notebook with verbatim outputs and embedded high-DPI plots.
- heart_disease_dt_knn_output.pdf - Standalone 7-page PDF export of all console outputs and evaluation plots.
- data/ - Official four-cohort UCI .data files and readable combined uci_heart_disease_combined.csv.
- igures/ - High-resolution (300 DPI) diagnostic, tree, k-tuning, confusion matrix, and ROC figures.
- outputs/ - Verbatim console log (console_output.txt) and structured metrics (metrics_summary.json).

## Hold-Out Test Summary (
 = 184)

| Classifier | 10-Fold CV Acc | Test Acc | Precision | Recall (Sensitivity) | Specificity | F1-Score | ROC-AUC | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree (Entropy, max_depth=4) | 75.09% | 78.80% | 79.44% | 83.33% | 73.17% | 81.34% | 0.8508 | 0.5693 |
| KNN Unscaled (k=19) | - | 69.57% | 70.91% | 76.47% | 60.98% | 73.58% | 0.7244 | - |
| **KNN Scaled (k=19, StandardScaler)** | **78.91%** | **84.24%** | **81.20%** | **93.14%** | **73.17%** | **86.76%** | **0.9018** | **0.6849** |

## How to Reproduce

`ash
pip install -r requirements.txt
python heart_disease_dt_knn.py
`
