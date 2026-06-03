# 🏦 Financial Credit Risk Assessment Model

## Overview
This repository contains a Machine Learning pipeline designed to predict the creditworthiness of loan applicants in the Indian Banking and NBFC sector. It processes demographic and financial data, handles class imbalance, and uses ensemble tree-based models to predict default probability.

## Features
* **Automated EDA**: Generates correlation matrices and distribution plots.
* **Robust Preprocessing**: Implements scikit-learn pipelines for imputation, scaling, and One-Hot Encoding.
* **Model Comparison**: Evaluates Logistic Regression, Decision Trees, Random Forest, and XGBoost based on ROC-AUC and F1-Scores.
* **Inference Engine**: Accepts JSON/Dictionary payloads and returns credit risk categories and probability scores.

## Installation
1. Clone the repository: `git clone <your-repo-url>`
2. Create a virtual environment: `python -m venv venv`
3. Activate the environment and install dependencies:
   `pip install -r requirements.txt`

## Usage
Run the main orchestrator script to train the model and test the inference engine:
```bash
python main.py