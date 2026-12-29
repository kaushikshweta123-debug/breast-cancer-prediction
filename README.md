# Breast Cancer Classification with Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)](https://scikit-learn.org/)

An educational binary-classification project using the Wisconsin Breast Cancer dataset bundled with scikit-learn. It trains a Logistic Regression model, evaluates it on held-out data, saves evaluation plots, and demonstrates loading the trained model for a sample prediction.

> **Medical disclaimer:** This repository is for education and demonstration only. It is not a medical device and must not be used to diagnose, screen, or guide treatment.

## What this project demonstrates

- Loading and inspecting a real-world labelled dataset.
- Creating a stratified train/test split.
- Preventing preprocessing leakage with a scikit-learn `Pipeline`.
- Training Logistic Regression.
- Evaluating accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC.
- Saving a trained model with Joblib.
- Running a sample prediction.
- Running basic tests with pytest.

## Dataset

The dataset is loaded using `sklearn.datasets.load_breast_cancer`, so no separate dataset download is required. It contains 569 observations and 30 numeric features.

The native scikit-learn target uses `0 = malignant` and `1 = benign`. This project recodes the labels to:

- `0 = benign`
- `1 = malignant` (positive class)

## Repository structure

```text
breast-cancer-prediction/
├── src/
│   ├── __init__.py
│   ├── train.py
│   └── predict.py
├── tests/
│   └── test_model.py
├── models/                  # generated locally; ignored by Git
├── outputs/                 # generated locally; ignored by Git
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Setup

Python 3.10 or newer is recommended.

### 1. Clone your GitHub repository

Replace `YOUR-USERNAME` with your GitHub username:

```bash
git clone https://github.com/YOUR-USERNAME/breast-cancer-prediction.git
cd breast-cancer-prediction
```

If you are starting locally before creating the GitHub repository, skip this step and open the extracted project folder.

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Train and evaluate the model

```bash
python src/train.py
```

The script prints evaluation metrics and creates:

- `models/logistic_regression.joblib`
- `outputs/confusion_matrix.png`
- `outputs/roc_curve.png`

### 5. Run the sample prediction

```bash
python src/predict.py
```

The prediction script uses a demonstration row with the dataset's 30 feature columns. It is only a software demonstration, not a medically meaningful assessment.

### 6. Run tests

```bash
pytest
```

## Workflow

1. **Load data:** Load feature values and labels from scikit-learn.
2. **Prepare target:** Recode the labels so malignant is class `1`.
3. **Split data:** Reserve 20% for testing and use stratification to preserve class proportions.
4. **Preprocess:** Standardize features inside a Pipeline. The scaler is fitted only on training data.
5. **Train:** Fit Logistic Regression on the training data.
6. **Predict:** Generate class predictions and malignant-class probabilities for the test set.
7. **Evaluate:** Review accuracy, precision, recall, F1-score, ROC-AUC, and plots.
8. **Save:** Persist the fitted pipeline with Joblib.
9. **Test:** Run basic automated tests with pytest.

## Important evaluation considerations

Accuracy alone is not sufficient for medical classification. In particular, examine malignant-class recall and false negatives in the confusion matrix. A strong result on this small, established dataset does not demonstrate clinical validity or performance on other populations.

## Ideas for future improvements

- Add cross-validation and hyperparameter tuning.
- Compare Logistic Regression with Random Forest and Support Vector Machine.
- Add a user interface or API.
- Evaluate on an appropriate independent dataset.
- Add experiment tracking and a continuous integration workflow.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
