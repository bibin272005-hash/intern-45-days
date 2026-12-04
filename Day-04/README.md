# Day 04 - Train/Validation/Test Split and Cross-Validation

## Objective
Understand dataset splitting and cross-validation. Compare Decision Tree and Random Forest classifiers using Scikit-learn.

## Dataset
Breast Cancer Wisconsin Dataset from Scikit-learn.

## Concepts Covered
- Training, validation, and testing sets
- Train-test split
- Decision Tree Classifier
- Random Forest Classifier
- 5-fold cross-validation
- Model accuracy comparison

## Dataset Split
- 70% Training
- 15% Validation
- 15% Testing

## Run the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python train.py
```

## Conclusion
Random Forest combines multiple decision trees to make predictions. It often performs better and is more stable than a single Decision Tree. Cross-validation helps evaluate model performance across different data splits.
