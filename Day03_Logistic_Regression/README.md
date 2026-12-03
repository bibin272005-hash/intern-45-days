# Day 03 – Logistic Regression from Scratch

## Goal
Build a binary classification model using logistic regression and gradient descent, without using Scikit-learn.

## Files
- `logistic_regression.py` – dataset, sigmoid function, training, predictions, accuracy, and decision-boundary plot.
- `requirements.txt` – required Python packages.
- `decision_boundary.png` – generated when the script runs.

## Concepts covered
1. Binary classification
2. Sigmoid function
3. Logistic regression
4. Gradient descent
5. Binary cross-entropy gradient
6. Prediction threshold (0.5)
7. Decision boundary

## Run the project

```bash
python -m pip install -r requirements.txt
python logistic_regression.py
```

The program prints the predictions and training accuracy, displays the decision-boundary plot, and saves it as `decision_boundary.png`.

## Note
The model, sigmoid function, gradient calculation, and training loop are implemented using NumPy. Scikit-learn is not used.
