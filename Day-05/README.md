# SVM Kernel Comparison — Day Task

## Objective
Train Support Vector Machine (SVM) classifiers using Linear, Polynomial and RBF kernels on a toy dataset, then compare their results.

## Dataset
The project uses `make_moons()` from scikit-learn. It creates two classes in a curved, moon-shaped pattern with a little noise.

## Requirements
- Python 3.8+
- scikit-learn
- matplotlib
- numpy

Install:
```bash
pip install scikit-learn matplotlib numpy
```

Run:
```bash
python svm_kernels.py
```

The program prints accuracy and a classification report for each kernel and saves a comparison plot as `svm_kernel_comparison.png`.

## When to use each kernel

1. **Linear kernel**
   - Use when classes can be separated approximately with a straight line or hyperplane.
   - It is simple, fast and often works well with high-dimensional data such as text features.

2. **Polynomial kernel**
   - Use when the relationship between features is curved and interactions between features may matter.
   - The `degree` parameter controls the polynomial complexity.
   - Higher degrees can overfit, so tune the degree using validation.

3. **RBF (Radial Basis Function) kernel**
   - Use when the decision boundary is non-linear and its shape is not known in advance.
   - It is a good general-purpose starting point for non-linear data.
   - Tune `C` and `gamma`; a very high gamma can overfit.

## Important note
Feature scaling is included using `StandardScaler` in a pipeline because SVM is sensitive to feature scales. The test set is kept separate from training.
