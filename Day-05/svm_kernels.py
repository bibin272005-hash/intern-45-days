"""
Day Task: SVM with Linear, Polynomial and RBF Kernels
Toy dataset: make_moons (non-linear, two-class data)
Run: python svm_kernels.py
"""

import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# 1. Create a small toy dataset
X, y = make_moons(n_samples=300, noise=0.20, random_state=42)

# 2. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 3. Train SVM models with three different kernels
models = {
    "Linear": SVC(kernel="linear", C=1.0),
    "Polynomial": SVC(kernel="poly", degree=3, C=1.0, gamma="scale"),
    "RBF": SVC(kernel="rbf", C=1.0, gamma="scale"),
}

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, (name, svm) in zip(axes, models.items()):
    # Scaling is important for SVM because it uses distances and margins.
    model = make_pipeline(StandardScaler(), svm)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"\n{name} Kernel")
    print(f"Accuracy: {accuracy:.2%}")
    print(classification_report(y_test, predictions, zero_division=0))

    # Draw the decision boundary
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = __import__("numpy").meshgrid(
        __import__("numpy").linspace(x_min, x_max, 250),
        __import__("numpy").linspace(y_min, y_max, 250)
    )
    grid = __import__("numpy").c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid).reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
    ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test,
               cmap="coolwarm", edgecolors="black", s=25)
    ax.set_title(f"{name} Kernel\nAccuracy: {accuracy:.2%}")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")

plt.tight_layout()
plt.savefig("svm_kernel_comparison.png", dpi=150)
plt.show()
