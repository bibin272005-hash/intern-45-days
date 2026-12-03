import numpy as np
import matplotlib.pyplot as plt

# 1. Small dataset: two features and two classes (0 or 1)
X = np.array([
    [1.0, 2.0], [1.5, 1.8], [2.0, 2.5], [2.5, 2.0],
    [3.0, 3.0], [3.5, 2.5], [4.0, 3.5], [4.5, 3.0],
    [5.0, 5.5], [5.5, 5.0], [6.0, 6.0], [6.5, 5.5],
    [7.0, 6.5], [7.5, 6.0], [8.0, 7.0], [8.5, 6.5]
], dtype=float)

y = np.array([0, 0, 0, 0, 0, 0, 0, 0,
              1, 1, 1, 1, 1, 1, 1, 1], dtype=float)

# 2. Standardize features to help gradient descent converge
mean = X.mean(axis=0)
std = X.std(axis=0)
X_scaled = (X - mean) / std

# Add the bias column
X_bias = np.c_[np.ones(X_scaled.shape[0]), X_scaled]

# 3. Sigmoid function
def sigmoid(z):
    z = np.clip(z, -500, 500)  # avoids numerical overflow
    return 1 / (1 + np.exp(-z))

# 4. Train logistic regression using gradient descent
weights = np.zeros(X_bias.shape[1])
learning_rate = 0.1
epochs = 5000
m = len(y)

for epoch in range(epochs):
    scores = X_bias @ weights
    probabilities = sigmoid(scores)

    # Binary cross-entropy gradient
    gradient = (X_bias.T @ (probabilities - y)) / m
    weights -= learning_rate * gradient

# 5. Make predictions
probabilities = sigmoid(X_bias @ weights)
predictions = (probabilities >= 0.5).astype(int)
accuracy = np.mean(predictions == y) * 100

print("Learned weights:", weights)
print("Predictions:    ", predictions)
print("Actual labels:  ", y.astype(int))
print(f"Training accuracy: {accuracy:.2f}%")

# 6. Plot the data and decision boundary
plt.figure(figsize=(8, 6))

plt.scatter(X[y == 0, 0], X[y == 0, 1],
            label="Class 0", marker="o")
plt.scatter(X[y == 1, 0], X[y == 1, 1],
            label="Class 1", marker="x")

# Create a grid in the original feature scale
x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx1, xx2 = np.meshgrid(
    np.linspace(x1_min, x1_max, 200),
    np.linspace(x2_min, x2_max, 200)
)

grid = np.c_[xx1.ravel(), xx2.ravel()]
grid_scaled = (grid - mean) / std
grid_bias = np.c_[np.ones(grid_scaled.shape[0]), grid_scaled]

grid_probabilities = sigmoid(grid_bias @ weights).reshape(xx1.shape)

plt.contour(xx1, xx2, grid_probabilities,
            levels=[0.5], colors="black")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Logistic Regression Decision Boundary")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("decision_boundary.png", dpi=150)
plt.show()
