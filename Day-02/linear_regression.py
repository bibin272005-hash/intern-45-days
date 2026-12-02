import numpy as np
import matplotlib.pyplot as plt

# Sample dataset
X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 5, 4, 5], dtype=float)

# Initialize parameters
m = 0.0  # slope
b = 0.0  # intercept
learning_rate = 0.01
iterations = 1000
n = len(X)

cost_history = []

# Gradient Descent
for i in range(iterations):
    # Predictions
    y_pred = m * X + b

    # Calculate cost (Mean Squared Error)
    cost = (1 / (2 * n)) * np.sum((y_pred - y) ** 2)
    cost_history.append(cost)

    # Calculate gradients
    dm = (1 / n) * np.sum((y_pred - y) * X)
    db = (1 / n) * np.sum(y_pred - y)

    # Update parameters
    m = m - learning_rate * dm
    b = b - learning_rate * db

# Final predictions and cost
final_predictions = m * X + b
final_cost = (1 / (2 * n)) * np.sum((final_predictions - y) ** 2)

print("Slope (m):", m)
print("Intercept (b):", b)
print("Final cost:", final_cost)
print("Predictions:", final_predictions)

# Plot cost reduction
plt.plot(range(iterations), cost_history)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Cost Reduction using Gradient Descent")
plt.grid(True)
plt.tight_layout()
plt.savefig("cost_reduction.png")
plt.show()
