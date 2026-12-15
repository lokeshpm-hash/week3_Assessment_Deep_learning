import numpy as np
import matplotlib.pyplot as plt
import torch

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy(y_true, y_pred):
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )

print("ReLU:", relu(np.array([-2, 0, 3])))
print("Sigmoid:", sigmoid(np.array([0, 1, -1])))
print("Softmax:", softmax(np.array([2.0, 1.0, 0.1])))
print("MSE:", mse(np.array([1, 0]), np.array([0.8, 0.2])))
print("Cross Entropy:", cross_entropy(
    np.array([1, 0]),
    np.array([0.8, 0.2])
))

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([[0], [1], [1], [0]])

def train_network(lr, epochs=5000):
    np.random.seed(42)

    W1 = np.random.randn(2, 4)
    b1 = np.zeros((1, 4))

    W2 = np.random.randn(4, 1)
    b2 = np.zeros((1, 1))

    bce_losses = []
    mse_losses = []

    for epoch in range(epochs):

        z1 = np.dot(X, W1) + b1
        a1 = relu(z1)

        z2 = np.dot(a1, W2) + b2
        a2 = sigmoid(z2)

        bce_loss = cross_entropy(y, a2)
        mse_loss = mse(y, a2)

        bce_losses.append(bce_loss)
        mse_losses.append(mse_loss)

        dz2 = (a2 - y) / len(X)

        dW2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        dz1 = np.dot(dz2, W2.T) * (z1 > 0)

        dW1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        W2 -= lr * dW2
        b2 -= lr * db2

        W1 -= lr * dW1
        b1 -= lr * db1

    return bce_losses, mse_losses, a2

loss_001, mse_001, pred_001 = train_network(0.01)
loss_05, mse_05, pred_05 = train_network(0.5)
loss_5, mse_5, pred_5 = train_network(5)

print("\nXOR Predictions with learning rate 0.5:")
print(pred_05)

print("\nRounded Predictions:")
print((pred_05 >= 0.5).astype(int))

print("\nFinal Losses:")
print("LR 0.01 - BCE:", loss_001[-1], "MSE:", mse_001[-1])
print("LR 0.5  - BCE:", loss_05[-1], "MSE:", mse_05[-1])
print("LR 5    - BCE:", loss_5[-1], "MSE:", mse_5[-1])

plt.figure(figsize=(10, 6))
plt.plot(loss_001, label="LR = 0.01")
plt.plot(loss_05, label="LR = 0.5")
plt.plot(loss_5, label="LR = 5")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("XOR - BCE Loss Comparison")
plt.legend()
plt.grid()
plt.show(block=False)
plt.pause(2)
plt.close()
plt.figure(figsize=(10, 6))
plt.plot(mse_001, label="LR = 0.01")
plt.plot(mse_05, label="LR = 0.5")
plt.plot(mse_5, label="LR = 5")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")
plt.title("XOR - MSE Loss Comparison")
plt.legend()
plt.grid()
plt.show()
w = 1.0
x = 2.0
b = 0.0
t = 10.0

prediction = w * x + b
loss = (prediction - t) ** 2

grad_w = 2 * (prediction - t) * x
grad_b = 2 * (prediction - t)

print("\nManual Gradients:")
print("Loss:", loss)
print("Gradient of w:", grad_w)
print("Gradient of b:", grad_b)

w_torch = torch.tensor(1.0, requires_grad=True)
b_torch = torch.tensor(0.0, requires_grad=True)

x_torch = torch.tensor(2.0)
t_torch = torch.tensor(10.0)

prediction_torch = w_torch * x_torch + b_torch
loss_torch = (prediction_torch - t_torch) ** 2

loss_torch.backward()

print("\nPyTorch Autograd:")
print("Loss:", loss_torch.item())
print("Gradient of w:", w_torch.grad.item())
print("Gradient of b:", b_torch.grad.item())


print("\nDropout: Randomly disables some neurons during training to reduce overfitting.")

print("\nBatch Normalization: Normalizes activations in a batch to make training faster and more stable.")

print("\nEarly Stopping: Stops training when validation performance stops improving to prevent overfitting.")