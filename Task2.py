
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

torch.manual_seed(42)
np.random.seed(42)

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


class CsvDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


train_dataset = CsvDataset(X_train, y_train)
val_dataset = CsvDataset(X_val, y_val)
test_dataset = CsvDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=32, shuffle=False
)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


model = MLP()

parameter_count = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

print("Total trainable parameters:", parameter_count)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 40
patience = 5

train_losses = []
val_accuracies = []

best_val_accuracy = 0
patience_counter = 0

best_model_state = None

for epoch in range(epochs):

    model.train()
    running_loss = 0

    for features, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * features.size(0)

    epoch_loss = running_loss / len(train_dataset)
    train_losses.append(epoch_loss)

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():

        for features, labels in val_loader:

            outputs = model(features)
            predictions = (torch.sigmoid(outputs) >= 0.5).float()

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_accuracy = correct / total
    val_accuracies.append(val_accuracy)

    print(
        f"Epoch [{epoch + 1}/{epochs}], "
        f"Loss: {epoch_loss:.4f}, "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        patience_counter = 0
        best_model_state = {
            key: value.clone()
            for key, value in model.state_dict().items()
        }
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print("Early stopping triggered!")
        break


model.load_state_dict(best_model_state)

torch.save(model.state_dict(), "mlp_model.pth")

print("\nModel saved successfully.")

loaded_model = MLP()
loaded_model.load_state_dict(
    torch.load("mlp_model.pth", map_location="cpu", weights_only=True)
)

loaded_model.eval()
model.eval()


def evaluate_model(model, loader):
    correct = 0
    total = 0

    with torch.no_grad():
        for features, labels in loader:

            outputs = model(features)
            predictions = (torch.sigmoid(outputs) >= 0.5).float()

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


original_accuracy = evaluate_model(model, test_loader)
loaded_accuracy = evaluate_model(loaded_model, test_loader)

print("\nOriginal MLP Test Accuracy:", original_accuracy)
print("Loaded MLP Test Accuracy:", loaded_accuracy)
print("Accuracy identical:", original_accuracy == loaded_accuracy)


logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_test)
logistic_accuracy = accuracy_score(y_test, logistic_predictions)

print("\nLogistic Regression Test Accuracy:", logistic_accuracy)

print("\nModel Comparison:")
print("MLP Accuracy:", original_accuracy)
print("Loaded MLP Accuracy:", loaded_accuracy)
print("Logistic Regression Accuracy:", logistic_accuracy)


plt.figure(figsize=(10, 5))
plt.plot(train_losses, label="Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MLP Training Loss")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(val_accuracies, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("MLP Validation Accuracy")
plt.legend()
plt.grid()
plt.show()
