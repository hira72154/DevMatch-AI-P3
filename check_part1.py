"""Check the data, Dataset and model before training.

Run from the project root:  python check_part1.py
"""
import torch
from torch import nn

from src.data import load_data, prepare_data
from src.dataset import RepoDataset
from src.model import RepoClassifier

torch.manual_seed(42)

# 1. Raw data
X, y = load_data()
print("Rows, features :", X.shape)
print("Missing values :", int(X.isna().sum().sum()))
print("Class counts   :", y.value_counts().to_dict())

# 2. Splits
data = prepare_data(save=True)
for name, (features, labels) in data.items():
    print(f"{name:5s} {features.shape}  beginner-friendly: {labels.mean():.3f}")

# 3. Dataset
train_data = RepoDataset(*data["train"])
sample, label = train_data[0]
print("Dataset length :", len(train_data))
print("One sample     :", sample.shape, sample.dtype, "| label:", label.item(), label.dtype)

# 4. Model
model = RepoClassifier(n_inputs=sample.shape[0])
print(model)
print("Weights to learn:", sum(p.numel() for p in model.parameters()))
features, labels = train_data[:32]
scores = model(features)
print("Output shape   :", scores.shape)

# 5. Can the model learn? It should memorise 32 rows.
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
print("Loss before    :", round(loss_fn(model(features), labels).item(), 3))
for _ in range(200):
    loss = loss_fn(model(features), labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
model.eval()
with torch.no_grad():
    print("Loss after     :", round(loss_fn(model(features), labels).item(), 3))
print("All checks finished.")