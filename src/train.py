
"""Train the DevMatch AI PyTorch classifier with early stopping."""

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import prepare_data
from src.dataset import RepoDataset
from src.model import RepoClassifier


# -------------------- CONFIGURATION --------------------

SEED = 42
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 100
PATIENCE = 10
HIDDEN1 = 64
HIDDEN2 = 32
DROPOUT = 0.3

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -------------------- LOAD DATA --------------------

data = prepare_data(use_stars=True, save=True)

train_X, train_y = data["train"]
val_X, val_y = data["val"]
test_X, test_y = data["test"]

train_dataset = RepoDataset(train_X, train_y)
val_dataset = RepoDataset(val_X, val_y)
test_dataset = RepoDataset(test_X, test_y)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Check batch shapes
features, labels = next(iter(train_loader))

print("\nDataLoader verification:")
print("Training features:", features.shape)
print("Training labels:", labels.shape)
print("Validation samples:", len(val_dataset))
print("Test samples:", len(test_dataset))


# -------------------- MODEL SETUP --------------------

model = RepoClassifier(
    n_inputs=train_X.shape[1],
    hidden1=HIDDEN1,
    hidden2=HIDDEN2,
    dropout=DROPOUT
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# -------------------- TRAINING --------------------

best_val_loss = float("inf")
best_epoch = 0
best_weights = None
epochs_without_improvement = 0

history = {
    "train_loss": [],
    "val_loss": []
}

for epoch in range(EPOCHS):

    # Training phase
    model.train()
    train_loss = 0.0

    for features, labels in train_loader:

        features = features.to(device)
        labels = labels.to(device)

        outputs = model(features)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * features.size(0)

    train_loss /= len(train_dataset)

    # Validation phase
    model.eval()
    val_loss = 0.0

    with torch.no_grad():

        for features, labels in val_loader:

            features = features.to(device)
            labels = labels.to(device)

            outputs = model(features)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * features.size(0)

    val_loss /= len(val_dataset)

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f}"
    )

    # Early stopping check
    if val_loss < best_val_loss - 1e-4:

        best_val_loss = val_loss
        best_epoch = epoch + 1
        best_weights = copy.deepcopy(model.state_dict())

        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": best_weights,
                "input_size": train_X.shape[1],
                "hidden1": HIDDEN1,
                "hidden2": HIDDEN2,
                "dropout": DROPOUT,
                "learning_rate": LEARNING_RATE,
                "batch_size": BATCH_SIZE,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
            },
            MODEL_DIR / "best_model.pth"
        )

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print(f"\nEarly stopping at epoch {epoch + 1}")
        break


# -------------------- RESTORE BEST MODEL --------------------

if best_weights is None:
    raise RuntimeError("Training did not produce valid model weights.")

model.load_state_dict(best_weights)

print("\nTraining completed!")
print("Best epoch:", best_epoch)
print(f"Best validation loss: {best_val_loss:.4f}")

# Save training history
with open(MODEL_DIR / "training_history.json", "w") as file:
    json.dump(history, file, indent=4)

print("Best model saved: models/best_model.pth")
print("Training history saved: models/training_history.json")

# Test loader is intentionally not evaluated here.
# The held-out test set will be used in evaluate.py.
