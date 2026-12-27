"""Train and track the DevMatch AI PyTorch classifier with MLflow."""

import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

from src.data import prepare_data, PREPROCESSOR_PATH
from src.dataset import RepoDataset
from src.model import RepoClassifier
from src.tracking import setup_mlflow


# -------------------- CONFIGURATION --------------------

SEED = 42
BATCH_SIZE = 32
LEARNING_RATE = 0.002368187221786679
EPOCHS = 100
PATIENCE = 10
HIDDEN1 = 64
HIDDEN2 = 32
DROPOUT = 0.3250072209637667

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -------------------- MLFLOW SETUP --------------------

setup_mlflow("DevMatch-AI-P3-Training")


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

features, labels = next(iter(train_loader))

print("\nDataLoader verification:")
print("Training features:", features.shape)
print("Training labels:", labels.shape)
print("Validation samples:", len(val_dataset))
print("Test samples:", len(test_dataset))


# -------------------- MODEL SETUP --------------------

torch.manual_seed(SEED)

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


# -------------------- MLFLOW TRAINING RUN --------------------

with mlflow.start_run(run_name="best_tuned_training"):

    # Log hyperparameters
    mlflow.log_params({
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "epochs_limit": EPOCHS,
        "patience": PATIENCE,
        "hidden1": HIDDEN1,
        "hidden2": HIDDEN2,
        "dropout": DROPOUT,
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        "use_stars": True,
        "input_features": train_X.shape[1],
    })

    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = None
    epochs_without_improvement = 0

    history = {
        "train_loss": [],
        "val_loss": []
    }

    # -------------------- TRAINING --------------------

    for epoch in range(EPOCHS):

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

        # Validation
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

        # Log losses for every epoch
        mlflow.log_metrics({
            "train_loss": train_loss,
            "val_loss": val_loss,
        }, step=epoch + 1)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        # Early stopping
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
    model.eval()

    # Validation predictions only; test set remains untouched.
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for features, labels in val_loader:
            features = features.to(device)
            outputs = model(features)
            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    val_accuracy = accuracy_score(all_labels, all_predictions)
    val_f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    # Log final validation metrics
    mlflow.log_metrics({
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "val_accuracy": val_accuracy,
        "val_f1": val_f1,
    })

    # -------------------- SAVE ARTIFACTS --------------------

    with open(MODEL_DIR / "training_history.json", "w") as file:
        json.dump(history, file, indent=4)

    # Loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="Training Loss")
    plt.plot(history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()

    loss_curve_path = MODEL_DIR / "loss_curve.png"
    plt.savefig(loss_curve_path)
    plt.close()

    # Validation confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not Beginner Friendly", "Beginner Friendly"]
    )
    display.plot()
    plt.title("Validation Confusion Matrix")
    plt.tight_layout()

    confusion_path = MODEL_DIR / "validation_confusion_matrix.png"
    plt.savefig(confusion_path)
    plt.close()

    # Log artifacts
    mlflow.log_artifact(str(MODEL_DIR / "best_model.pth"))
    mlflow.log_artifact(str(MODEL_DIR / "training_history.json"))
    mlflow.log_artifact(str(loss_curve_path))
    mlflow.log_artifact(str(confusion_path))
    mlflow.log_artifact(str(PREPROCESSOR_PATH))

    # Log the restored best PyTorch model.
    # Pickle format supports loading the model and calling eval().
    model = model.cpu()

    mlflow.pytorch.log_model(
        pytorch_model=model,
        name="pytorch_model",
        serialization_format="pickle"
    )

    print("\nTraining and MLflow logging completed!")
    print("Best epoch:", best_epoch)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Validation accuracy: {val_accuracy:.4f}")
    print(f"Validation F1: {val_f1:.4f}")
    print("Model and artifacts logged to MLflow.")

# Test loader is intentionally not evaluated here.
# The held-out test set will be used in evaluate.py.