
"""Evaluate the final DevMatch AI PyTorch model on the held-out test set."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

from src.data import prepare_data
from src.model import RepoClassifier
from src.dataset import RepoDataset
from torch.utils.data import DataLoader


# -------------------- PATHS AND CONFIGURATION --------------------

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

MODEL_PATH = MODEL_DIR / "best_model.pth"
BASELINE_PATH = MODEL_DIR / "metrics.json"

BATCH_SIZE = 64

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# -------------------- MLFLOW SETUP --------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("DevMatch-AI-P3-Evaluation")


# -------------------- LOAD SAVED MODEL --------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model = RepoClassifier(
    n_inputs=checkpoint["input_size"],
    hidden1=checkpoint["hidden1"],
    hidden2=checkpoint["hidden2"],
    dropout=checkpoint["dropout"]
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\nSaved PyTorch model loaded successfully.")


# -------------------- LOAD TEST DATA --------------------

# use_stars=True must match the preprocessing used during training.
data = prepare_data(
    use_stars=True,
    save=False
)

test_X, test_y = data["test"]

test_dataset = RepoDataset(test_X, test_y)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Test samples:", len(test_dataset))


# -------------------- TEST EVALUATION --------------------

all_predictions = []
all_labels = []

with torch.no_grad():

    for features, labels in test_loader:

        features = features.to(device)

        outputs = model(features)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.cpu().tolist()
        )


# -------------------- CALCULATE METRICS --------------------

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0
)

cm = confusion_matrix(
    all_labels,
    all_predictions
)


# -------------------- PRINT RESULTS --------------------

print("\n" + "=" * 55)
print("DEVMATCH AI - PYTORCH TEST EVALUATION")
print("=" * 55)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=[
            "Not Beginner Friendly",
            "Beginner Friendly"
        ],
        zero_division=0
    )
)

print("Confusion Matrix:")
print(cm)


# -------------------- SAVE CONFUSION MATRIX --------------------

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Not Beginner Friendly",
        "Beginner Friendly"
    ]
)

display.plot()
plt.title("PyTorch Test Confusion Matrix")
plt.tight_layout()

confusion_path = MODEL_DIR / "test_confusion_matrix.png"

plt.savefig(confusion_path)
plt.close()


# -------------------- SAVE METRICS --------------------

results = {
    "model": "PyTorch Neural Network",
    "test_samples": len(test_dataset),
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "confusion_matrix": cm.tolist()
}

results_path = MODEL_DIR / "test_metrics.json"

with open(results_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)


# -------------------- PROJECT 2 COMPARISON --------------------

if BASELINE_PATH.exists():

    with open(BASELINE_PATH, "r", encoding="utf-8") as file:
        baseline = json.load(file)

    print("\n" + "=" * 55)
    print("PROJECT 2 RANDOM FOREST vs PROJECT 3 PYTORCH")
    print("=" * 55)

    print(
        f"{'Metric':<15}"
        f"{'Random Forest':<18}"
        f"{'PyTorch':<12}"
    )

    comparison = {
        "Accuracy": (baseline["accuracy"], accuracy),
        "Precision": (baseline["precision"], precision),
        "Recall": (baseline["recall"], recall),
        "F1 Score": (baseline["f1"], f1),
    }

    for metric, scores in comparison.items():

        print(
            f"{metric:<15}"
            f"{scores[0]:<18.4f}"
            f"{scores[1]:<12.4f}"
        )

    results["random_forest_baseline"] = baseline

    results["comparison"] = {
        metric: {
            "random_forest": float(scores[0]),
            "pytorch": float(scores[1])
        }
        for metric, scores in comparison.items()
    }

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)


# -------------------- MLFLOW EVALUATION RUN --------------------

with mlflow.start_run(run_name="pytorch_test_evaluation"):

    mlflow.log_params({
        "model": "PyTorch Neural Network",
        "test_samples": len(test_dataset),
        "batch_size": BATCH_SIZE,
        "best_epoch": checkpoint["best_epoch"],
        "use_stars": True,
    })

    mlflow.log_metrics({
        "test_accuracy": accuracy,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,
    })

    mlflow.log_artifact(str(results_path))
    mlflow.log_artifact(str(confusion_path))

print("\nEvaluation completed successfully!")
print("Metrics saved:", results_path)
print("Confusion matrix saved:", confusion_path)
print("Test metrics logged to MLflow.")
