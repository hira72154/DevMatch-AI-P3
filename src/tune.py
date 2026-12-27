
"""Hyperparameter tuning for the DevMatch AI PyTorch classifier."""

import copy
import json
import random
from pathlib import Path

import torch
import mlflow
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from src.data import prepare_data
from src.dataset import RepoDataset
from src.model import RepoClassifier


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

SEED = 42
EPOCHS = 60
PATIENCE = 8

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "DevMatch-AI-P3-Hyperparameter-Tuning"

CONFIGS = [
    {"lr": 0.01,  "batch_size": 16, "hidden1": 64,  "hidden2": 32, "dropout": 0.1, "optimizer": "Adam", "use_stars": True},
    {"lr": 0.003, "batch_size": 32, "hidden1": 128, "hidden2": 64, "dropout": 0.3, "optimizer": "SGD",  "use_stars": False},
    {"lr": 0.001, "batch_size": 64, "hidden1": 64,  "hidden2": 32, "dropout": 0.5, "optimizer": "Adam", "use_stars": True},
    {"lr": 0.01,  "batch_size": 32, "hidden1": 128, "hidden2": 64, "dropout": 0.1, "optimizer": "SGD",  "use_stars": False},
    {"lr": 0.003, "batch_size": 64, "hidden1": 64,  "hidden2": 32, "dropout": 0.3, "optimizer": "Adam", "use_stars": True},
    {"lr": 0.001, "batch_size": 16, "hidden1": 128, "hidden2": 64, "dropout": 0.5, "optimizer": "SGD",  "use_stars": False},
    {"lr": 0.01,  "batch_size": 64, "hidden1": 64,  "hidden2": 32, "dropout": 0.3, "optimizer": "SGD",  "use_stars": True},
    {"lr": 0.003, "batch_size": 16, "hidden1": 128, "hidden2": 64, "dropout": 0.5, "optimizer": "Adam", "use_stars": False},
    {"lr": 0.001, "batch_size": 32, "hidden1": 64,  "hidden2": 32, "dropout": 0.1, "optimizer": "SGD",  "use_stars": True},
    {"lr": 0.01,  "batch_size": 16, "hidden1": 128, "hidden2": 64, "dropout": 0.5, "optimizer": "Adam", "use_stars": False},
    {"lr": 0.003, "batch_size": 32, "hidden1": 64,  "hidden2": 32, "dropout": 0.1, "optimizer": "SGD",  "use_stars": True},
    {"lr": 0.001, "batch_size": 64, "hidden1": 128, "hidden2": 64, "dropout": 0.3, "optimizer": "Adam", "use_stars": False},
]


def set_seed():
    """Make experiments reproducible."""
    random.seed(SEED)
    torch.manual_seed(SEED)


def run_experiment(config, experiment_number):
    """Train one model and measure its validation performance."""

    set_seed()

    data = prepare_data(
        use_stars=config["use_stars"],
        save=False
    )

    train_X, train_y = data["train"]
    val_X, val_y = data["val"]

    train_dataset = RepoDataset(train_X, train_y)
    val_dataset = RepoDataset(val_X, val_y)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False
    )

    model = RepoClassifier(
        n_inputs=train_X.shape[1],
        hidden1=config["hidden1"],
        hidden2=config["hidden2"],
        dropout=config["dropout"]
    )

    criterion = nn.CrossEntropyLoss()

    if config["optimizer"] == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["lr"]
        )
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config["lr"]
        )

    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    best_val_f1 = 0.0
    best_epoch = 0
    best_weights = None
    patience_counter = 0

    # One MLflow run for each configuration.
    with mlflow.start_run(
        run_name=f"tuning_experiment_{experiment_number:02d}"
    ):
        mlflow.log_params({
            **config,
            "experiment_number": experiment_number,
            "epochs": EPOCHS,
            "patience": PATIENCE,
            "seed": SEED,
        })

        for epoch in range(1, EPOCHS + 1):

            # Training phase
            model.train()
            train_loss_total = 0.0

            for features, labels in train_loader:
                outputs = model(features)
                loss = criterion(outputs, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss_total += loss.item() * features.size(0)

            train_loss = train_loss_total / len(train_dataset)

            # Validation phase
            model.eval()
            val_loss_total = 0.0
            all_predictions = []
            all_labels = []

            with torch.no_grad():
                for features, labels in val_loader:
                    outputs = model(features)
                    loss = criterion(outputs, labels)

                    val_loss_total += loss.item() * features.size(0)

                    predictions = torch.argmax(outputs, dim=1)
                    all_predictions.extend(predictions.cpu().tolist())
                    all_labels.extend(labels.cpu().tolist())

            val_loss = val_loss_total / len(val_dataset)

            val_accuracy = accuracy_score(
                all_labels,
                all_predictions
            )

            val_f1 = f1_score(
                all_labels,
                all_predictions,
                zero_division=0
            )

            # Log epoch-level metrics.
            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "val_f1": val_f1,
            }, step=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_accuracy = val_accuracy
                best_val_f1 = val_f1
                best_epoch = epoch
                best_weights = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= PATIENCE:
                break

        if best_weights is not None:
            model.load_state_dict(best_weights)

        result = {
            "experiment": experiment_number,
            **config,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 4),
            "val_accuracy": round(best_val_accuracy, 4),
            "val_f1": round(best_val_f1, 4),
        }

        # Log final best metrics.
        mlflow.log_metrics({
            "best_val_loss": best_val_loss,
            "best_val_accuracy": best_val_accuracy,
            "best_val_f1": best_val_f1,
            "best_epoch": best_epoch,
        })

    print(
        f"Experiment {experiment_number}/12 | "
        f"Accuracy: {result['val_accuracy']:.4f} | "
        f"F1: {result['val_f1']:.4f} | "
        f"Best Epoch: {best_epoch}"
    )

    return result


def main():
    MODEL_DIR.mkdir(exist_ok=True)

    # Configure MLflow.
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    results = []

    print("=" * 65)
    print("DEVMATCH AI - HYPERPARAMETER TUNING WITH MLFLOW")
    print("Selection metric: Validation Accuracy")
    print("=" * 65)

    for number, config in enumerate(CONFIGS, start=1):
        print(f"\nStarting experiment {number}/12")
        print(config)

        result = run_experiment(config, number)
        results.append(result)

    best_result = max(
        results,
        key=lambda item: item["val_accuracy"]
    )

    results_path = MODEL_DIR / "tuning_results.json"
    best_path = MODEL_DIR / "best_tuned_config.json"

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    with open(best_path, "w", encoding="utf-8") as file:
        json.dump(best_result, file, indent=4)

    print("\n" + "=" * 65)
    print("TUNING COMPLETED")
    print("=" * 65)

    print("\nBest configuration:")
    for key, value in best_result.items():
        print(f"{key}: {value}")

    print(f"\nAll results saved to: {results_path}")
    print(f"Best configuration saved to: {best_path}")
    print("\nAll 12 experiments logged to MLflow.")
    print("Note: Test data was NOT used during tuning.")


if __name__ == "__main__":
    main()
