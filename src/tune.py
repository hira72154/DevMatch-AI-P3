"""Hyperparameter tuning for the DevMatch AI PyTorch classifier."""

import copy
import json
import os
from pathlib import Path

# Upload every trace immediately instead of in the background.
os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"

import torch
import mlflow
import optuna
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from src.data import prepare_data
from src.dataset import RepoDataset
from src.model import RepoClassifier
from src.tracking import setup_mlflow


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

SEED = 42
EPOCHS = 60
PATIENCE = 8

MLFLOW_EXPERIMENT_NAME = "DevMatch-AI-P3-Hyperparameter-Tuning"

N_TRIALS = 30


def set_seed():
    """Make experiments reproducible."""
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
        f"Trial {experiment_number} | "
        f"Accuracy: {result['val_accuracy']:.4f} | "
        f"F1: {result['val_f1']:.4f} | "
        f"Best Epoch: {best_epoch}"
    )

    return result


def objective(trial):
    """One Optuna trial: one MLflow run and one trace."""

    config = {
        "lr": trial.suggest_float("lr", 0.001, 0.01, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "hidden1": trial.suggest_categorical("hidden1", [64, 128]),
        "hidden2": trial.suggest_categorical("hidden2", [32, 64]),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "optimizer": trial.suggest_categorical("optimizer", ["Adam", "SGD"]),
        "use_stars": trial.suggest_categorical("use_stars", [True, False]),
    }

    with mlflow.start_run(run_name=f"trial-{trial.number}"):
        with mlflow.start_span(name=f"trial-{trial.number}") as span:
            span.set_inputs(config)
            result = run_experiment(config, trial.number)
            span.set_outputs(result)

    saved = mlflow.get_trace(span.trace_id) is not None
    print(f"Trace {span.trace_id} saved: {saved}")

    trial.set_user_attr("result", result)

    return result["val_accuracy"]


def main():
    MODEL_DIR.mkdir(exist_ok=True)

    setup_mlflow(MLFLOW_EXPERIMENT_NAME)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(objective, n_trials=N_TRIALS)

    results = [trial.user_attrs["result"] for trial in study.trials]
    best_result = study.best_trial.user_attrs["result"]

    results_path = MODEL_DIR / "optuna_results.json"
    best_path = MODEL_DIR / "optuna_best_config.json"

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    with open(best_path, "w", encoding="utf-8") as file:
        json.dump(best_result, file, indent=4)

    print("\nBest configuration:")
    for key, value in best_result.items():
        print(f"{key}: {value}")

    print(f"\nAll {N_TRIALS} trials logged to MLflow.")
    print("Note: Test data was NOT used during tuning.")


if __name__ == "__main__":
    main()