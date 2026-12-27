# DevMatch AI – Project 3

## PyTorch and MLflow Extension

Project 3 extends the existing DevMatch AI machine learning project using the dataset and baseline implementation developed in Project 2.

### Dataset

- Reuses the existing dataset of 1,200 GitHub repositories.
- Dataset file: `data/raw/repos_raw.csv`
- No new GitHub API extraction is required for this project.

### Existing Baseline

- Scikit-learn trained model: `models/devmatch_model.joblib`
- Existing evaluation metrics: `models/metrics.json`
- Existing notebooks and preprocessing reference.

### Project 3 Objectives

- Reuse and validate the existing dataset.
- Develop a PyTorch-based machine learning model.
- Implement model training and evaluation.
- Track experiments and metrics using MLflow.
- Compare the new model with the existing baseline.

## Current Status

The PyTorch model, training, evaluation, hyperparameter tuning and MLflow tracking (local or Databricks) are implemented.

## Results on the Test Set (240 repositories)

| Metric    | Random Forest (baseline) | PyTorch Neural Network |
| --------- | ------------------------ | ---------------------- |
| Accuracy  | 82.08%                   | 67.50%                 |
| Precision | 80.74%                   | 69.67%                 |
| Recall    | 86.51%                   | 67.46%                 |
| F1 Score  | 83.52%                   | 68.55%                 |

The Random Forest baseline performs better than the PyTorch model on this dataset.

## Hyperparameter Tuning with Optuna

30 trials were run, maximising validation accuracy. The best was trial 27:

- Validation accuracy: 70.31%, validation F1: 0.7107
- Learning rate: 0.00237, batch size: 32, hidden layers: 64 and 32
- Dropout: 0.325, optimizer: Adam, use stars: True

These are validation scores. The test results above come from the model configured in `src/train.py`, not from the Optuna best settings.

## Experiment Tracking

Each Optuna trial is logged as an MLflow run and a trace. Live predictions are also traced.

## Setup

```bash
pip install -r requirements.txt
```

For Databricks, create a `.env` file in the project root (never commit it):

```
DATABRICKS_HOST=https://<workspace>.cloud.databricks.com
DATABRICKS_TOKEN=<token>
DATABRICKS_USER=<your-email>
DATABRICKS_EXPERIMENT=<experiment-name>
```

Without `DATABRICKS_HOST`, MLflow uses the local `mlflow.db`.

## Usage

```bash
python -m src.tune
python -m src.train
python -m src.evaluate
python predict_live.py scikit-learn/scikit-learn
```

On Windows PowerShell, run `$env:PYTHONUTF8="1"` first.
