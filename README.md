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
| Accuracy  | 82.08%                   | 66.25%                 |
| Precision | 80.74%                   | 67.44%                 |
| Recall    | 86.51%                   | 69.05%                 |
| F1 Score  | 83.52%                   | 68.24%                 |

The Random Forest baseline performs better than the PyTorch model on this dataset.

## Hyperparameter Tuning with Optuna

30 trials were run, maximising validation accuracy. The best was trial 27:

- Validation accuracy: 70.31%, validation F1: 0.7107
- Learning rate: 0.00237, batch size: 32, hidden layers: 64 and 32
- Dropout: 0.325, optimizer: Adam, use stars: True

These are validation scores. `src/train.py` trains the final model with these settings, and the test results above come from that model.

An earlier model (learning rate 0.001, batch size 64, dropout 0.5) was tested first and scored 67.50% accuracy. The final settings were chosen by validation accuracy, not by the test score. The difference is small for 240 test rows.

## Overfitting

Validation loss is lowest at epoch 9 (0.6146). After that the training loss keeps falling while the validation loss rises. Dropout and early stopping (patience 10) are used, and the weights from epoch 9 are kept.

## Limitations

- Stars partly reveal the target because of how the data was collected: only the top repositories of each star range were fetched. Results without stars are lower.
- The dataset is small (1,200 rows), which suits tree models better than neural networks.

## Team

- Noor Alishba: data preparation, splits, PyTorch Dataset, neural network (`src/data.py`, `src/dataset.py`, `src/model.py`)
- Hira Nadeem: DataLoader, training, tuning, MLflow tracking, evaluation (`src/train.py`, `src/tune.py`, `src/evaluate.py`, `src/tracking.py`)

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
python predict_from_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
streamlit run app.py
```

On Windows PowerShell, run `$env:PYTHONUTF8="1"` first.
