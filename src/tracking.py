"""Shared MLflow setup: Databricks if configured, otherwise local SQLite."""

import os
from pathlib import Path

import mlflow
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def setup_mlflow(experiment_name):
    load_dotenv(ROOT / ".env")

    if os.getenv("DATABRICKS_HOST"):
        mlflow.set_tracking_uri("databricks")
        user = os.environ["DATABRICKS_USER"]
        name = os.environ["DATABRICKS_EXPERIMENT"]
        mlflow.set_experiment(f"/Users/{user}/{name}")
    else:
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment(experiment_name)

    print("MLflow tracking URI:", mlflow.get_tracking_uri())