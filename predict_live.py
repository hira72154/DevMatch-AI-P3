import os
import argparse

import joblib
import mlflow
import numpy as np
import pandas as pd
import requests
import torch
from dotenv import load_dotenv

from src.model import RepoClassifier
from src.tracking import setup_mlflow
from src.data import (
    REFERENCE_DATE,
    NUMERIC,
    BINARY,
    CATEGORICAL,
    PREPROCESSOR_PATH,
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

load_dotenv()

TOKEN = os.getenv("GITHUB_TOKEN")

HEADERS = {
    "Accept": "application/vnd.github+json"
}

if TOKEN:
    HEADERS["Authorization"] = f"Bearer {TOKEN}"

ROOT = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(ROOT, "models", "best_model.pth")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# --------------------------------------------------
# Load trained PyTorch model and preprocessor
# --------------------------------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

preprocessor = joblib.load(PREPROCESSOR_PATH)

model = RepoClassifier(
    n_inputs=checkpoint["input_size"],
    hidden1=checkpoint["hidden1"],
    hidden2=checkpoint["hidden2"],
    dropout=checkpoint["dropout"],
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print(f"Using device: {DEVICE}")
print("PyTorch model loaded successfully!")

# --------------------------------------------------
# Fetch GitHub repository
# --------------------------------------------------

@mlflow.trace
def fetch_repo(full_name):
    url = f"https://api.github.com/repos/{full_name}"

    response = requests.get(
        url,
        headers=HEADERS,
        timeout=30
    )

    response.raise_for_status()
    return response.json()

# --------------------------------------------------
# Build features exactly like training data
# --------------------------------------------------

@mlflow.trace
def build_live_features(repo):

    created = pd.to_datetime(repo["created_at"], utc=True)
    pushed = pd.to_datetime(repo["pushed_at"], utc=True)

    features = pd.DataFrame([{
        "stars": repo["stargazers_count"],
        "forks": repo["forks_count"],
        "size_kb": repo["size"],

        "repo_age_days": (
            REFERENCE_DATE - created
        ).days,

        "days_since_push": (
            REFERENCE_DATE - pushed
        ).days,

        "topics_count": len(repo.get("topics", [])),

        "description_len": len(
            repo.get("description") or ""
        ),

        "has_wiki": int(bool(repo.get("has_wiki"))),

        "has_projects": int(bool(repo.get("has_projects"))),

        "has_discussions": int(
            bool(repo.get("has_discussions"))
        ),

        "has_license": int(
            repo.get("license") is not None
        ),

        "language": repo.get("language") or np.nan,
    }])

    return features[NUMERIC + BINARY + CATEGORICAL]

# --------------------------------------------------
# Predict repository
# --------------------------------------------------

@mlflow.trace
def predict_live(full_name):

    repo = fetch_repo(full_name)

    features = build_live_features(repo)

    # Apply the same fitted preprocessing used in training
    X = preprocessor.transform(features)

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():

        outputs = model(X_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        probability = float(probabilities[0][1].item())

        prediction = int(
            torch.argmax(probabilities, dim=1).item()
        )

    result = {
        "repository": repo["full_name"],
        "prediction": (
            "Beginner Friendly"
            if prediction == 1
            else "Not Beginner Friendly"
        ),
        "beginner_friendly_probability": round(
            probability * 100, 2
        ),
        "github_url": repo["html_url"],
    }

    return result

# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="DevMatch AI - PyTorch Live Prediction"
    )

    parser.add_argument(
        "repository",
        help="GitHub repository in owner/repo format"
    )

    args = parser.parse_args()

    setup_mlflow("DevMatch-AI-P3-Live-Prediction")

    try:

        result = predict_live(args.repository)

        print("\n" + "=" * 50)
        print("DEVMATCH AI - LIVE PREDICTION")
        print("=" * 50)

        for key, value in result.items():
            print(f"{key}: {value}")

        print("=" * 50)

    except requests.HTTPError as error:

        if error.response is not None and error.response.status_code == 404:
            print("Repository not found. Check owner/repo name.")
        else:
            print(f"GitHub API error: {error}")

    except Exception as error:
        print(f"Prediction failed: {error}")