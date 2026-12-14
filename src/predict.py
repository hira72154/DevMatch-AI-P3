"""Load the saved DevMatch AI model and predict whether a GitHub repository
is beginner-friendly.

Usage (from the project root):
    python src/predict.py pallets/flask
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("GITHUB_TOKEN")
HEADERS = {"Accept": "application/vnd.github+json"}
if TOKEN:
    HEADERS["Authorization"] = f"Bearer {TOKEN}"

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "devmatch_model.joblib")
model = joblib.load(MODEL_PATH)


def fetch_repo(full_name):
    """Fetch repository metadata from the GitHub API, e.g. 'pallets/flask'."""
    r = requests.get(f"https://api.github.com/repos/{full_name}", headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def build_features(repo):
    """Build the same features that were used to train the model in the notebook.

    `open_issues` is not used because it would leak the target.
    """
    now = pd.Timestamp.now(tz="UTC")
    created = pd.to_datetime(repo["created_at"], utc=True)
    pushed = pd.to_datetime(repo["pushed_at"], utc=True)
    return pd.DataFrame([{
        "stars": repo["stargazers_count"],
        "forks": repo["forks_count"],
        "size_kb": repo["size"],
        "repo_age_days": (now - created).days,
        "days_since_push": (now - pushed).days,
        "topics_count": len(repo.get("topics", [])),
        "description_len": len(repo.get("description") or ""),
        "has_wiki": int(bool(repo.get("has_wiki"))),
        "has_projects": int(bool(repo.get("has_projects"))),
        "has_discussions": int(bool(repo.get("has_discussions"))),
        "has_license": int(repo.get("license") is not None),
        "language": repo.get("language") or np.nan,
    }])


def predict_repo(full_name):
    """Return the prediction and probability for one repository."""
    repo = fetch_repo(full_name)
    X = build_features(repo)
    label = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0][1])
    return {
        "repo": full_name,
        "beginner_friendly": bool(label),
        "probability": round(prob, 3),
        "url": repo["html_url"],
    }


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "pallets/flask"
    try:
        print(predict_repo(name))
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            print(f"Repo '{name}' not found. Use the format owner/repo (for example pallets/flask).")
        else:
            raise