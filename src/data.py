"""Load the GitHub dataset, build features, split it and preprocess it."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "raw" / "repos_raw.csv"
PREPROCESSOR_PATH = ROOT / "models" / "preprocessor.joblib"

SEED = 42
# Fixed date (data was collected up to 7 Dec 2026), so features never change between runs
REFERENCE_DATE = pd.Timestamp("2026-12-08", tz="UTC")

NUMERIC = ["stars", "forks", "size_kb", "repo_age_days",
           "days_since_push", "topics_count", "description_len"]
BINARY = ["has_wiki", "has_projects", "has_discussions", "has_license"]
CATEGORICAL = ["language"]


def load_data():
    """Read the CSV, remove duplicate repositories, return features X and target y."""
    df = pd.read_csv(CSV_PATH)
    df = df.drop_duplicates(subset="id")

    created = pd.to_datetime(df["created_at"], utc=True)
    pushed = pd.to_datetime(df["pushed_at"], utc=True)
    df["repo_age_days"] = (REFERENCE_DATE - created).dt.days
    df["days_since_push"] = (REFERENCE_DATE - pushed).dt.days
    df["topics_count"] = df["topics"].fillna("").apply(
        lambda t: len([x for x in t.split(",") if x]))
    df["description_len"] = df["description"].fillna("").str.len()
    df["has_license"] = df["license"].notna().astype(int)
    for col in ["has_wiki", "has_projects", "has_discussions"]:
        df[col] = df[col].fillna(False).astype(int)

    # open_issues is left out because it contains the good first issues (leakage)
    X = df[NUMERIC + BINARY + CATEGORICAL]
    y = (df["good_first_issue_count"] >= 1).astype(int)
    return X, y


def split_data(X, y):
    """Split into train (64%), validation (16%) and test (20%)."""
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.2, random_state=SEED, stratify=y_rest)
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(use_stars=True):
    """Impute + scale numbers, impute flags, one-hot encode the language."""
    numeric = NUMERIC if use_stars else [c for c in NUMERIC if c != "stars"]
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]), CATEGORICAL),
    ])


def prepare_data(use_stars=True, save=False):
    """Return (X, y) arrays for train, val and test. Fitted on train only."""
    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    preprocessor = build_preprocessor(use_stars)
    X_train = preprocessor.fit_transform(X_train)   # learns from train only
    X_val = preprocessor.transform(X_val)           # only applies
    X_test = preprocessor.transform(X_test)         # only applies

    if save:
        joblib.dump(preprocessor, PREPROCESSOR_PATH)

    return {"train": (X_train, y_train.to_numpy()),
            "val": (X_val, y_val.to_numpy()),
            "test": (X_test, y_test.to_numpy())}