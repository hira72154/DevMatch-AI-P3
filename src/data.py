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
REFERENCE_DATE = pd.Timestamp("2026-12-08", tz="UTC")

NUMERIC = ["stars", "forks", "size_kb", "repo_age_days",
           "days_since_push", "topics_count", "description_len"]
BINARY = ["has_wiki", "has_projects", "has_discussions", "has_license"]
CATEGORICAL = ["language"]


def load_data():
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

    X = df[NUMERIC + BINARY + CATEGORICAL]
    y = (df["good_first_issue_count"] >= 1).astype(int)
    return X, y


def split_data(X, y):
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.2, random_state=SEED, stratify=y_rest)
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(use_stars=True):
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
    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    preprocessor = build_preprocessor(use_stars)
    X_train = preprocessor.fit_transform(X_train)
    X_val = preprocessor.transform(X_val)
    X_test = preprocessor.transform(X_test)

    if save:
        joblib.dump(preprocessor, PREPROCESSOR_PATH)

    return {"train": (X_train, y_train.to_numpy()),
            "val": (X_val, y_val.to_numpy()),
            "test": (X_test, y_test.to_numpy())}
