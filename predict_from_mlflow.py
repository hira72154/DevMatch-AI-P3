import joblib
import mlflow
import pandas as pd
import torch

from src.tracking import setup_mlflow

new_repo = pd.DataFrame([{
    "stars": 850, "forks": 120, "size_kb": 5000,
    "repo_age_days": 900, "days_since_push": 3,
    "topics_count": 6, "description_len": 70,
    "has_wiki": 1, "has_projects": 1, "has_discussions": 1, "has_license": 1,
    "language": "Python",
}])

setup_mlflow("DevMatch-AI-P3-Training")
runs = mlflow.search_runs(
    filter_string="run_name = 'best_tuned_training' and status = 'FINISHED'",
    order_by=["start_time DESC"], max_results=1)
if runs.empty:
    raise SystemExit("No training run found. Run first: python -m src.train")
run_id = runs.iloc[0]["run_id"]

model = mlflow.pytorch.load_model(f"runs:/{run_id}/pytorch_model", map_location="cpu")
preprocessor = joblib.load(mlflow.artifacts.download_artifacts(
    run_id=run_id, artifact_path="preprocessor.joblib"))

features = torch.tensor(preprocessor.transform(new_repo), dtype=torch.float32)
model.eval()
with torch.no_grad():
    probability = torch.softmax(model(features), dim=1)[0, 1].item()

print("MLflow run :", run_id)
print("Input shape:", tuple(features.shape))
print("Prediction :", "Beginner-friendly" if probability >= 0.5 else "Not beginner-friendly")
print("Probability of beginner-friendly:", round(probability, 3))
