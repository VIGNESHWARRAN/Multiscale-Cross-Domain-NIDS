import math
import os
from pathlib import Path

import mlflow

from phase2.config import OUTPUT_DIR


def init_mlflow(experiment_name: str = "AMCL-SetProto-Phase2") -> str:
    """Configure local SQLite MLflow tracking inside phase2/outputs/ and return URI."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    db_path = (OUTPUT_DIR / "mlflow.db").resolve()
    uri = f"sqlite:///{db_path.as_posix()}"
    mlflow.set_tracking_uri(uri)

    # Disable MLflow agent hint noise if present
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

    art_dir = (OUTPUT_DIR / "mlartifacts").resolve()
    art_dir.mkdir(parents=True, exist_ok=True)
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        mlflow.create_experiment(experiment_name, artifact_location=art_dir.as_uri())
    mlflow.set_experiment(experiment_name)
    return uri


def log_dict_metrics(metrics: dict, prefix: str = "") -> None:
    """Log all finite numeric entries from a dictionary to the active MLflow run."""
    clean = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if math.isfinite(float(v)):
                clean[f"{prefix}{k}"] = float(v)
    if clean:
        mlflow.log_metrics(clean)


def log_artifact_if_exists(path: Path, artifact_path: str | None = None) -> None:
    if path.exists():
        mlflow.log_artifact(str(path), artifact_path=artifact_path)
