"""Segment assignment logic, shared by the API and the dashboard (Module 6)."""
from __future__ import annotations

import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

ROOT: Path = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    #! pipeline.joblib was pickled with the module `features` -> joblib.load fails if src/ is not on sys.path
    sys.path.insert(0, str(ROOT / "src"))

from features import RAW_COLUMNS  # noqa: E402

KEYS: list[str] = ["code_module", "code_presentation", "id_student"]
MIXED_CLUSTER: int = 1  #?: "Quiet Mainstream Learners": 44% Fail/Withdrawn, so it needs a secondary rule
FADE_RECENCY: float = 0.3  #?: silent for more than 30% of the course
FADE_TREND: float = 0.05  #?: at most 5% of the clicks fall in the second half of the course
DEFAULT_LOG_PATH: Path = ROOT / "logs" / "predictions.jsonl"


class SegmentService:
    """Load the model and personas once, then assign learners to segments."""

    #@ Load the pipeline and personas; stop at once if their cluster ids do not match
    def __init__(self, models_dir: Path = ROOT / "models") -> None:
        self.pipeline: Pipeline = joblib.load(models_dir / "pipeline.joblib")
        self.personas: dict[int, dict[str, Any]] = {
            #?: persona_name_vi is dropped because the app and API are in English
            int(key): {field: content for field, content in value.items() if field != "persona_name_vi"}
            for key, value in json.loads((models_dir / "persona_mapping.json").read_text(encoding="utf-8")).items()
        }
        self.n_clusters: int = int(self.pipeline.named_steps["kmeans"].n_clusters)
        if set(self.personas) != set(range(self.n_clusters)):
            raise RuntimeError("persona_mapping.json does not match the cluster ids of pipeline.joblib")

    #@ Assign many learners; returns cluster_id, fade_alert and segment_margin per row
    def assign(self, raw: pd.DataFrame) -> pd.DataFrame:
        features: pd.DataFrame = self.pipeline.named_steps["features"].transform(raw[RAW_COLUMNS])
        distances: np.ndarray = self.pipeline[1:].transform(features)  #?: distance to each cluster center, shape (n, k)
        labels: np.ndarray = distances.argmin(axis=1)
        nearest: np.ndarray = np.sort(distances, axis=1)[:, :2]  #?: two nearest centers
        fading: pd.Series = (features["recency_frac"] > FADE_RECENCY) | (features["activity_trend"] <= FADE_TREND)
        return pd.DataFrame(
            {
                "cluster_id": labels,
                "fade_alert": (labels == MIXED_CLUSTER) & fading.to_numpy(),
                "segment_margin": 1.0 - nearest[:, 0] / np.maximum(nearest[:, 1], 1e-12),
            },
            index=raw.index,
        )

    #@ Assign one learner, with persona name and recommendations
    def predict_one(self, activity: dict[str, Any]) -> dict[str, Any]:
        row: pd.Series = self.assign(pd.DataFrame([activity])).iloc[0]
        cluster_id: int = int(row["cluster_id"])
        persona: dict[str, Any] = self.personas[cluster_id]
        return {
            "cluster_id": cluster_id,
            "persona_name": persona["persona_name"],
            "risk_level": persona["risk_level"],
            "recommendations": persona["recommendations"],
            "fade_alert": bool(row["fade_alert"]),
            "segment_margin": round(float(row["segment_margin"]), 4),
        }


#@ Read the cleaned learner table, used for lookup by id_student
def load_learners(path: Path = ROOT / "data" / "processed" / "clean.csv") -> pd.DataFrame:
    columns: list[str] = KEYS + ["final_result"] + RAW_COLUMNS
    return pd.read_csv(path, usecols=columns)


#@ Turn one DataFrame row into a JSON-ready dict (NaN -> None, numpy types -> Python types)
def row_to_activity(row: pd.Series) -> dict[str, Any]:
    return {
        column: None if pd.isna(row[column]) else getattr(row[column], "item", lambda value=row[column]: value)()
        for column in RAW_COLUMNS
    }


class PredictionLogger:
    """Write each request as one JSON line, the input of monitoring (Module 7)."""

    #@ The log path comes from the environment variable PREDICTION_LOG if it is set
    def __init__(self, path: Path | None = None) -> None:
        self.path: Path = path or Path(os.environ.get("PREDICTION_LOG", str(DEFAULT_LOG_PATH)))
        self.lock: threading.Lock = threading.Lock()  #?: FastAPI runs sync endpoints on several threads

    #@ Append one record (input, output, timestamp) to the log file
    def write(self, activity: dict[str, Any], prediction: dict[str, Any]) -> None:
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "input": activity,
            "output": {key: prediction[key] for key in ("cluster_id", "fade_alert", "segment_margin")},
        }
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
