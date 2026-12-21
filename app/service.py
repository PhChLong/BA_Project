"""Logic gán segment, dùng chung cho API và dashboard (Module 6)."""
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
    #! pipeline.joblib được pickle với module `features` -> thiếu src/ trong sys.path thì joblib.load lỗi
    sys.path.insert(0, str(ROOT / "src"))

from features import RAW_COLUMNS  # noqa: E402

KEYS: list[str] = ["code_module", "code_presentation", "id_student"]
MIXED_CLUSTER: int = 1  #?: "Quiet Mainstream Learners", 44% Fail/Withdrawn nên cần thêm luật phụ
FADE_RECENCY: float = 0.3  #?: im lặng hơn 30% thời lượng khóa
FADE_TREND: float = 0.05  #?: dưới 5% số click nằm ở nửa sau khóa
DEFAULT_LOG_PATH: Path = ROOT / "logs" / "predictions.jsonl"


class SegmentService:
    """Load model + persona một lần, sau đó gán segment cho learner."""

    #@ Load pipeline và persona, dừng ngay nếu cluster_id hai bên không khớp
    def __init__(self, models_dir: Path = ROOT / "models") -> None:
        self.pipeline: Pipeline = joblib.load(models_dir / "pipeline.joblib")
        self.personas: dict[int, dict[str, Any]] = {
            int(key): value
            for key, value in json.loads((models_dir / "persona_mapping.json").read_text(encoding="utf-8")).items()
        }
        self.n_clusters: int = int(self.pipeline.named_steps["kmeans"].n_clusters)
        if set(self.personas) != set(range(self.n_clusters)):
            raise RuntimeError("persona_mapping.json không khớp cluster_id của pipeline.joblib")

    #@ Gán segment cho nhiều learner; trả về cluster_id, fade_alert, segment_margin theo từng dòng
    def assign(self, raw: pd.DataFrame) -> pd.DataFrame:
        features: pd.DataFrame = self.pipeline.named_steps["features"].transform(raw[RAW_COLUMNS])
        distances: np.ndarray = self.pipeline[1:].transform(features)  #?: khoảng cách tới từng tâm cụm, shape (n, k)
        labels: np.ndarray = distances.argmin(axis=1)
        nearest: np.ndarray = np.sort(distances, axis=1)[:, :2]  #?: hai tâm gần nhất
        fading: pd.Series = (features["recency_frac"] > FADE_RECENCY) | (features["activity_trend"] <= FADE_TREND)
        return pd.DataFrame(
            {
                "cluster_id": labels,
                "fade_alert": (labels == MIXED_CLUSTER) & fading.to_numpy(),
                "segment_margin": 1.0 - nearest[:, 0] / np.maximum(nearest[:, 1], 1e-12),
            },
            index=raw.index,
        )

    #@ Gán segment cho 1 learner, kèm tên persona và khuyến nghị
    def predict_one(self, activity: dict[str, Any]) -> dict[str, Any]:
        row: pd.Series = self.assign(pd.DataFrame([activity])).iloc[0]
        cluster_id: int = int(row["cluster_id"])
        persona: dict[str, Any] = self.personas[cluster_id]
        return {
            "cluster_id": cluster_id,
            "persona_name": persona["persona_name"],
            "persona_name_vi": persona["persona_name_vi"],
            "risk_level": persona["risk_level"],
            "recommendations": persona["recommendations"],
            "fade_alert": bool(row["fade_alert"]),
            "segment_margin": round(float(row["segment_margin"]), 4),
        }


#@ Đọc bảng learner đã làm sạch, dùng cho tra cứu theo id_student
def load_learners(path: Path = ROOT / "data" / "processed" / "clean.csv") -> pd.DataFrame:
    columns: list[str] = KEYS + ["final_result"] + RAW_COLUMNS
    return pd.read_csv(path, usecols=columns)


#@ Đổi 1 dòng DataFrame thành dict JSON được (NaN -> None, kiểu numpy -> kiểu Python)
def row_to_activity(row: pd.Series) -> dict[str, Any]:
    return {
        column: None if pd.isna(row[column]) else getattr(row[column], "item", lambda value=row[column]: value)()
        for column in RAW_COLUMNS
    }


class PredictionLogger:
    """Ghi mỗi request thành 1 dòng JSON, làm đầu vào cho monitoring (Module 7)."""

    #@ Đường dẫn log lấy từ biến môi trường PREDICTION_LOG nếu có
    def __init__(self, path: Path | None = None) -> None:
        self.path: Path = path or Path(os.environ.get("PREDICTION_LOG", str(DEFAULT_LOG_PATH)))
        self.lock: threading.Lock = threading.Lock()  #?: FastAPI chạy endpoint sync trên nhiều thread

    #@ Thêm 1 bản ghi input + output + timestamp vào file log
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
