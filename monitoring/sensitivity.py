"""Measure how sensitive the monitoring rules are: false alarms by batch size, and detection of partial drift.

Run from the repository root:  python -m monitoring.sensitivity
Output: monitoring/reports/sensitivity.json (read by report/make_figures.py)
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from app.service import RAW_COLUMNS, ROOT, SegmentService
from monitoring.drift import SEED, cluster_stability, evaluate_triggers, feature_drift
from monitoring.run_monitoring import REPORTS, degrade

BATCH_SIZES: list[int] = [200, 300, 500, 1_000, 2_000]
DEGRADED_SHARES: list[float] = [0.3, 0.5]
DRIFT_BATCH: int = 2_000
N_BATCHES: int = 120
N_DRIFT_BATCHES: int = 40


#@ Measure the % of batches that fire at least one rule; the silhouette rule is left out because it costs O(n^2) per batch
def main() -> dict[str, Any]:
    raw: pd.DataFrame = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")[RAW_COLUMNS]
    model = SegmentService().pipeline
    reference: pd.DataFrame = model.named_steps["features"].transform(raw).reset_index(drop=True)
    degraded: pd.DataFrame = model.named_steps["features"].transform(degrade(raw)).reset_index(drop=True)
    scaler = model.named_steps["scaler"]
    ref_points: np.ndarray = scaler.transform(reference)
    ref_labels: np.ndarray = model.named_steps["kmeans"].predict(ref_points)
    rng: np.random.Generator = np.random.default_rng(SEED)

    #@ True if the batch fires at least one rule
    def fires(batch: pd.DataFrame) -> bool:
        points: np.ndarray = scaler.transform(batch)
        labels: np.ndarray = model.named_steps["kmeans"].predict(points)
        clusters: list[dict[str, Any]] = cluster_stability(model, ref_points, ref_labels, points, labels)
        return any(rule["fired"] for rule in evaluate_triggers(feature_drift(reference, batch), clusters, None, None))

    false_alarm: dict[str, float] = {}
    for size in BATCH_SIZES:
        fired: list[bool] = [fires(reference.iloc[rng.choice(len(reference), size, replace=False)]) for _ in range(N_BATCHES)]
        false_alarm[str(size)] = round(float(np.mean(fired) * 100), 1)

    detection: dict[str, float] = {}
    for share in DEGRADED_SHARES:
        fired = []
        for _ in range(N_DRIFT_BATCHES):
            rows: np.ndarray = rng.choice(len(reference), DRIFT_BATCH, replace=False)
            cut: int = int(DRIFT_BATCH * share)  #?: the first part of the batch is degraded, the rest stays unchanged
            fired.append(fires(pd.concat([degraded.iloc[rows[:cut]], reference.iloc[rows[cut:]]])))
        detection[str(share)] = round(float(np.mean(fired) * 100), 1)

    result: dict[str, Any] = {
        "n_batches": N_BATCHES, "false_alarm_pct": false_alarm,
        "drift_batch_size": DRIFT_BATCH, "n_drift_batches": N_DRIFT_BATCHES, "detection_pct": detection,
    }
    (REPORTS / "sensitivity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
