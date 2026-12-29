"""Tests of the drift measures and re-clustering rules."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from app.service import RAW_COLUMNS, SegmentService, load_learners
from monitoring.drift import MIN_BATCH, analyse, evaluate_triggers, psi
from monitoring.run_monitoring import degrade


#@ PSI is 0 for identical samples and matches a hand-computed value for a 0/1 variable
def test_psi_values() -> None:
    half: pd.Series = pd.Series([0] * 50 + [1] * 50)
    skewed: pd.Series = pd.Series([0] * 80 + [1] * 20)
    expected: float = 0.3 * np.log(0.8 / 0.5) + (-0.3) * np.log(0.2 / 0.5)
    assert psi(half, half) == 0
    assert psi(half, skewed) == pytest.approx(expected)


#@ A feature that is all zeros in the reference (like forum) is still detected when the batch has other values
def test_psi_zero_inflated() -> None:
    assert psi(pd.Series(np.zeros(500)), pd.Series(np.ones(500))) > 1


#@ Each rule must fire on its own when its measure exceeds the threshold
@pytest.mark.parametrize(
    ("n_drifted", "change", "cur_sil", "expected"),
    [
        (0, 1.0, 0.42, set()),
        (0, 7.0, 0.42, {"segment_change_warning"}),
        (0, 12.0, 0.42, {"segment_change_warning", "segment_change_points"}),
        (0, 1.0, 0.30, {"silhouette_drop"}),
        (4, 1.0, 0.42, {"drift_share", "max_psi"}),
        (1, 1.0, 0.42, {"max_psi"}),
    ],
)
def test_triggers(n_drifted: int, change: float, cur_sil: float, expected: set[str]) -> None:
    features: list[dict[str, Any]] = [{"psi": 0.5 if i < n_drifted else 0.0, "drifted": i < n_drifted} for i in range(9)]
    clusters: list[dict[str, Any]] = [{"change_points": change, "centroid_shift": 0.0}]
    fired: set[str] = {row["rule"] for row in evaluate_triggers(features, clusters, 0.42, cur_sil) if row["fired"]}
    assert fired == expected


#@ Normal batch -> ok, degraded batch -> recluster, too small batch -> no conclusion
def test_analyse_end_to_end() -> None:
    model: Pipeline = SegmentService().pipeline
    transform = model.named_steps["features"].transform
    raw: pd.DataFrame = load_learners()[RAW_COLUMNS].sample(frac=1, random_state=1)
    batch: pd.DataFrame = raw.iloc[:3000]
    reference: pd.DataFrame = transform(raw.iloc[3000:])
    assert analyse(model, reference, transform(batch))["status"] == "ok"
    assert analyse(model, reference, transform(degrade(batch)))["status"] == "recluster"
    assert analyse(model, reference, transform(batch.iloc[: MIN_BATCH - 1]))["status"] == "insufficient_data"
