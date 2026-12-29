"""Tests of the API and the assignment logic.  Run from the repository root:  python -m pytest"""
from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.schemas import LearnerActivity
from app.service import ROOT, SegmentService, load_learners, row_to_activity

EXAMPLE: dict[str, Any] = LearnerActivity.model_config["json_schema_extra"]["example"]  # type: ignore[index]


#@ Client whose log goes to a temporary folder, away from the real log
@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "predictions.jsonl"))
    with TestClient(app) as test_client:
        yield test_client


#@ /health reports the number of clusters and learners
def test_health(client: TestClient) -> None:
    body: dict[str, Any] = client.get("/health").json()
    assert body == {"status": "ok", "n_clusters": 4, "n_learners": 32593}


#@ The service must reproduce the labels delivered by ML Modeling on all rows
def test_assign_matches_delivered_labels() -> None:
    labels: pd.DataFrame = pd.read_csv(ROOT / "data" / "processed" / "cluster_labels.csv")
    assigned: pd.DataFrame = SegmentService().assign(load_learners())
    assert (assigned["cluster_id"] == labels["cluster"]).all()
    assert assigned["segment_margin"].between(0, 1).all()
    assert set(assigned.loc[assigned["fade_alert"], "cluster_id"]) == {1}


#@ Send one real learner per cluster through /predict and compare the label
def test_predict_each_cluster(client: TestClient) -> None:
    learners: pd.DataFrame = load_learners()
    labels: pd.Series = pd.read_csv(ROOT / "data" / "processed" / "cluster_labels.csv")["cluster"]
    for cluster in range(4):
        row: pd.Series = learners[labels == cluster].iloc[0]
        response = client.post("/predict", json=row_to_activity(row))
        assert response.status_code == 200, response.text
        assert response.json()["cluster_id"] == cluster
        assert set(response.json()["recommendations"]) == {"content", "pacing", "support"}


#@ Real rows of clean.csv must pass validation, otherwise the rules are too strict
def test_schema_accepts_all_real_rows() -> None:
    for _, row in load_learners().sample(3000, random_state=0).iterrows():
        LearnerActivity(**row_to_activity(row))


#@ Each valid request writes exactly one log line
def test_predict_is_logged(client: TestClient, tmp_path: Path) -> None:
    client.post("/predict", json=EXAMPLE)
    lines: list[str] = (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record: dict[str, Any] = json.loads(lines[0])
    assert record["input"]["active_days"] == EXAMPLE["active_days"]
    assert set(record) == {"timestamp", "input", "output"}


#@ Input that is out of range, contradictory or misnamed must be rejected
@pytest.mark.parametrize(
    "change",
    [
        {"video_completion_rate": 1.5},
        {"active_days": -1},
        {"pct_on_time": 120},
        {"clicks_second_half": 99999},
        {"active_days": 0},
        {"last_activity_date": None},
        {"last_activity_date": 300},
        {"final_result": "Pass"},
    ],
)
def test_invalid_input(client: TestClient, change: dict[str, Any]) -> None:
    assert client.post("/predict", json=EXAMPLE | change).status_code == 422


#@ A learner who was never active (many empty fields) belongs to cluster 0
def test_never_active_learner(client: TestClient) -> None:
    empty: dict[str, Any] = {key: 0 for key in EXAMPLE} | {
        "module_presentation_length": 268,
        "last_activity_date": None,
        "days_to_first_activity_since_open": None,
        "pct_on_time": None,
    }
    assert client.post("/predict", json=empty).json()["cluster_id"] == 0


#@ Look up an existing and an unknown learner
def test_learner_lookup(client: TestClient) -> None:
    body: list[dict[str, Any]] = client.get("/learners/11391").json()
    assert body[0]["code_module"] == "AAA" and body[0]["cluster_id"] == 1
    assert client.get("/learners/1").status_code == 404
