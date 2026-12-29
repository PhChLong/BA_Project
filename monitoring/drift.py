"""Drift measures and re-clustering rules (Module 7). Reads and writes no files."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

SEED: int = 42
PSI_BINS: int = 10
SILHOUETTE_SAMPLE: int = 5_000  #?: silhouette costs O(n^2), so it uses a fixed sample

# ───────────── Thresholds ─────────────
MIN_BATCH: int = 1_000  #?: false alarms on 120 random batches without drift: 200 rows 20%, 500 rows 1%, 1,000 rows 0% (sensitivity.py)
PSI_DRIFT: float = 0.2  #?: common PSI levels: < 0.1 stable, 0.1-0.2 slight shift, > 0.2 drift
MAX_DRIFT_SHARE: float = 0.30
MAX_SEGMENT_CHANGE: float = 10.0  #?: percentage points
WARN_SEGMENT_CHANGE: float = 5.0  #?: early warning; 2014J changed by 9.69 points, just below the limit of 10, so a person should look
MAX_SILHOUETTE_DROP: float = 0.10
MAX_CENTROID_SHIFT: float = 0.25  #?: the center moved 1/4 of the way to the nearest other center


#@ PSI between two samples; bin edges are deciles of the reference
def psi(reference: pd.Series, current: pd.Series) -> float:
    edges: np.ndarray = np.unique(np.quantile(reference, np.linspace(0, 1, PSI_BINS + 1)[:-1]))
    #?: side="left" -> values equal to the lowest edge (often 0) get their own bin, needed for features with many zeros
    n_bins: int = len(edges) + 1
    ref_share: np.ndarray = np.bincount(np.searchsorted(edges, reference, side="left"), minlength=n_bins) / len(reference)
    cur_share: np.ndarray = np.bincount(np.searchsorted(edges, current, side="left"), minlength=n_bins) / len(current)
    ref_share = np.clip(ref_share, 1e-4, None)  #?: avoids log(0) for an empty bin
    cur_share = np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


#@ Drift table per feature: PSI, KS and both medians
def feature_drift(reference: pd.DataFrame, current: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in reference.columns:
        score: float = psi(reference[name], current[name])
        ks = ks_2samp(reference[name], current[name])
        rows.append(
            {
                "feature": name,
                "psi": round(score, 4),
                #?: with thousands of rows the p-value is almost always tiny -> KS is reported but not used in the rules
                "ks_statistic": round(float(ks.statistic), 4),
                "ks_pvalue": float(f"{ks.pvalue:.3g}"),
                "reference_median": round(float(reference[name].median()), 4),
                "current_median": round(float(current[name].median()), 4),
                "drifted": score > PSI_DRIFT,
            }
        )
    return rows


#@ Silhouette on a fixed sample; None if the batch falls into a single cluster
def sampled_silhouette(points: np.ndarray, labels: np.ndarray) -> float | None:
    picked: np.ndarray = np.random.RandomState(SEED).permutation(len(points))[:SILHOUETTE_SAMPLE]
    n_labels: int = len(set(labels[picked]))
    if n_labels < 2 or n_labels >= len(picked):
        return None
    return round(float(silhouette_score(points[picked], labels[picked])), 4)


#@ Cluster sizes and center shifts between reference and batch, in the scaled space of the model
def cluster_stability(
    model: Pipeline, ref_points: np.ndarray, ref_labels: np.ndarray, cur_points: np.ndarray, cur_labels: np.ndarray
) -> list[dict[str, Any]]:
    centroids: np.ndarray = model.named_steps["kmeans"].cluster_centers_
    rows: list[dict[str, Any]] = []
    for cluster in range(len(centroids)):
        in_ref: np.ndarray = ref_labels == cluster
        in_cur: np.ndarray = cur_labels == cluster
        gaps: np.ndarray = np.linalg.norm(np.delete(centroids, cluster, axis=0) - centroids[cluster], axis=1)
        shift: float | None = None
        if in_cur.sum() >= 30:  #?: with fewer than 30 learners the center is mostly noise
            moved: np.ndarray = cur_points[in_cur].mean(axis=0) - ref_points[in_ref].mean(axis=0)
            shift = round(float(np.linalg.norm(moved) / gaps.min()), 4)
        rows.append(
            {
                "cluster_id": cluster,
                "reference_pct": round(float(in_ref.mean() * 100), 2),
                "current_pct": round(float(in_cur.mean() * 100), 2),
                "change_points": round(float((in_cur.mean() - in_ref.mean()) * 100), 2),
                "centroid_shift": shift,
            }
        )
    return rows


#@ Apply the thresholds. A broken "recluster" rule -> retraining is needed;
#@ only "investigate" rules broken -> a person should review, no retraining yet
def evaluate_triggers(
    features: list[dict[str, Any]], clusters: list[dict[str, Any]], ref_sil: float | None, cur_sil: float | None
) -> list[dict[str, Any]]:
    shifts: list[float] = [row["centroid_shift"] for row in clusters if row["centroid_shift"] is not None]
    drop: float | None = None if ref_sil is None or cur_sil is None else round(ref_sil - cur_sil, 4)
    change: float = max(abs(row["change_points"]) for row in clusters)
    checks: list[tuple[str, str, float | None, float]] = [
        ("drift_share", "recluster", round(sum(r["drifted"] for r in features) / len(features), 4), MAX_DRIFT_SHARE),
        ("segment_change_points", "recluster", change, MAX_SEGMENT_CHANGE),
        ("silhouette_drop", "recluster", drop, MAX_SILHOUETTE_DROP),
        ("segment_change_warning", "investigate", change, WARN_SEGMENT_CHANGE),
        ("max_psi", "investigate", max(r["psi"] for r in features), PSI_DRIFT),
        ("max_centroid_shift", "investigate", max(shifts, default=None), MAX_CENTROID_SHIFT),
    ]
    return [
        {"rule": rule, "action": action, "value": value, "threshold": limit, "fired": value is not None and value > limit}
        for rule, action, value, limit in checks
    ]


#@ Run all measures on one batch. Input: engineered features, not yet scaled
def analyse(model: Pipeline, reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, Any]:
    if len(current) < MIN_BATCH:
        return {"status": "insufficient_data", "n_reference": len(reference), "n_current": len(current)}
    scaler = model.named_steps["scaler"]
    kmeans = model.named_steps["kmeans"]
    ref_points: np.ndarray = scaler.transform(reference)
    cur_points: np.ndarray = scaler.transform(current)
    ref_labels: np.ndarray = kmeans.predict(ref_points)
    cur_labels: np.ndarray = kmeans.predict(cur_points)

    features: list[dict[str, Any]] = feature_drift(reference, current)
    clusters: list[dict[str, Any]] = cluster_stability(model, ref_points, ref_labels, cur_points, cur_labels)
    ref_sil: float | None = sampled_silhouette(ref_points, ref_labels)
    cur_sil: float | None = sampled_silhouette(cur_points, cur_labels)
    triggers: list[dict[str, Any]] = evaluate_triggers(features, clusters, ref_sil, cur_sil)
    fired: set[str] = {row["action"] for row in triggers if row["fired"]}
    status: str = "recluster" if "recluster" in fired else "investigate" if "investigate" in fired else "ok"
    return {
        "status": status,
        "n_reference": len(reference),
        "n_current": len(current),
        "silhouette_reference": ref_sil,
        "silhouette_current": cur_sil,
        "triggers": triggers,
        "features": features,
        "clusters": clusters,
    }
