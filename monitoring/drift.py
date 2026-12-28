"""Các phép đo drift và luật re-clustering (Module 7). Không đọc/ghi file."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

SEED: int = 42
PSI_BINS: int = 10
SILHOUETTE_SAMPLE: int = 5_000  #?: silhouette tốn O(n^2) nên tính trên mẫu cố định

# ───────────── Ngưỡng ─────────────
MIN_BATCH: int = 1_000  #?: đo trên 120 batch ngẫu nhiên không drift: 200 dòng báo nhầm 24%, 500 dòng 4%, 1,000 dòng 0%
PSI_DRIFT: float = 0.2  #?: mốc PSI thông dụng: < 0.1 ổn định, 0.1-0.2 dịch nhẹ, > 0.2 drift
MAX_DRIFT_SHARE: float = 0.30
MAX_SEGMENT_CHANGE: float = 10.0  #?: điểm phần trăm
WARN_SEGMENT_CHANGE: float = 5.0  #?: cảnh báo sớm; 2014J đổi 9.69 điểm, sát ngưỡng 10 nên cần người xem
MAX_SILHOUETTE_DROP: float = 0.10
MAX_CENTROID_SHIFT: float = 0.25  #?: tâm cụm đi 1/4 quãng đường tới tâm cụm gần nhất


#@ PSI giữa 2 mẫu; mép bin là decile của reference
def psi(reference: pd.Series, current: pd.Series) -> float:
    edges: np.ndarray = np.unique(np.quantile(reference, np.linspace(0, 1, PSI_BINS + 1)[:-1]))
    #?: side="left" -> giá trị bằng mép thấp nhất (thường là 0) có bin riêng, cần cho feature nhiều số 0
    n_bins: int = len(edges) + 1
    ref_share: np.ndarray = np.bincount(np.searchsorted(edges, reference, side="left"), minlength=n_bins) / len(reference)
    cur_share: np.ndarray = np.bincount(np.searchsorted(edges, current, side="left"), minlength=n_bins) / len(current)
    ref_share = np.clip(ref_share, 1e-4, None)  #?: tránh log(0) khi 1 bin rỗng
    cur_share = np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


#@ Bảng drift theo từng feature: PSI, KS và median hai bên
def feature_drift(reference: pd.DataFrame, current: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in reference.columns:
        score: float = psi(reference[name], current[name])
        ks = ks_2samp(reference[name], current[name])
        rows.append(
            {
                "feature": name,
                "psi": round(score, 4),
                #?: với hàng nghìn dòng, p-value luôn rất nhỏ -> chỉ báo cáo KS, không dùng để kết luận
                "ks_statistic": round(float(ks.statistic), 4),
                "ks_pvalue": float(f"{ks.pvalue:.3g}"),
                "reference_median": round(float(reference[name].median()), 4),
                "current_median": round(float(current[name].median()), 4),
                "drifted": score > PSI_DRIFT,
            }
        )
    return rows


#@ Silhouette trên mẫu cố định; None nếu batch chỉ rơi vào 1 cụm
def sampled_silhouette(points: np.ndarray, labels: np.ndarray) -> float | None:
    picked: np.ndarray = np.random.RandomState(SEED).permutation(len(points))[:SILHOUETTE_SAMPLE]
    n_labels: int = len(set(labels[picked]))
    if n_labels < 2 or n_labels >= len(picked):
        return None
    return round(float(silhouette_score(points[picked], labels[picked])), 4)


#@ Kích thước cụm và độ dịch tâm cụm giữa reference và batch, trong không gian đã scale của model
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
        if in_cur.sum() >= 30:  #?: ít hơn 30 learner thì tâm cụm chủ yếu là nhiễu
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


#@ Áp ngưỡng lên các phép đo. Luật "recluster" bị vi phạm -> cần train lại;
#@ chỉ luật "investigate" bị vi phạm -> cần người xem lại, chưa cần train lại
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


#@ Chạy toàn bộ phép đo cho 1 batch. Input: feature đã engineer nhưng chưa scale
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
