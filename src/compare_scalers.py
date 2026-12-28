"""Thí nghiệm: scaler x cách đo bài bỏ lỡ x k. Không ghi đè model đang deploy.

Chạy từ thư mục gốc repo:  python src/compare_scalers.py
Output: docs/experiments/scaler_comparison.csv, models/candidate/pipeline.joblib

Luật chọn, đặt trước khi chạy và không dùng final_result:
  1. ARI nửa mẫu >= 0.95, ARI refit theo cohort >= 0.90 ở cả 2 cách chia, cụm nhỏ nhất >= 5%, k trong 4..5
  2. Trong số đạt, lấy cấu hình có ARI cohort thấp nhất (của 2 cách chia) cao nhất
"""
from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from features import FeatureBuilder
from features_v2 import RAW_COLUMNS_V2, FeatureBuilderV2

ROOT: Path = Path(__file__).resolve().parent.parent
SEED: int = 42
SCALERS: dict[str, type] = {"robust": RobustScaler, "standard": StandardScaler, "minmax": MinMaxScaler}
BUILDERS: dict[str, type] = {"count": FeatureBuilder, "ratio": FeatureBuilderV2}
K_VALUES: tuple[int, ...] = (3, 4, 5)
N_HALVES: int = 100  #?: nghiệm kém của KMeans hiếm gặp, 5-20 lần có thể bỏ sót
FINAL_N_INIT: int = 50  #?: MinMax k=4 với n_init=10 hỏng 2/60 mẫu do kẹt nghiệm kém, n_init=50 thì 0/60
SYNTHETIC: list[str] = ["video_completion_rate", "log_forum_activity"]


#@ Fit scaler + KMeans trên `train`, trả về nhãn cho `target`
def fit_predict(scaler: str, k: int, train: pd.DataFrame, target: pd.DataFrame, seed: int = SEED) -> np.ndarray:
    model: Pipeline = Pipeline([("scaler", SCALERS[scaler]()), ("kmeans", KMeans(k, n_init=10, random_state=seed))])
    return model.fit(train).predict(target)


#@ ARI giữa model cũ áp lên cohort mới và model refit toàn bộ (cả scaler) trên cohort mới
def cohort_ari(scaler: str, k: int, features: pd.DataFrame, is_new: np.ndarray) -> float:
    new: pd.DataFrame = features[is_new]
    return adjusted_rand_score(fit_predict(scaler, k, features[~is_new], new), fit_predict(scaler, k, new, new))


#@ Đo 1 cấu hình: độ ổn định, kích thước cụm, phụ thuộc feature synthetic; cột outcome chỉ để kiểm tra
def evaluate(scaler: str, missed: str, k: int, data: pd.DataFrame) -> dict[str, Any]:
    features: pd.DataFrame = BUILDERS[missed]().fit(data).transform(data)
    labels: np.ndarray = fit_predict(scaler, k, features, features)
    halves: list[float] = []
    for seed in range(N_HALVES):
        half: pd.DataFrame = features.sample(frac=0.5, random_state=seed)
        halves.append(adjusted_rand_score(labels, fit_predict(scaler, k, half, features, seed)))
    cohort: pd.Series = data["code_presentation"]
    is_2014j: np.ndarray = (cohort == "2014J").to_numpy()
    before: pd.Series = pd.Series(labels[~is_2014j]).value_counts(normalize=True)
    after: pd.Series = pd.Series(labels[is_2014j]).value_counts(normalize=True)
    bad: pd.Series = data["final_result"].isin(["Fail", "Withdrawn"])
    bad_rate: pd.Series = bad.groupby(labels).mean()
    reduced: pd.DataFrame = features.drop(columns=SYNTHETIC)
    return {
        "scaler": scaler,
        "missed": missed,
        "k": k,
        #?: mỗi scaler có thang khoảng cách riêng -> chỉ so silhouette trong cùng scaler
        "silhouette": silhouette_score(SCALERS[scaler]().fit_transform(features), labels, sample_size=8000, random_state=SEED),
        "half_ari_min": min(halves),
        "half_ari_failures": sum(value < 0.95 for value in halves),
        "cohort_ari_2013_2014": cohort_ari(scaler, k, features, cohort.str.startswith("2014").to_numpy()),
        "cohort_ari_2014J": cohort_ari(scaler, k, features, is_2014j),
        "segment_change_2014J": after.sub(before, fill_value=0).abs().max() * 100,
        "min_cluster_pct": np.bincount(labels).min() / len(labels) * 100,
        "max_cluster_pct": np.bincount(labels).max() / len(labels) * 100,
        "ari_without_synthetic": adjusted_rand_score(labels, fit_predict(scaler, k, reduced, reduced)),
        "check_auc_fail_withdrawn": roc_auc_score(bad, bad_rate.reindex(labels)),
    }


#@ Áp luật chọn ở đầu file; trả về dòng thắng
def choose(results: pd.DataFrame) -> pd.Series:
    worst: pd.Series = results[["cohort_ari_2013_2014", "cohort_ari_2014J"]].min(axis=1)
    passed: pd.Series = (
        (results["half_ari_min"] >= 0.95) & (worst >= 0.90) & (results["min_cluster_pct"] >= 5) & results["k"].between(4, 5)
    )
    if not passed.any():
        raise RuntimeError("Không cấu hình nào đạt luật chọn")
    return results.loc[worst[passed].idxmax()]


#@ Chạy mọi cấu hình, lưu bảng và model ứng viên
def main() -> None:
    data: pd.DataFrame = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    grid: list[tuple[str, str, int]] = list(product(SCALERS, BUILDERS, K_VALUES))
    rows: list[dict[str, Any]] = joblib.Parallel(n_jobs=6)(joblib.delayed(evaluate)(*config, data) for config in grid)
    results: pd.DataFrame = pd.DataFrame(rows).round(3)
    winner: pd.Series = choose(results)
    results["chosen"] = results.index == winner.name
    results.to_csv(ROOT / "docs" / "experiments" / "scaler_comparison.csv", index=False)
    print(results.to_string(index=False))

    pipeline: Pipeline = Pipeline(
        [
            ("features", BUILDERS[winner["missed"]]()),
            ("scaler", SCALERS[winner["scaler"]]()),
            ("kmeans", KMeans(int(winner["k"]), n_init=FINAL_N_INIT, random_state=SEED)),
        ]
    ).fit(data[RAW_COLUMNS_V2])
    folder: Path = ROOT / "models" / "candidate"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, folder / "pipeline.joblib")


if __name__ == "__main__":
    main()
