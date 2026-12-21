"""Chạy monitoring cho các batch mô phỏng và log API (Module 7).

Chạy từ thư mục gốc repo:
    python -m monitoring.run_monitoring                               # 3 kịch bản mô phỏng
    python -m monitoring.run_monitoring --log logs/predictions.jsonl  # thêm request thật của API

Output: monitoring/reports/*.json (dashboard đọc) và monitoring/reports/summary.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from app.service import RAW_COLUMNS, ROOT, SegmentService
from monitoring.drift import SEED, analyse

REPORTS: Path = ROOT / "monitoring" / "reports"
HOLDOUT: str = "2014J"  #?: đợt học mới nhất, đóng vai dữ liệu đến sau khi deploy
BATCH_SIZE: int = 5_000


#@ Đánh số lại cụm của model mới theo model đang deploy, bằng cách ghép các tâm cụm gần nhau nhất
#! KMeans đánh số cụm tùy ý mỗi lần fit; bỏ bước này thì cluster_id không còn khớp persona_mapping.json
def align_clusters(model: Pipeline, deployed: Pipeline) -> Pipeline:
    scaler = deployed.named_steps["scaler"]
    kmeans = model.named_steps["kmeans"]
    centers: np.ndarray = scaler.transform(
        pd.DataFrame(
            model.named_steps["scaler"].inverse_transform(kmeans.cluster_centers_), columns=scaler.feature_names_in_
        )
    )  #?: đưa tâm cụm mới về thang đo của model đang deploy
    target: np.ndarray = deployed.named_steps["kmeans"].cluster_centers_
    cost: np.ndarray = np.linalg.norm(target[:, None, :] - centers[None, :, :], axis=2)
    order: np.ndarray = linear_sum_assignment(cost)[1]
    kmeans.cluster_centers_ = kmeans.cluster_centers_[order]
    return model


#@ Mô phỏng learner học kém đi: giảm hoạt động, dừng sớm hơn, nộp bài muộn và bỏ bài nhiều hơn
def degrade(raw: pd.DataFrame) -> pd.DataFrame:
    rng: np.random.Generator = np.random.default_rng(SEED)
    out: pd.DataFrame = raw.copy()
    active: pd.Series = out["active_days"] > 0
    out["active_days"] = np.ceil(out["active_days"] * 0.5)
    out["total_clicks"] = np.maximum(np.ceil(out["total_clicks"] * 0.4), out["active_days"])
    out["clicks_second_half"] = np.floor(out["clicks_second_half"] * 0.2)
    early: np.ndarray = rng.uniform(0.6, 1.0, len(out))
    out.loc[active, "last_activity_date"] = (out["last_activity_date"] * early)[active].round()
    out["video_completion_rate"] = out["video_completion_rate"] * 0.7
    out["pct_on_time"] = (out["pct_on_time"] - 30).clip(lower=0)
    out["n_missed_assessments"] = out["n_missed_assessments"] + rng.poisson(1.5, len(out))
    return out


#@ Đọc input trong log JSONL của API thành bảng cột thô
def read_api_log(path: Path) -> pd.DataFrame:
    lines: list[str] = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame([json.loads(line)["input"] for line in lines], columns=RAW_COLUMNS)


#@ Lưu feature của 2 phía để evidently_report.py đọc (CSV bị .gitignore bỏ qua)
def export_features(name: str, reference: pd.DataFrame, current: pd.DataFrame) -> None:
    folder: Path = REPORTS / "features"
    folder.mkdir(parents=True, exist_ok=True)
    for side, frame in (("reference", reference), ("current", current)):
        frame.sample(min(BATCH_SIZE, len(frame)), random_state=SEED).to_csv(folder / f"{name}_{side}.csv", index=False)


#@ Viết bảng tổng hợp các kịch bản ra Markdown
def write_summary(results: list[dict[str, Any]], shares: list[dict[str, Any]]) -> None:
    lines: list[str] = [
        "# Kết quả monitoring",
        "",
        "Tạo bởi `python -m monitoring.run_monitoring`. Định nghĩa ngưỡng: `docs/monitoring.md`.",
        "",
        "| Kịch bản | Số learner | Kết luận | Feature drift | PSI lớn nhất | Cụm đổi nhiều nhất (điểm %) "
        "| Silhouette (ref → batch) | Dịch tâm cụm |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        if result["status"] == "insufficient_data":
            lines.append(f"| {result['title']} | {result['n_current']:,} | chưa đủ dữ liệu | – | – | – | – | – |")
            continue
        value: dict[str, float | None] = {row["rule"]: row["value"] for row in result["triggers"]}
        drifted: int = sum(row["drifted"] for row in result["features"])
        lines.append(
            f"| {result['title']} | {result['n_current']:,} | **{result['status']}** "
            f"| {drifted}/{len(result['features'])} | {value['max_psi']:.3f} | {value['segment_change_points']:.2f} "
            f"| {result['silhouette_reference']} → {result['silhouette_current']} | {value['max_centroid_shift']} |"
        )
    lines += ["", "## Tỷ lệ segment theo đợt học (model đang deploy)", "", "| Đợt | C0 | C1 | C2 | C3 |", "|---|---:|---:|---:|---:|"]
    for row in shares:
        lines.append(f"| {row['cohort']} | " + " | ".join(f"{value:.2f}%" for value in row["shares"]) + " |")
    (REPORTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


#@ Tạo các batch, phân tích từng batch, ghi report
#@ Input: đường dẫn log API (tùy chọn) — Output: danh sách kết quả từng kịch bản
def main(log_path: Path | None = None) -> list[dict[str, Any]]:
    REPORTS.mkdir(parents=True, exist_ok=True)
    clean: pd.DataFrame = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    raw: pd.DataFrame = clean[RAW_COLUMNS]
    deployed: Pipeline = SegmentService().pipeline
    builder = deployed.named_steps["features"]
    is_holdout: pd.Series = clean["code_presentation"] == HOLDOUT

    #?: model đang deploy đã thấy 2014J, nên kịch bản này fit lại model chỉ trên các đợt trước đó
    past_model: Pipeline = align_clusters(clone(deployed).fit(raw[~is_holdout]), deployed)
    past_builder = past_model.named_steps["features"]

    shuffled: np.ndarray = np.random.RandomState(SEED).permutation(len(raw))
    batch: pd.DataFrame = raw.iloc[shuffled[:BATCH_SIZE]]
    rest: pd.DataFrame = raw.iloc[shuffled[BATCH_SIZE:]]

    scenarios: list[tuple[str, str, Pipeline, pd.DataFrame, pd.DataFrame]] = [
        ("control", "Đối chứng: mẫu ngẫu nhiên, không drift", deployed, builder.transform(rest), builder.transform(batch)),
        (
            "cohort_2014J",
            "Cohort mới 2014J so với các đợt trước",
            past_model,
            past_builder.transform(raw[~is_holdout]),
            past_builder.transform(raw[is_holdout]),
        ),
        (
            "synthetic_drift",
            "Drift cố ý: giảm hoạt động, nộp muộn",
            deployed,
            builder.transform(rest),
            builder.transform(degrade(batch)),
        ),
    ]
    if log_path is not None:
        requests: pd.DataFrame = read_api_log(log_path)
        scenarios.append(("api_log", "Request thật từ API", deployed, builder.transform(raw), builder.transform(requests)))

    results: list[dict[str, Any]] = []
    for name, title, model, reference, current in scenarios:
        result: dict[str, Any] = {"name": name, "title": title} | analyse(model, reference, current)
        (REPORTS / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        export_features(name, reference, current)
        results.append(result)
        fired: list[str] = [row["rule"] for row in result.get("triggers", []) if row["fired"]]
        print(f"{name:16} n={result['n_current']:>6,}  {result['status']:18} {', '.join(fired) or '-'}")

    labels: pd.Series = pd.Series(deployed.predict(raw), index=raw.index)
    table: pd.DataFrame = pd.crosstab(clean["code_presentation"], labels, normalize="index").mul(100).round(2)
    shares: list[dict[str, Any]] = [
        {"cohort": cohort, "shares": [float(value) for value in row]} for cohort, row in table.iterrows()
    ]
    (REPORTS / "cohort_shares.json").write_text(json.dumps(shares, indent=2), encoding="utf-8")
    write_summary(results, shares)
    return results


if __name__ == "__main__":
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=None, help="file JSONL do API ghi")
    main(parser.parse_args().log)
