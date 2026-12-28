"""Các cấu hình nhận ra learner rủi ro sớm tới đâu, nếu chỉ có dữ liệu tới ngày t.

Chạy từ thư mục gốc repo:  python src/evaluate_early.py     (cần các bảng OULAD trong data/)
Output: docs/experiments/early_detection.csv

Giới hạn: video, forum và first-activity delay vẫn lấy từ dữ liệu cả khóa, nên kết quả hơi lạc quan.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from compare_configs import CONFIGS, KEYS, OUT, ROOT, build
from features import RAW_COLUMNS

DAYS: tuple[int, ...] = (28, 56, 84, 126, 168)
RISK_LIMIT: float = 0.8  #?: cụm có trên 80% Fail/Withdrawn ở cuối khóa được coi là cụm rủi ro


#@ Tổng click theo learner và ngày, đọc từng phần để tiết kiệm RAM; cột `row` là vị trí trong clean.csv
def load_clicks(index: pd.DataFrame) -> pd.DataFrame:
    types: dict[str, str] = {"date": "int16", "sum_click": "int32", "id_student": "int32"}
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(ROOT / "data" / "studentVle.csv", usecols=KEYS + ["date", "sum_click"], dtype=types, chunksize=3_000_000):
        parts.append(chunk.groupby(KEYS + ["date"], as_index=False)["sum_click"].sum())
    daily: pd.DataFrame = pd.concat(parts).groupby(KEYS + ["date"], as_index=False)["sum_click"].sum()
    return daily.merge(index, on=KEYS)


#@ Dựng lại các cột thô như thể hôm nay là ngày `day`; độ dài khóa tính bằng số ngày đã trôi qua
def snapshot(day: int, data: pd.DataFrame, clicks: pd.DataFrame, due: pd.DataFrame, submitted: pd.DataFrame) -> pd.DataFrame:
    raw: pd.DataFrame = data[RAW_COLUMNS].copy()
    rows: pd.RangeIndex = data.index
    elapsed: pd.Series = raw["module_presentation_length"].clip(upper=day)
    seen: pd.DataFrame = clicks[clicks["date"] <= day]
    late: pd.DataFrame = seen[seen["date"] > seen["row"].map(elapsed) / 2]
    raw["active_days"] = seen.groupby("row").size().reindex(rows, fill_value=0)
    raw["total_clicks"] = seen.groupby("row")["sum_click"].sum().reindex(rows, fill_value=0)
    raw["last_activity_date"] = seen.groupby("row")["date"].max().reindex(rows)
    raw["clicks_second_half"] = late.groupby("row")["sum_click"].sum().reindex(rows, fill_value=0)
    raw["module_presentation_length"] = elapsed

    done: pd.DataFrame = submitted[submitted["date_submitted"] <= day]
    raw["pct_on_time"] = (done["date_submitted"] <= done["date"]).groupby(done["row"]).mean().reindex(rows) * 100
    left: pd.Series = due["row"].map(data["date_unregistration"].fillna(np.inf))
    expected: pd.DataFrame = due[(due["date"] <= day) & (due["date"] <= left)]
    merged: pd.DataFrame = expected.merge(done[["row", "id_assessment"]], how="left", indicator=True)
    raw["n_missed_assessments"] = merged[merged["_merge"] == "left_only"].groupby("row").size().reindex(rows, fill_value=0)

    never: pd.Series = raw["active_days"] == 0
    raw.loc[never, "video_completion_rate"] = 0
    #?: VLE mở tối đa 25 ngày trước khai giảng; hoạt động đầu tiên sau mốc này thì hôm nay chưa thể biết
    raw.loc[never | (raw["days_to_first_activity_since_open"] > day + 25), "days_to_first_activity_since_open"] = np.nan
    return raw


#@ Tính recall và precision của cụm rủi ro ở từng mốc ngày, cho từng cấu hình
def main() -> None:
    data: pd.DataFrame = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    index: pd.DataFrame = data[KEYS].assign(row=data.index)
    clicks: pd.DataFrame = load_clicks(index)
    tasks: pd.DataFrame = pd.read_csv(ROOT / "data" / "assessments.csv", na_values="?")
    tasks = tasks[tasks["assessment_type"] != "Exam"]
    due: pd.DataFrame = index.merge(tasks[KEYS[:2] + ["id_assessment", "date"]], on=KEYS[:2])
    answers: pd.DataFrame = pd.read_csv(ROOT / "data" / "studentAssessment.csv", na_values="?")
    submitted: pd.DataFrame = answers.merge(tasks, on="id_assessment").merge(index, on=KEYS)
    bad: np.ndarray = data["final_result"].isin(["Fail", "Withdrawn"]).to_numpy()
    snapshots: dict[int, pd.DataFrame] = {day: snapshot(day, data, clicks, due, submitted) for day in DAYS}

    results: list[dict[str, float | str]] = []
    for config in CONFIGS:
        model = build(config).fit(data)
        rate: pd.Series = pd.Series(bad).groupby(model.predict(data)).mean()
        risky: list[int] = rate[rate > RISK_LIMIT].index.tolist()
        for day, raw in snapshots.items():
            enrolled: np.ndarray = (data["date_unregistration"].fillna(np.inf) > day).to_numpy()
            flagged: np.ndarray = np.isin(model.predict(raw), risky) & enrolled
            results.append(
                {
                    "config": config,
                    "day": day,
                    "flagged_pct": flagged.sum() / enrolled.sum() * 100,
                    "precision": bad[flagged].mean(),
                    "recall": (flagged & bad).sum() / (enrolled & bad).sum(),
                    "base_rate": bad[enrolled].mean(),
                }
            )
    table: pd.DataFrame = pd.DataFrame(results).round(3)
    table.to_csv(OUT / "early_detection.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
