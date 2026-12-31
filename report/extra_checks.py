"""Reproduce the additional checks reported in Sections 4, 9.3, 10, 11.2 and 12.2 of the report.

Run from the repository root (requires the 7 OULAD CSVs in data/ for parts that read raw logs):
    python report/extra_checks.py --part all
    python report/extra_checks.py --part deadline
    python report/extra_checks.py --part bbb
    python report/extra_checks.py --part early_fade
    python report/extra_checks.py --part hgb
    python report/extra_checks.py --part cleaning
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

ROOT: Path = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import FeatureBuilder, RAW_COLUMNS  # noqa: E402

KEYS: list[str] = ["code_module", "code_presentation", "id_student"]
OUT_DIR: Path = ROOT / "docs" / "experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_daily_clicks(index: pd.DataFrame) -> pd.DataFrame:
    """Aggregate studentVle.csv to one row per (enrollment, day)."""
    types = {"date": "int16", "sum_click": "int32", "id_student": "int32"}
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        ROOT / "data" / "studentVle.csv",
        usecols=KEYS + ["date", "sum_click"],
        dtype=types,
        chunksize=3_000_000,
    ):
        parts.append(chunk.groupby(KEYS + ["date"], as_index=False)["sum_click"].sum())
    daily = pd.concat(parts).groupby(KEYS + ["date"], as_index=False)["sum_click"].sum()
    return daily.merge(index, on=KEYS)


def build_snapshot(
    day: int,
    data: pd.DataFrame,
    clicks: pd.DataFrame,
    due: pd.DataFrame,
    submitted: pd.DataFrame,
) -> pd.DataFrame:
    """Rebuild the 11 raw pipeline columns as of course day `day` (same logic as evaluate_early.py)."""
    raw = data[RAW_COLUMNS].copy()
    rows = data.index
    elapsed = raw["module_presentation_length"].clip(upper=day)
    seen = clicks[clicks["date"] <= day]
    late = seen[seen["date"] > seen["row"].map(elapsed) / 2]

    raw["active_days"] = seen.groupby("row").size().reindex(rows, fill_value=0)
    raw["total_clicks"] = seen.groupby("row")["sum_click"].sum().reindex(rows, fill_value=0)
    raw["last_activity_date"] = seen.groupby("row")["date"].max().reindex(rows)
    raw["clicks_second_half"] = late.groupby("row")["sum_click"].sum().reindex(rows, fill_value=0)
    raw["module_presentation_length"] = elapsed

    done = submitted[submitted["date_submitted"] <= day]
    raw["pct_on_time"] = (done["date_submitted"] <= done["date"]).groupby(done["row"]).mean().reindex(rows) * 100
    left = due["row"].map(data["date_unregistration"].fillna(np.inf))
    expected = due[(due["date"] <= day) & (due["date"] <= left)]
    merged = expected.merge(done[["row", "id_assessment"]], how="left", indicator=True)
    raw["n_missed_assessments"] = merged[merged["_merge"] == "left_only"].groupby("row").size().reindex(rows, fill_value=0)

    never = raw["active_days"] == 0
    raw.loc[never, "video_completion_rate"] = 0
    raw.loc[never | (raw["days_to_first_activity_since_open"] > day + 25), "days_to_first_activity_since_open"] = np.nan
    return raw


def part_cleaning() -> None:
    """Section 4: compare deployed pipeline labels on pre-injection truth vs cleaned data."""
    print("\n=== PART: cleaning (pre-injection vs cleaned assignments) ===")
    truth_path = ROOT / "data" / "interim" / "synthetic_clean_truth.csv"
    if not truth_path.exists():
        print(f"   {truth_path.relative_to(ROOT)} not found; run build_base.py and generate_synthetic.py first.")
        return
    clean = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    truth = pd.read_csv(truth_path)
    merged = clean[KEYS + RAW_COLUMNS].merge(truth[KEYS + RAW_COLUMNS], on=KEYS, suffixes=("_clean", "_truth"))
    assert len(merged) == len(clean), "Key alignment mismatch"
    pipe = joblib.load(ROOT / "models" / "pipeline.joblib")
    pred_clean = pipe.predict(merged[[f"{c}_clean" for c in RAW_COLUMNS]].rename(columns=lambda s: s[:-6]))
    pred_truth = pipe.predict(merged[[f"{c}_truth" for c in RAW_COLUMNS]].rename(columns=lambda s: s[:-6]))
    n_diff = int((pred_clean != pred_truth).sum())
    print(f"   Differing assignments: {n_diff} of {len(clean):,} ({n_diff / len(clean) * 100:.4f}%)")


def part_bbb() -> None:
    """Section 9.3: decompose the 2014J C1 shift (module mix and BBB assessment count change)."""
    print("\n=== PART: bbb (2014J segment shift decomposition) ===")
    clean = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    deployed = joblib.load(ROOT / "models" / "pipeline.joblib")
    ref_centers = deployed.named_steps["kmeans"].cluster_centers_

    earlier_mask = clean["code_presentation"] != "2014J"
    j14_mask = clean["code_presentation"] == "2014J"

    # Fit an earlier-only copy of the pipeline and match cluster IDs to deployed centers
    early_pipe = Pipeline([
        ("features", FeatureBuilder()),
        ("scaler", RobustScaler()),
        ("kmeans", KMeans(n_clusters=4, n_init=20, random_state=42)),
    ]).fit(clean.loc[earlier_mask, RAW_COLUMNS])
    cand_centers = early_pipe.named_steps["kmeans"].cluster_centers_
    dist = np.linalg.norm(ref_centers[:, None, :] - cand_centers[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(dist)
    id_map = {int(c): int(r) for r, c in zip(row_ind, col_ind)}

    preds = pd.Series(early_pipe.predict(clean[RAW_COLUMNS]), index=clean.index).map(id_map)
    df = clean.assign(cluster_early=preds)
    early_df = df.loc[earlier_mask]
    j14_df = df.loc[j14_mask]

    c1_early = (early_df["cluster_early"] == 1).mean() * 100
    c1_j14 = (j14_df["cluster_early"] == 1).mean() * 100
    c2_early = (early_df["cluster_early"] == 2).mean() * 100
    c2_j14 = (j14_df["cluster_early"] == 2).mean() * 100
    delta_c1 = c1_j14 - c1_early
    print(f"   Earlier C1: {c1_early:.2f}% -> 2014J C1: {c1_j14:.2f}% (change: +{delta_c1:.2f} pp)")
    print(f"   Earlier C2: {c2_early:.2f}% -> 2014J C2: {c2_j14:.2f}% (change: {c2_j14 - c2_early:.2f} pp)")

    # Module mix reweighting
    early_c1_by_mod = early_df.groupby("code_module")["cluster_early"].apply(lambda s: (s == 1).mean() * 100)
    j14_mod_share = j14_df["code_module"].value_counts(normalize=True)
    reweighted = float((early_c1_by_mod * j14_mod_share).sum())
    print(f"   Module-mix reweighted C1: {reweighted:.2f}% (reproduces {reweighted - c1_early:.2f} of {delta_c1:.2f} pp)")

    # BBB breakdown
    bbb_early = early_df[early_df["code_module"] == "BBB"]
    bbb_j14 = j14_df[j14_df["code_module"] == "BBB"]
    tasks = pd.read_csv(ROOT / "data" / "assessments.csv", na_values="?")
    bbb_tasks = tasks[(tasks["code_module"] == "BBB") & (tasks["assessment_type"] != "Exam")].groupby("code_presentation").size()
    print(f"   BBB non-exam tasks by presentation: {bbb_tasks.to_dict()}")
    print(
        f"   BBB on-time median: {bbb_early['pct_on_time'].median():.1f}% -> {bbb_j14['pct_on_time'].median():.1f}% | "
        f"mean missed: {bbb_early['n_missed_assessments'].mean():.2f} -> {bbb_j14['n_missed_assessments'].mean():.2f}"
    )
    print(
        f"   BBB C1: {(bbb_early['cluster_early'] == 1).mean() * 100:.1f}% -> {(bbb_j14['cluster_early'] == 1).mean() * 100:.1f}% | "
        f"F+W: {bbb_early['final_result'].isin(['Fail', 'Withdrawn']).mean() * 100:.1f}% -> "
        f"{bbb_j14['final_result'].isin(['Fail', 'Withdrawn']).mean() * 100:.1f}%"
    )

    no_bbb_early = (early_df[early_df["code_module"] != "BBB"]["cluster_early"] == 1).mean() * 100
    no_bbb_j14 = (j14_df[j14_df["code_module"] != "BBB"]["cluster_early"] == 1).mean() * 100
    print(f"   Excluding BBB: C1 {no_bbb_early:.2f}% -> {no_bbb_j14:.2f}% (change: +{no_bbb_j14 - no_bbb_early:.2f} pp)")


def part_early_fade() -> None:
    """Section 10 & Figure 23: day 28/56/84/126/168 simulation including Robust + C1 fade alert."""
    print("\n=== PART: early_fade (retrospective day 28..168 simulation with fade alert) ===")
    data = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    index = data[KEYS].assign(row=data.index)
    clicks = load_daily_clicks(index)
    tasks = pd.read_csv(ROOT / "data" / "assessments.csv", na_values="?")
    tasks = tasks[tasks["assessment_type"] != "Exam"]
    due = index.merge(tasks[KEYS[:2] + ["id_assessment", "date"]], on=KEYS[:2])
    answers = pd.read_csv(ROOT / "data" / "studentAssessment.csv", na_values="?")
    submitted = answers.merge(tasks, on="id_assessment").merge(index, on=KEYS)
    bad = data["final_result"].isin(["Fail", "Withdrawn"]).to_numpy()

    days = (28, 56, 84, 126, 168)
    snapshots = {day: build_snapshot(day, data, clicks, due, submitted) for day in days}

    scalers = {
        "robust": RobustScaler(),
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
    }
    rows_out: list[dict[str, float | int | str]] = []
    for name, scaler in scalers.items():
        pipe = Pipeline([
            ("features", FeatureBuilder()),
            ("scaler", scaler),
            ("kmeans", KMeans(n_clusters=4, n_init=50, random_state=42)),
        ]).fit(data[RAW_COLUMNS])
        full_pred = pipe.predict(data[RAW_COLUMNS])
        fw_rate = pd.Series(bad).groupby(full_pred).mean()
        risky = fw_rate[fw_rate > 0.8].index.tolist()
        mixed_c1 = int(pd.Series(full_pred).value_counts().idxmax())

        for day, raw in snapshots.items():
            enrolled = (data["date_unregistration"].fillna(np.inf) > day).to_numpy()
            pred = pipe.predict(raw)
            flagged = np.isin(pred, risky) & enrolled
            rows_out.append({
                "config": name,
                "day": day,
                "eligible": int(enrolled.sum()),
                "fw_eligible": int((enrolled & bad).sum()),
                "flagged": int(flagged.sum()),
                "fw_flagged": int((flagged & bad).sum()),
                "flagged_pct": round(flagged.sum() / enrolled.sum() * 100, 3),
                "precision": round(float(bad[flagged].mean()), 4),
                "recall": round(float((flagged & bad).sum() / (enrolled & bad).sum()), 4),
            })

            if name == "robust":
                feats = pipe.named_steps["features"].transform(raw)
                fade = (pred == mixed_c1) & (
                    (feats["recency_frac"].to_numpy() > 0.3) | (feats["activity_trend"].to_numpy() <= 0.05)
                )
                flagged_fade = (np.isin(pred, risky) | fade) & enrolled
                rows_out.append({
                    "config": "robust_fade",
                    "day": day,
                    "eligible": int(enrolled.sum()),
                    "fw_eligible": int((enrolled & bad).sum()),
                    "flagged": int(flagged_fade.sum()),
                    "fw_flagged": int((flagged_fade & bad).sum()),
                    "flagged_pct": round(flagged_fade.sum() / enrolled.sum() * 100, 3),
                    "precision": round(float(bad[flagged_fade].mean()), 4),
                    "recall": round(float((flagged_fade & bad).sum() / (enrolled & bad).sum()), 4),
                })

    out_df = pd.DataFrame(rows_out)
    out_df.to_csv(OUT_DIR / "early_detection_with_fade.csv", index=False)
    print(out_df[out_df["day"] == 56].to_string(index=False))
    print(f"   Saved {OUT_DIR.relative_to(ROOT) / 'early_detection_with_fade.csv'}")


def part_deadline() -> None:
    """Section 11.2 & Table 21: first-deadline checks in 2014J at D+1, D+4, D+7 and CCC check."""
    print("\n=== PART: deadline (first-deadline checks in 2014J) ===")
    clean = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    j14 = clean[clean["code_presentation"] == "2014J"].copy()
    tasks = pd.read_csv(ROOT / "data" / "assessments.csv", na_values="?")
    tasks = tasks[(tasks["code_presentation"] == "2014J") & (tasks["assessment_type"] != "Exam") & tasks["date"].notna()]
    first_tasks = tasks.sort_values(["code_module", "date", "id_assessment"]).groupby("code_module", as_index=False).first()
    first_tasks = first_tasks[["code_module", "id_assessment", "date"]].rename(columns={"date": "deadline"})

    answers = pd.read_csv(ROOT / "data" / "studentAssessment.csv", na_values="?")
    first_ans = answers.merge(first_tasks, on="id_assessment")
    # Earliest submission / banked flag per (code_module, id_student)
    first_ans_agg = first_ans.groupby(["code_module", "id_student"], as_index=False).agg(
        first_submit=("date_submitted", "min"),
        is_banked=("is_banked", "max"),
    )

    df = j14.merge(first_tasks, on="code_module", how="left").merge(first_ans_agg, on=["code_module", "id_student"], how="left")
    df["is_fw"] = df["final_result"].isin(["Fail", "Withdrawn"])

    rows = []
    for offset in (1, 4, 7):
        cutoff = df["deadline"] + offset
        eligible = df["date_registration"].notna() & (df["date_registration"] <= df["deadline"]) & (
            df["date_unregistration"].isna() | (df["date_unregistration"] > cutoff)
        )
        has_sub = (df["is_banked"] == 1) | (df["first_submit"].notna() & (df["first_submit"] <= cutoff))
        flagged = eligible & (~has_sub)
        n_el = int(eligible.sum())
        n_fw = int((eligible & df["is_fw"]).sum())
        n_fl = int(flagged.sum())
        n_fw_fl = int((flagged & df["is_fw"]).sum())
        rows.append({
            "check": f"D+{offset}",
            "eligible": n_el,
            "fw": n_fw,
            "flags": n_fl,
            "fw_flagged": n_fw_fl,
            "precision_pct": round(n_fw_fl / n_fl * 100, 1),
            "recall_pct": round(n_fw_fl / n_fw * 100, 1),
            "cost_units": n_fl * 10,
        })
    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "first_deadline_2014J.csv", index=False)
    print(res_df.to_string(index=False))

    # CCC breakdown and hybrid rule (CCC at D+4, other 6 modules at D+1)
    ccc = df[df["code_module"] == "CCC"]
    ccc_el_d1 = ccc["date_registration"].notna() & (ccc["date_registration"] <= ccc["deadline"]) & (
        ccc["date_unregistration"].isna() | (ccc["date_unregistration"] > ccc["deadline"] + 1)
    )
    ccc_sub_d1 = (ccc["is_banked"] == 1) | (ccc["first_submit"].notna() & (ccc["first_submit"] <= ccc["deadline"] + 1))
    ccc_fl_d1 = ccc_el_d1 & (~ccc_sub_d1)
    ccc_day21 = ccc_fl_d1 & (ccc["first_submit"] == 21)
    print(
        f"   CCC (deadline D={int(ccc['deadline'].iloc[0])}): D+1 flagged {int(ccc_fl_d1.sum())} of {int(ccc_el_d1.sum())} eligible; "
        f"submitted on day 21: {int(ccc_day21.sum())}"
    )

    hybrid_offset = np.where(df["code_module"] == "CCC", 4, 1)
    hyb_cut = df["deadline"] + hybrid_offset
    hyb_el = df["date_registration"].notna() & (df["date_registration"] <= df["deadline"]) & (
        df["date_unregistration"].isna() | (df["date_unregistration"] > hyb_cut)
    )
    hyb_sub = (df["is_banked"] == 1) | (df["first_submit"].notna() & (df["first_submit"] <= hyb_cut))
    hyb_fl = hyb_el & (~hyb_sub)
    print(f"   Hybrid (CCC D+4, others D+1): {int(hyb_fl.sum())} flags, {int((hyb_fl & df['is_fw']).sum())} eventual F+W")


def part_hgb() -> None:
    """Section 12.2 & Table 23: exploratory HistGradientBoostingClassifier on 7 non-synthetic snapshot fields."""
    print("\n=== PART: hgb (exploratory HistGradientBoosting forecasts on 2014J) ===")
    data = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    index = data[KEYS].assign(row=data.index)
    clicks = load_daily_clicks(index)
    tasks = pd.read_csv(ROOT / "data" / "assessments.csv", na_values="?")
    tasks = tasks[tasks["assessment_type"] != "Exam"]
    due = index.merge(tasks[KEYS[:2] + ["id_assessment", "date"]], on=KEYS[:2])
    answers = pd.read_csv(ROOT / "data" / "studentAssessment.csv", na_values="?")
    submitted = answers.merge(tasks, on="id_assessment").merge(index, on=KEYS)

    seven_cols = [
        "module_presentation_length",
        "active_days",
        "total_clicks",
        "last_activity_date",
        "clicks_second_half",
        "n_missed_assessments",
        "pct_on_time",
    ]
    y_all = data["final_result"].isin(["Fail", "Withdrawn"]).astype(int).to_numpy()
    is_train = (data["code_presentation"] != "2014J").to_numpy()
    is_eval = (data["code_presentation"] == "2014J").to_numpy()

    rows = []
    for day in (28, 56, 126):
        snap = build_snapshot(day, data, clicks, due, submitted)[seven_cols]
        alive = (data["date_unregistration"].fillna(np.inf) > day).to_numpy()
        tr = is_train & alive
        ev = is_eval & alive
        clf = HistGradientBoostingClassifier(random_state=0).fit(snap.loc[tr], y_all[tr])
        probs = clf.predict_proba(snap.loc[ev])[:, 1]
        auc = float(roc_auc_score(y_all[ev], probs))
        rows.append({
            "day": day,
            "train_rows": int(tr.sum()),
            "eval_2014J_rows": int(ev.sum()),
            "roc_auc": round(auc, 3),
        })
    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "hgb_early_forecast.csv", index=False)
    print(res_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run additional verification checks reported in the final report.")
    parser.add_argument(
        "--part",
        choices=("all", "cleaning", "bbb", "early_fade", "deadline", "hgb"),
        default="all",
        help="Which verification block to run.",
    )
    args = parser.parse_args()
    runners = {
        "cleaning": part_cleaning,
        "bbb": part_bbb,
        "early_fade": part_early_fade,
        "deadline": part_deadline,
        "hgb": part_hgb,
    }
    if args.part == "all":
        for fn in runners.values():
            fn()
    else:
        runners[args.part]()


if __name__ == "__main__":
    main()
