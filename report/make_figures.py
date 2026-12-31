"""Draw the figures of report/report.tex from results that already exist in the repository.

Run from the repository root:  python report/make_figures.py
config_early_recall needs the branch experiment/standard-scaler, persona_weekly_clicks needs data-analyst-report
(both are read with git show, without switching branch).
"""
from __future__ import annotations

import json
import subprocess
import sys
from io import StringIO
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors

ROOT: Path = Path(__file__).resolve().parent.parent
OUT: Path = ROOT / "report" / "figures"
REPORTS: Path = ROOT / "monitoring" / "reports"
EVAL: Path = ROOT / "notebooks" / "02_ML_Evaluation" / "outputs"
BRANCH: str = "origin/experiment/standard-scaler"
DA_BRANCH: str = "origin/data-analyst-report"
KEY: list[str] = ["code_module", "code_presentation", "id_student"]
RESULTS: list[str] = ["Withdrawn", "Fail", "Pass", "Distinction"]
RESULT_COLORS: dict[str, str] = {"Withdrawn": "#c22f31", "Fail": "#f0a0a0", "Pass": "#84b9f3", "Distinction": "#1857ab"}
ENGAGEMENT: list[str] = ["active_days", "total_clicks", "login_per_week", "video_completion_rate", "forum_total"]
COLORS: list[str] = ["#257de0", "#f47230", "#00b894", "#f2a600"]  #?: same persona colors as the dashboard
MUTED: str = "#666666"
PERSONAS: list[str] = ["C0 Inactive Early Dropouts", "C1 Quiet Mainstream", "C2 Assessment-Missers", "C3 Community Achievers"]
FEATURES: dict[str, str] = {
    "log_active_days": "Active days",
    "log_clicks_per_day": "Clicks per active day",
    "recency_frac": "Silence before course end",
    "first_activity_delay": "First-activity delay",
    "activity_trend": "Second-half activity",
    "video_completion_rate": "Video completion",
    "log_forum_activity": "Forum activity",
    "n_missed_assessments": "Missed assessments",
    "pct_on_time": "On-time submission",
}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


#@ Read one JSON file of monitoring results
def load(name: str) -> Any:
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))


#@ Save the figure as a vector PDF for sharp printing
def save(figure: Figure, name: str) -> None:
    figure.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    figure.savefig(OUT / f"{name}.png", dpi=80, bbox_inches="tight") if PREVIEW else None
    plt.close(figure)


#@ Read a CSV file locally first, falling back to git show on another branch if needed
def read_branch_csv(branch: str, path: str) -> pd.DataFrame:
    local: Path = ROOT / path
    if local.exists():
        return pd.read_csv(local)
    text: str = subprocess.run(["git", "show", f"{branch}:{path}"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return pd.read_csv(StringIO(text))


#@ Clean data with the engagement score, same formula as DA_EDA.ipynb
def load_clean() -> pd.DataFrame:
    table: pd.DataFrame = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    table["forum_total"] = table["forum_posts"] + table["forum_replies"]
    ranks: pd.DataFrame = table.groupby(["code_module", "code_presentation"])[ENGAGEMENT].rank(pct=True)
    table["engagement_score"] = ranks.mean(axis=1) * 100
    return table


#@ Distributions of 6 main variables
def distribution_figure(table: pd.DataFrame) -> None:
    panels: list[tuple[str, str, bool]] = [
        ("total_clicks", "Total clicks, log(1+x)", True), ("active_days", "Active days", False), ("login_per_week", "Logins per week (synthetic)", False),
        ("video_completion_rate", "Video completion rate (synthetic)", False), ("avg_score", "Mean score", False), ("pct_on_time", "On-time submissions (%)", False),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(9, 4.8))
    for axis, (column, label, use_log) in zip(axes.flat, panels):
        values: pd.Series = table[column].dropna()
        axis.hist(np.log1p(values) if use_log else values, bins=40, color="#257de0")
        axis.set_xlabel(label, fontsize=10.5)
        axis.set_title(f"skewness {values.skew():.2f}{' before log' if use_log else ''}", fontsize=10.5, color=MUTED)
    for axis in axes[:, 0]:
        axis.set_ylabel("Enrolments")
    for axis in axes.flat:
        axis.yaxis.set_major_formatter("{x:,.0f}")
    figure.tight_layout()
    save(figure, "eda_distributions")


#@ Spearman correlation matrix
def correlation_figure(table: pd.DataFrame) -> None:
    columns: dict[str, str] = {
        "total_clicks": "Total clicks", "active_days": "Active days", "login_per_week": "Logins per week", "video_completion_rate": "Video completion",
        "forum_total": "Forum posts + replies", "days_to_first_activity_since_open": "First-activity delay", "avg_score": "Mean score",
        "pct_on_time": "On-time %", "avg_days_early_late": "Days late (+) / early (-)", "n_missed_assessments": "Missed assessments",
    }
    matrix: np.ndarray = table[list(columns)].corr(method="spearman").to_numpy()
    size: int = len(columns)
    figure, axis = plt.subplots(figsize=(7.2, 5.6))
    image = axis.imshow(np.where(np.triu(np.ones((size, size))) > 0, np.nan, matrix), cmap="RdBu_r", vmin=-1, vmax=1)
    for row in range(size):
        for col in range(row):
            axis.text(col, row, f"{matrix[row, col]:.2f}", ha="center", va="center", fontsize=9.5, color="white" if abs(matrix[row, col]) > 0.6 else "black")
    axis.set_xticks(range(size - 1), list(columns.values())[:-1], rotation=40, ha="right", fontsize=9.5)
    axis.set_yticks(range(1, size), list(columns.values())[1:], fontsize=9.5)
    axis.set_xlim(-0.5, size - 1.5)
    axis.set_ylim(size - 0.5, 0.5)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)
    figure.colorbar(image, ax=axis, shrink=0.7, label="Spearman correlation")
    save(figure, "eda_correlation")


#@ Behavior by final_result
def outcome_figure(table: pd.DataFrame) -> None:
    panels: list[tuple[str, str, float]] = [("active_days", "Active days", 250), ("total_clicks", "Total clicks", 6000), ("n_missed_assessments", "Missed assessments", 13)]
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for axis, (column, label, top) in zip(axes, panels):
        boxes = axis.boxplot([table.loc[table["final_result"] == r, column] for r in RESULTS], showfliers=False, patch_artist=True, widths=0.6, medianprops=dict(color="black", linewidth=1.6))
        for patch, result in zip(boxes["boxes"], RESULTS):
            patch.set(facecolor=RESULT_COLORS[result], linewidth=0.8)
        axis.set_xticklabels(RESULTS, fontsize=9.5, rotation=20)
        axis.set_title(label, fontsize=11)
        axis.set_ylim(-top * 0.02, top)
        axis.yaxis.set_major_formatter("{x:,.0f}")
    figure.tight_layout()
    save(figure, "eda_by_result")


#@ The 2 relationships required by the assignment: hexbin with the median per decile of x
def relationship_figure(table: pd.DataFrame) -> None:
    panels: list[tuple[str, str, str, str]] = [
        ("login_per_week", "avg_score", "Logins per week", "Mean score"), ("video_completion_rate", "pct_on_time", "Video completion rate", "On-time submissions (%)"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    for axis, (x, y, x_label, y_label) in zip(axes, panels):
        part: pd.DataFrame = table[[x, y]].dropna()
        axis.hexbin(part[x], part[y], gridsize=38, cmap="Blues", bins="log", mincnt=1, linewidths=0)
        groups = part.groupby(pd.qcut(part[x], 10, duplicates="drop"), observed=True)
        axis.plot(groups[x].median(), groups[y].median(), color="#d9541e", marker="o", markersize=5, linewidth=2, label="median per decile of x")
        axis.set_title(f"Spearman {part[x].corr(part[y], method='spearman'):.2f}  (n = {len(part):,})", fontsize=11)
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        axis.set_ylim(-22, 104)  #?: leaves room for the legend below the row of zeros
        axis.set_yticks(range(0, 101, 20))
        axis.legend(loc="lower right", fontsize=9.5, framealpha=0.9)
    figure.tight_layout()
    save(figure, "eda_relationships")


#@ Final results by module, cohort and enrolment period
def group_figure(table: pd.DataFrame) -> None:
    period: pd.Series = pd.cut(table["date_registration"], [-np.inf, -60, -30, 0, np.inf], labels=["60+ days before", "30-59 days before", "0-29 days before", "after start"])
    panels: list[tuple[str, pd.Series]] = [("Module", table["code_module"]), ("Cohort", table["code_presentation"]), ("Enrolment period", period)]
    figure, axes = plt.subplots(1, 3, figsize=(9.5, 3.5), width_ratios=[1.5, 1, 1])
    for axis, (title, groups) in zip(axes, panels):
        shares: pd.DataFrame = (pd.crosstab(groups, table["final_result"], normalize="index") * 100)[RESULTS].iloc[::-1]
        left: np.ndarray = np.zeros(len(shares))
        for result in RESULTS:
            axis.barh(shares.index.astype(str), shares[result], left=left, color=RESULT_COLORS[result], edgecolor="white", linewidth=1, label=result, height=0.7)
            if result == "Withdrawn":
                for position, value in enumerate(shares[result]):
                    axis.text(value / 2, position, f"{value:.0f}%", ha="center", va="center", fontsize=9.5 if value >= 20 else 7.5, color="white")  #?: narrow bars need a smaller label
            left = left + shares[result].to_numpy()
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("% of enrolments", fontsize=10.5)
        axis.set_xlim(0, 100)
        axis.tick_params(axis="y", length=0, labelsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=10.5)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    save(figure, "eda_groups")


#@ Mean weekly clicks by final result
def weekly_figure() -> None:
    table: pd.DataFrame = pd.read_csv(ROOT / "notebooks/01_DA_EDA/outputs/weekly_clicks_by_result.csv")
    table = table[table["week"] <= 38]
    figure, axis = plt.subplots(figsize=(8, 3.4))
    for result in RESULTS[::-1]:
        axis.plot(table["week"], table[result], color=RESULT_COLORS[result], linewidth=2, label=result)
    axis.axvline(0, color=MUTED, linestyle="--", linewidth=1)
    axis.set_xlabel("Week relative to course start")
    axis.set_ylabel("Mean clicks per enrolment")
    axis.set_ylim(0)
    axis.legend(frameon=False, ncol=4, loc="upper right", fontsize=10.5)
    save(figure, "eda_weekly_clicks")


#@ Engagement score by final result, with the at-risk threshold
def engagement_figure(table: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(8, 3.3))
    for result in RESULTS:
        axis.hist(table.loc[table["final_result"] == result, "engagement_score"], bins=np.arange(0, 102.5, 2.5), density=True, histtype="step", linewidth=2, color=RESULT_COLORS[result], label=result)
    axis.axvline(25, color=MUTED, linestyle="--", linewidth=1)
    axis.annotate("at-risk threshold 25", (25, 0.052), xytext=(4, 0), textcoords="offset points", fontsize=9.5, color=MUTED)
    axis.set_xlabel("Engagement score")
    axis.set_ylabel("Density")
    axis.legend(frameon=False, fontsize=10.5)
    save(figure, "eda_engagement")


#@ Weekly clicks of each persona (left) and inside persona 1 (right)
def persona_weekly_figure() -> None:
    table: pd.DataFrame = read_branch_csv(DA_BRANCH, "notebooks/01_DA_EDA/outputs/persona_weekly_clicks.csv")
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
    for cluster, color in enumerate(COLORS):
        part: pd.DataFrame = table[table["group"] == str(cluster)]
        axes[0].plot(part["week"], part["mean_clicks"], color=color, linewidth=2, label=PERSONAS[cluster])
    for group, style, label in (("1_pass_distinction", "-", "Pass / Distinction"), ("1_fail_withdrawn", "--", "Fail / Withdrawn")):
        inner: pd.DataFrame = table[table["group"] == group]
        axes[1].plot(inner["week"], inner["mean_clicks"], color=COLORS[1], linestyle=style, linewidth=2, label=label)
    for axis, title, top in ((axes[0], "All personas", 235), (axes[1], "Inside C1 Quiet Mainstream", 95)):
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Week since course start")
        axis.set_ylabel("Mean clicks, still enrolled", fontsize=10.5)
        axis.set_ylim(0, top)
        axis.legend(frameon=False, fontsize=9.5, loc="upper right")
    figure.tight_layout()
    save(figure, "persona_weekly_clicks")


#@ PSI per feature: 2014J and deliberate drift, on separate scales because they differ by a factor of tens
def psi_figure() -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for axis, (name, title) in zip(axes, (("cohort_2014J", "2014J cohort"), ("synthetic_drift", "Deliberate drift"))):
        table: pd.DataFrame = pd.DataFrame(load(name)["features"]).iloc[::-1]
        bars = axis.barh(table["feature"].map(FEATURES), table["psi"], color=["#c22f31" if d else "#84b9f3" for d in table["drifted"]], height=0.6)
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=9.5, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))  #?: the white box keeps the threshold line from crossing the numbers
        axis.axvline(0.2, color=MUTED, linestyle="--", linewidth=1)
        axis.annotate("threshold 0.2", (0.2, 1.0), xycoords=("data", "axes fraction"), xytext=(3, 0), textcoords="offset points", fontsize=9.5, color=MUTED)
        axis.set_title(title, fontsize=11, pad=14)
        axis.set_xlabel("PSI")
        axis.set_xlim(0, max(table["psi"].max() * 1.18, 0.26))
        axis.tick_params(axis="y", length=0)
    save(figure, "psi_features")


#@ Share of each segment over 4 cohorts, labeled at the line ends
def share_figure() -> None:
    rows: list[dict[str, Any]] = load("cohort_shares")
    figure, axis = plt.subplots(figsize=(7.5, 3.8))
    offsets: list[int] = [-3, 0, -5, 5]  #?: separates the labels of C0 and C3, whose lines end close together
    for cluster, color in enumerate(COLORS):
        values: list[float] = [row["shares"][cluster] for row in rows]
        axis.plot([row["cohort"] for row in rows], values, color=color, linewidth=2, marker="o", markersize=6)
        axis.annotate(f"{PERSONAS[cluster]}  {values[-1]:.1f}%", (3, values[-1]), xytext=(9, offsets[cluster]), textcoords="offset points", va="center", fontsize=10.5)
    axis.set_ylim(0, 75)
    axis.set_ylabel("% of enrolments in the cohort")
    axis.grid(axis="y", color="#e4e4e4")
    axis.set_axisbelow(True)
    save(figure, "segment_shares")


#@ False alarm rate by batch size
def false_alarm_figure() -> None:
    rates: dict[str, float] = load("sensitivity")["false_alarm_pct"]
    figure, axis = plt.subplots(figsize=(5.5, 3))
    bars = axis.bar([f"{int(size):,}" for size in rates], list(rates.values()), color="#257de0", width=0.55)
    axis.bar_label(bars, labels=[f"{int(value + 0.5)}%" for value in rates.values()], padding=3)
    axis.set_xlabel("Rows in the batch")
    axis.set_ylabel("False alarms (% of batches)")
    axis.set_ylim(0, 29)
    save(figure, "false_alarm")


#@ Recall and precision by day for the scaler configurations (including Robust with fade alert)
def early_figure() -> None:
    fade_path: Path = ROOT / "docs/experiments/early_detection_with_fade.csv"
    table: pd.DataFrame = pd.read_csv(fade_path) if fade_path.exists() else read_branch_csv(BRANCH, "docs/experiments/early_detection.csv")
    specs: list[tuple[str, str, str, str]] = [
        ("robust", "Robust, clusters only", COLORS[0], ":"),
        ("robust_fade", "Robust with fade alert (deployed)", COLORS[0], "-"),
        ("standard", "Standard", COLORS[1], "-"),
        ("minmax", "MinMax", COLORS[2], "-"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=True)
    for config, label, color, style in specs:
        part: pd.DataFrame = table[table["config"] == config]
        if part.empty:
            continue
        axes[0].plot(part["day"], part["recall"] * 100, color=color, linestyle=style, linewidth=2, marker="o", markersize=5, label=label)
        axes[1].plot(part["day"], part["precision"] * 100, color=color, linestyle=style, linewidth=2, marker="o", markersize=5)
    for axis, title in zip(axes, ("At-risk learners found (recall, %)", "Alerts that were right (precision, %)")):
        axis.set_title(title, fontsize=11)
        axis.set_xticks(sorted(table["day"].unique()))
        axis.set_ylim(0, 105)
        axis.set_xlabel("Days since course start")
        axis.grid(axis="y", color="#e4e4e4")
        axis.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=10)
    figure.tight_layout(rect=(0, 0.14, 1, 1))
    save(figure, "config_early_recall")


#@ Data flow of the system
def pipeline_figure() -> None:
    figure, axis = plt.subplots(figsize=(11, 3.3))
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 32)
    axis.axis("off")
    boxes: dict[str, tuple[float, float, str]] = {
        "raw": (8, 22, "Raw data"),
        "clean": (27, 22, "Cleaning"),
        "model": (47, 22, "pipeline.joblib\npersona_mapping.json"),
        "service": (70, 22, "Shared service layer\napp/service.py"),
        "api": (92, 28, "API"),
        "dash": (92, 16, "Dashboard"),
        "monitor": (70, 5, "Monitoring"),
    }
    for name, (x, y, label) in boxes.items():
        fill: str = "#cce3fd" if name in ("service", "api", "dash", "monitor") else "#efefef"
        axis.text(x, y, label, ha="center", va="center", fontsize=10.5, bbox=dict(boxstyle="round,pad=0.55", facecolor=fill, edgecolor=MUTED, linewidth=0.8), zorder=3)
    arrows: list[tuple[tuple[float, float], tuple[float, float]]] = [
        ((14.5, 22), (21, 22)), ((33, 22), (36, 22)), ((58, 22), (60.5, 22)), ((80, 23.5), (88.5, 27.5)), ((80, 20.5), (86, 17)), ((75.5, 6), (86, 14)),
    ]
    for start, end in arrows:
        axis.annotate("", end, start, arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=1.2))
    axis.plot([96, 99, 99, 70], [28, 28, 0.2, 0.2], color=MUTED, linewidth=1.2, clip_on=False)  #?: the log line goes around the dashboard so it crosses no other arrow
    axis.annotate("", (70, 2.4), (70, 0), arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=1.2))
    axis.text(85, 1.2, "prediction log", ha="center", fontsize=9.5, color=MUTED)
    save(figure, "architecture")


#@ Join clean.csv with engineered features, scaled points and cluster labels of the deployed model
def load_model_space() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    sys.path.insert(0, str(ROOT / "src"))  #?: pipeline.joblib needs to import the module features
    model = joblib.load(ROOT / "models" / "pipeline.joblib")
    table: pd.DataFrame = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    features: pd.DataFrame = model.named_steps["features"].transform(table)
    points: np.ndarray = model.named_steps["scaler"].transform(features)
    labels: np.ndarray = model.named_steps["kmeans"].predict(points)
    return table, features, points, labels


#@ 4 measures used to choose k
def k_figure() -> None:
    table: pd.DataFrame = pd.read_csv(EVAL / "k_selection_metrics.csv")
    panels: list[tuple[str, str]] = [
        ("inertia", "Inertia (elbow)"), ("silhouette_10k", "Silhouette (higher is better)"),
        ("calinski_harabasz", "Calinski-Harabasz (higher is better)"), ("gap", "Gap statistic (1-SE rule picks k = 5)"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(8.4, 4.8), sharex=True)
    for axis, (column, title) in zip(axes.flat, panels):
        axis.plot(table["k"], table[column], color="#257de0", marker="o", markersize=5, linewidth=2)
        axis.axvline(4, color=MUTED, linestyle="--", linewidth=1)
        axis.set_title(title, fontsize=11)
        axis.set_xticks(table["k"])
        if table[column].max() > 1_000:
            axis.yaxis.set_major_formatter("{x:,.0f}")
    for axis in axes[1]:
        axis.set_xlabel("Number of clusters k (dashed: chosen)")
    figure.tight_layout()
    save(figure, "eval_k_selection")


#@ Silhouette of each learner, sorted by cluster, on a sample of 10,000 rows
def silhouette_figure(points: np.ndarray, labels: np.ndarray) -> None:
    picked: np.ndarray = np.random.RandomState(42).permutation(len(points))[:10_000]
    values: np.ndarray = silhouette_samples(points[picked], labels[picked])
    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    start: int = 0
    for cluster in range(4):
        part: np.ndarray = np.sort(values[labels[picked] == cluster])
        axis.fill_betweenx(np.arange(start, start + len(part)), 0, part, color=COLORS[cluster])
        axis.text(0.94, start + len(part) / 2, f"C{cluster}: mean {part.mean():.2f}", va="center", fontsize=10.5)
        start += len(part) + 150
    axis.axvline(values.mean(), color=MUTED, linestyle="--", linewidth=1)
    axis.set_xlim(-0.15, 1.2)
    axis.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    axis.set_yticks([])
    axis.set_xlabel(f"Silhouette (dashed: overall mean {values.mean():.2f})")
    axis.set_ylabel("Enrolments")
    save(figure, "eval_silhouette")


#@ Left: labels of the 2013 model against a model refitted on 2014; right: ARI of the sensitivity checks
def cohort_figure() -> None:
    table: pd.DataFrame = pd.read_csv(EVAL / "cohort_2013_vs_2014_crosstab.csv", index_col=0)
    checks: pd.DataFrame = pd.read_csv(EVAL / "sensitivity_checks.csv")
    names: list[str] = ["Without bot-like rows", "Without imputed video", "Without any flagged row", "Without exit-only clicks", "StandardScaler"]
    assert len(checks) == len(names), checks["check"].tolist()
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4), width_ratios=[1, 1.1])
    axes[0].imshow(np.log1p(table.to_numpy()), cmap="Blues", vmax=11)
    for row in range(4):
        for column in range(4):
            value: int = int(table.iloc[row, column])
            axes[0].text(column, row, f"{value:,}", ha="center", va="center", fontsize=10.5, color="white" if value > 5_000 else "black")
    axes[0].set_xticks(range(4), [f"C{i}" for i in range(4)])
    axes[0].set_yticks(range(4), [f"C{i}" for i in range(4)])
    axes[0].set_xlabel("Label from the 2013 model")
    axes[0].set_ylabel("Label from the model\nretrained on 2014")
    bars = axes[1].barh(names, checks["ari_vs_full"], color=["#84b9f3"] * 4 + ["#c22f31"], height=0.6)
    axes[1].bar_label(bars, fmt="%.3f", padding=3, fontsize=10.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.18)
    axes[1].set_xlabel("ARI against the deployed model")
    figure.tight_layout()
    save(figure, "eval_cohort")


#@ Heatmap of the z-scores of the 9 features per cluster
def heatmap_figure() -> None:
    table: pd.DataFrame = pd.read_csv(EVAL / "cluster_profile_zscores.csv", index_col=0)[list(FEATURES)]
    figure, axis = plt.subplots(figsize=(9, 3.2))
    image = axis.imshow(table, cmap="RdBu_r", vmin=-2.4, vmax=2.4, aspect="auto")
    for row in range(table.shape[0]):
        for column in range(table.shape[1]):
            value: float = float(table.iloc[row, column])
            axis.text(column, row, f"{value:+.1f}", ha="center", va="center", fontsize=11, color="white" if abs(value) > 1.5 else "black")
    axis.set_xticks(range(len(FEATURES)), list(FEATURES.values()), rotation=30, ha="right")
    axis.set_yticks(range(4), PERSONAS)
    figure.colorbar(image, label="Standard deviations")
    save(figure, "eval_heatmap")


#@ t-SNE of 4,000 sampled learners, colored by cluster and by final result
def projection_figure(table: pd.DataFrame, points: np.ndarray, labels: np.ndarray) -> None:
    picked: np.ndarray = np.random.RandomState(42).permutation(len(points))[:4_000]
    flat: np.ndarray = TSNE(n_components=2, random_state=42, init="pca", perplexity=40).fit_transform(points[picked])
    results: np.ndarray = table["final_result"].to_numpy()[picked]
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.4))
    for cluster in range(4):
        mask: np.ndarray = labels[picked] == cluster
        axes[0].scatter(*flat[mask].T, s=5, color=COLORS[cluster], label=PERSONAS[cluster], linewidths=0)
    for name in RESULTS:
        mask = results == name
        axes[1].scatter(*flat[mask].T, s=5, color=RESULT_COLORS[name], label=name, linewidths=0)
    for axis, title in zip(axes, ("By cluster", "By final result")):
        axis.set_title(title, fontsize=11)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.legend(fontsize=9.5, markerscale=3, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    figure.tight_layout()
    save(figure, "eval_projection")


#@ Ward dendrogram (300 learners) and the k-distance curve used to choose eps for DBSCAN
def alternatives_figure(points: np.ndarray) -> None:
    sample: np.ndarray = points[np.random.RandomState(42).permutation(len(points))[:300]]
    distances: np.ndarray = np.sort(NearestNeighbors(n_neighbors=30).fit(points).kneighbors(points)[0][:, -1])
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.3), width_ratios=[1.3, 1])
    dendrogram(linkage(sample, "ward"), truncate_mode="lastp", p=20, ax=axes[0], no_labels=True, color_threshold=0, above_threshold_color="#257de0")
    axes[0].set_xlabel("Groups of learners (top 20 groups)")
    axes[0].set_ylabel("Merge distance")
    axes[1].plot(distances, color="#257de0", linewidth=2)
    axes[1].axhline(0.89, color=MUTED, linestyle="--", linewidth=1)
    axes[1].text(0, 0.94, "chosen radius 0.89", fontsize=10.5, color=MUTED)
    axes[1].set_xlabel("Enrolments, sorted")
    axes[1].xaxis.set_major_formatter("{x:,.0f}")
    axes[1].set_ylabel("Distance to 30th neighbor")
    figure.tight_layout()
    save(figure, "model_alternatives")


#@ Distributions before and after cleaning
def cleaning_figure(clean: pd.DataFrame) -> None:
    raw: pd.DataFrame = pd.read_csv(ROOT / "data" / "raw" / "merged_raw.csv", low_memory=False)
    panels: list[tuple[str, str, bool]] = [
        ("login_per_week", "Logins per week, log(1+x)", True), ("video_completion_rate", "Video completion rate", False),
        ("forum_posts", "Forum posts, log(1+x)", True), ("pct_on_time", "On-time submissions (%)", False),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(8.6, 4.8))
    for axis, (column, label, use_log) in zip(axes.flat, panels):
        before: pd.Series = raw[column].dropna()
        after: pd.Series = clean[column].dropna()
        if use_log:
            before, after = np.log1p(before.clip(lower=0)), np.log1p(after)
        edges: np.ndarray = np.linspace(min(before.min(), 0), before.max(), 45)
        axis.hist(after, bins=edges, color="#84b9f3", label="clean")
        axis.hist(before, bins=edges, histtype="step", color="#c22f31", linestyle="--", linewidth=1.3, label="raw")
        axis.set_yscale("log")
        axis.set_xlabel(label, fontsize=10.5)
    for axis in axes[:, 0]:
        axis.set_ylabel("Rows (log scale)")
    axes[0, 1].legend(frameon=False, fontsize=10.5)
    figure.tight_layout()
    save(figure, "cleaning")


PREVIEW: bool = False


#@ Draw all figures
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    clean: pd.DataFrame = load_clean()
    for draw in (distribution_figure, correlation_figure, outcome_figure, relationship_figure, group_figure, engagement_figure):
        draw(clean)
    for draw_saved in (weekly_figure, persona_weekly_figure, psi_figure, share_figure, false_alarm_figure, early_figure, pipeline_figure, k_figure, cohort_figure, heatmap_figure):
        draw_saved()
    cleaning_figure(clean)
    table, features, points, labels = load_model_space()
    silhouette_figure(points, labels)
    projection_figure(table, points, labels)
    alternatives_figure(points)


if __name__ == "__main__":
    main()
