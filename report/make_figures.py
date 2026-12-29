"""Vẽ các biểu đồ cho report/mlops.tex, đọc số liệu từ kết quả có sẵn trong repo.

Chạy từ thư mục gốc repo:  python report/make_figures.py
Hình config_* cần nhánh experiment/standard-scaler (đọc bằng git show, không cần chuyển nhánh).
"""
from __future__ import annotations

import json
import subprocess
from io import StringIO
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ROOT: Path = Path(__file__).resolve().parent.parent
OUT: Path = ROOT / "report" / "figures"
REPORTS: Path = ROOT / "monitoring" / "reports"
BRANCH: str = "origin/experiment/standard-scaler"
COLORS: list[str] = ["#257de0", "#f47230", "#00b894", "#f2a600"]  #?: cùng màu persona với dashboard
MUTED: str = "#666666"
PERSONAS: list[str] = ["C0 Inactive Early Dropouts", "C1 Quiet Mainstream", "C2 Assessment-Missers", "C3 Community Achievers"]
FEATURES: dict[str, str] = {
    "log_active_days": "Số ngày active",
    "log_clicks_per_day": "Click mỗi ngày active",
    "recency_frac": "Im lặng cuối khóa",
    "first_activity_delay": "Bắt đầu muộn",
    "activity_trend": "Hoạt động nửa sau",
    "video_completion_rate": "Xem hết video",
    "log_forum_activity": "Tham gia forum",
    "n_missed_assessments": "Bài bỏ lỡ",
    "pct_on_time": "Nộp đúng hạn",
}
#?: kết quả đo 120 batch ngẫu nhiên không drift cho mỗi cỡ, ghi trong docs/monitoring.md
FALSE_ALARM: dict[str, float] = {"200": 24.2, "300": 12.5, "500": 4.2, "1,000": 0.0, "2,000": 0.0}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


#@ Đọc 1 file JSON kết quả monitoring
def load(name: str) -> Any:
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))


#@ Lưu hình dạng PDF vector để in nét
def save(figure: Figure, name: str) -> None:
    figure.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    figure.savefig(OUT / f"{name}.png", dpi=80, bbox_inches="tight") if PREVIEW else None
    plt.close(figure)


#@ PSI từng feature: 2014J và drift cố ý, mỗi bên một thang riêng vì chênh nhau hàng chục lần
def psi_figure() -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for axis, (name, title) in zip(axes, (("cohort_2014J", "Đợt học 2014J"), ("synthetic_drift", "Drift cố ý"))):
        table: pd.DataFrame = pd.DataFrame(load(name)["features"]).iloc[::-1]
        bars = axis.barh(table["feature"].map(FEATURES), table["psi"], color=["#c22f31" if d else "#84b9f3" for d in table["drifted"]], height=0.6)
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        axis.axvline(0.2, color=MUTED, linestyle="--", linewidth=1)
        axis.annotate("ngưỡng 0.2", (0.2, 1.0), xycoords=("data", "axes fraction"), xytext=(3, 0), textcoords="offset points", fontsize=8, color=MUTED)
        axis.set_title(title, fontsize=11, pad=14)
        axis.set_xlabel("PSI")
        axis.set_xlim(0, max(table["psi"].max() * 1.18, 0.26))
        axis.tick_params(axis="y", length=0)
    save(figure, "psi_features")


#@ Tỷ lệ từng segment qua 4 đợt học, tên ghi ngay cuối đường
def share_figure() -> None:
    rows: list[dict[str, Any]] = load("cohort_shares")
    figure, axis = plt.subplots(figsize=(7.5, 3.8))
    offsets: list[int] = [-3, 0, -5, 5]  #?: tách nhãn C0 và C3 vì hai đường kết thúc gần nhau
    for cluster, color in enumerate(COLORS):
        values: list[float] = [row["shares"][cluster] for row in rows]
        axis.plot([row["cohort"] for row in rows], values, color=color, linewidth=2, marker="o", markersize=6)
        axis.annotate(f"{PERSONAS[cluster]}  {values[-1]:.1f}%", (3, values[-1]), xytext=(9, offsets[cluster]), textcoords="offset points", va="center", fontsize=9)
    axis.set_ylim(0, 75)
    axis.set_ylabel("% số lượt học trong đợt")
    axis.grid(axis="y", color="#e4e4e4")
    axis.set_axisbelow(True)
    save(figure, "segment_shares")


#@ Tỷ lệ báo động nhầm theo cỡ batch
def false_alarm_figure() -> None:
    figure, axis = plt.subplots(figsize=(5.5, 3))
    bars = axis.bar(list(FALSE_ALARM), list(FALSE_ALARM.values()), color="#257de0", width=0.55)
    axis.bar_label(bars, labels=[f"{int(value + 0.5)}%" for value in FALSE_ALARM.values()], padding=3)
    axis.set_xlabel("Số dòng trong batch")
    axis.set_ylabel("% batch báo động nhầm")
    axis.set_ylim(0, 29)
    save(figure, "false_alarm")


#@ Recall theo ngày của 3 cấu hình scaler
def early_figure() -> None:
    text: str = subprocess.run(
        ["git", "show", f"{BRANCH}:docs/experiments/early_detection.csv"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    table: pd.DataFrame = pd.read_csv(StringIO(text))
    figure, axis = plt.subplots(figsize=(7, 3.6))
    labels: dict[str, str] = {"robust": "Robust (đang dùng)", "standard": "Standard", "minmax": "MinMax"}
    offsets: dict[str, int] = {"robust": 0, "standard": -5, "minmax": 5}  #?: tách nhãn Standard và MinMax
    for (config, label), color in zip(labels.items(), COLORS):
        part: pd.DataFrame = table[table["config"] == config]
        axis.plot(part["day"], part["recall"] * 100, color=color, linewidth=2, marker="o", markersize=6)
        last: pd.Series = part.iloc[-1]
        axis.annotate(label, (last["day"], last["recall"] * 100), xytext=(9, offsets[config]), textcoords="offset points", va="center", fontsize=9)
    axis.set_xticks(sorted(table["day"].unique()))
    axis.set_ylim(0, 60)
    axis.set_xlabel("Ngày kể từ khai giảng")
    axis.set_ylabel("% learner rủi ro nhận ra được")
    axis.grid(axis="y", color="#e4e4e4")
    axis.set_axisbelow(True)
    save(figure, "config_early_recall")


#@ Sơ đồ luồng dữ liệu của hệ thống
def pipeline_figure() -> None:
    figure, axis = plt.subplots(figsize=(9, 2.9))
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 32)
    axis.axis("off")
    boxes: dict[str, tuple[float, float, str]] = {
        "raw": (8, 22, "Dữ liệu thô"),
        "clean": (27, 22, "Làm sạch"),
        "model": (47, 22, "pipeline.joblib\npersona_mapping.json"),
        "service": (70, 22, "Lớp xử lý chung\napp/service.py"),
        "api": (92, 28, "API"),
        "dash": (92, 16, "Dashboard"),
        "monitor": (70, 5, "Giám sát"),
    }
    for name, (x, y, label) in boxes.items():
        fill: str = "#cce3fd" if name in ("service", "api", "dash", "monitor") else "#efefef"
        axis.text(x, y, label, ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round,pad=0.55", facecolor=fill, edgecolor=MUTED, linewidth=0.8), zorder=3)
    arrows: list[tuple[tuple[float, float], tuple[float, float]]] = [
        ((14.5, 22), (21, 22)), ((33, 22), (36, 22)), ((58, 22), (60.5, 22)), ((80, 23.5), (88.5, 27.5)), ((80, 20.5), (86, 17)), ((75.5, 6), (86, 14)),
    ]
    for start, end in arrows:
        axis.annotate("", end, start, arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=1.2))
    axis.plot([96, 99, 99, 70], [28, 28, 0.2, 0.2], color=MUTED, linewidth=1.2, clip_on=False)  #?: đường log vòng ngoài Dashboard để không cắt mũi tên khác
    axis.annotate("", (70, 2.4), (70, 0), arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=1.2))
    axis.text(85, 1.2, "log dự đoán", ha="center", fontsize=8, color=MUTED)
    save(figure, "architecture")


PREVIEW: bool = False


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    psi_figure()
    share_figure()
    false_alarm_figure()
    early_figure()
    pipeline_figure()
