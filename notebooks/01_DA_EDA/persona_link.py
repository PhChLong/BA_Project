"""Nối EDA (Module 2) với 4 persona (Module 5): số liệu cho phần khuyến nghị trong báo cáo.

Soạn với sự hỗ trợ của AI (Claude).
Chạy từ thư mục gốc repo: python notebooks/01_DA_EDA/persona_link.py
Cần data/processed/{clean,cluster_labels}.csv và data/studentVle.csv.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT, FIG = ROOT / "notebooks/01_DA_EDA/outputs", ROOT / "notebooks/01_DA_EDA/figures"
KEY = ["code_module", "code_presentation", "id_student"]
ENG = ["active_days", "total_clicks", "login_per_week", "video_completion_rate", "forum_total"]
COL = {0: "#e34948", 1: "#2a78d6", 2: "#eda100", 3: "#1baf7a"}

df = pd.read_csv(ROOT / "data/processed/clean.csv")
n0 = len(df)
df = df.merge(pd.read_csv(ROOT / "data/processed/cluster_labels.csv")[KEY + ["cluster"]],
              on=KEY, validate="one_to_one")
assert len(df) == n0
names = {int(k): v["persona_name"] for k, v in json.load(open(ROOT / "models/persona_mapping.json")).items()}

# Cùng định nghĩa engagement score với DA_EDA.ipynb
df["forum_total"] = df.forum_posts + df.forum_replies
ranks = df.groupby(["code_module", "code_presentation"])[ENG].rank(pct=True)
df["engagement_score"] = (ranks.mean(axis=1) * 100).where(ranks.notna().sum(axis=1) >= 3)
df["at_risk"] = df.engagement_score < 25
df["fw"] = df.final_result.isin(["Fail", "Withdrawn"])

# 1. Nhóm at-risk theo KPI (engagement < 25) nằm ở persona nào
rows = []
for c, g in df.groupby("cluster"):
    r = g[g.at_risk]
    rows.append({"cluster": c, "persona": names[c], "n": len(g), "n_at_risk": len(r),
                 "pct_of_persona_at_risk": 100 * len(r) / len(g),
                 "pct_of_all_at_risk": 100 * len(r) / df.at_risk.sum(),
                 "n_fail_withdrawn": int(g.fw.sum()),
                 "pct_of_all_fail_withdrawn": 100 * g.fw.sum() / df.fw.sum(),
                 "fw_rate_at_risk": 100 * r.fw.mean() if len(r) else None,
                 "fw_rate_not_at_risk": 100 * g[~g.at_risk].fw.mean()})
risk = pd.DataFrame(rows).round(2)
r = df[df.at_risk]
kpi = {"precision_%": 100 * r.fw.mean(), "recall_%": 100 * r.fw.sum() / df.fw.sum()}
c02 = df[df.cluster.isin([0, 2])]
kpi_c02 = {"n": len(c02), "precision_%": 100 * c02.fw.mean(), "recall_%": 100 * c02.fw.sum() / df.fw.sum()}
pd.DataFrame([{"rule": "engagement_score < 25", "n": len(r), **kpi},
              {"rule": "persona 0 hoặc 2", **kpi_c02}]).round(2).to_csv(OUT / "persona_risk_rules.csv", index=False)
risk.to_csv(OUT / "persona_at_risk_overlap.csv", index=False)

# 2. Thời điểm rút khóa theo persona (so với ngày khai giảng)
w = df[(df.final_result == "Withdrawn") & df.date_unregistration.notna()]
wd = w.groupby("cluster").date_unregistration.agg(
    n="size", median="median", pct_before_day0=lambda s: 100 * (s < 0).mean(),
    pct_by_day3=lambda s: 100 * (s <= 3).mean(), pct_by_day28=lambda s: 100 * (s <= 28).mean()).round(2)
wd.to_csv(OUT / "persona_withdraw_timing.csv")

# 3. Click theo tuần. Mẫu số = learner còn ghi danh đến hết tuần đó, để người đã rút không kéo trung bình xuống
parts = []
for ch in pd.read_csv(ROOT / "data/studentVle.csv", usecols=KEY + ["date", "sum_click"], chunksize=2_000_000):
    ch = ch[(ch.date >= 0) & (ch.date < 84)]
    ch["week"] = ch.date // 7
    parts.append(ch.groupby(KEY + ["week"]).sum_click.sum())
clicks = pd.concat(parts).groupby(level=[0, 1, 2, 3]).sum().unstack("week", fill_value=0)
clicks = clicks.reindex(pd.MultiIndex.from_frame(df[KEY]), fill_value=0).reset_index(drop=True)
df["sub"] = df.cluster.astype(str)
df.loc[df.cluster == 1, "sub"] = df.fw.map({True: "1_fail_withdrawn", False: "1_pass_distinction"})
rows = []
for wk in range(12):
    on = df.date_unregistration.isna() | (df.date_unregistration >= (wk + 1) * 7)
    for lab, col in (("cluster", df.cluster.astype(str)), ("sub", df["sub"]), ("result", df.final_result)):
        for g, idx in df[on].groupby(col[on]).groups.items():
            if lab == "sub" and not g.startswith("1_"):
                continue
            s = clicks.loc[idx, wk]
            rows.append({"group": g, "week": wk, "n_enrolled": len(idx), "mean_clicks": s.mean(),
                         "median_clicks": s.median(), "pct_zero_click": 100 * (s == 0).mean()})
wk = pd.DataFrame(rows).round(2)
wk.to_csv(OUT / "persona_weekly_clicks.csv", index=False)

# 4. Trong persona 1: bao nhiêu người có tuần không click trong tuần 0-5 (chỉ tính người còn ghi danh đủ 6 tuần)
on = (df.cluster == 1) & (df.date_unregistration.isna() | (df.date_unregistration >= 42))
z = clicks.loc[on, range(6)] == 0
two = pd.concat([z[i] & z[i + 1] for i in range(5)], axis=1).any(axis=1)
idle = pd.DataFrame({"outcome": df.loc[on, "sub"], "any_idle_week": z.any(axis=1), "two_idle_weeks_in_a_row": two})
idle = idle.groupby("outcome").agg(n=("two_idle_weeks_in_a_row", "size"),
                                   pct_any_idle_week=("any_idle_week", lambda s: 100 * s.mean()),
                                   pct_two_idle_weeks=("two_idle_weeks_in_a_row", lambda s: 100 * s.mean())).round(2)
idle.to_csv(OUT / "persona1_idle_weeks.csv")
print(idle.to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for g, c, name, ls in [("0", COL[0], names[0], "-"), ("1", COL[1], names[1], "-"),
                       ("2", COL[2], names[2], "-"), ("3", COL[3], names[3], "-")]:
    s = wk[wk.group == g]
    axes[0].plot(s.week, s.mean_clicks, color=c, lw=2, ls=ls, label=name)
for g, ls, name in [("1_pass_distinction", "-", "Pass / Distinction"), ("1_fail_withdrawn", "--", "Fail / Withdrawn")]:
    s = wk[wk.group == g]
    axes[1].plot(s.week, s.mean_clicks, color=COL[1], lw=2, ls=ls, label=name)
axes[0].set_title("Theo persona")
axes[1].set_title("Bên trong persona 1 (Quiet Mainstream Learners)")
for ax in axes:
    ax.set_xlabel("tuần kể từ ngày khai giảng"); ax.set_ylabel("click TB / learner còn ghi danh")
    ax.set_ylim(0); ax.set_xticks(range(12)); ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
fig.suptitle("Click trung bình theo tuần trong 12 tuần đầu")
fig.tight_layout()
fig.savefig(FIG / "18_persona_weekly_clicks.png", dpi=150)

print(risk.to_string(), "\n", wd.to_string())
print(wk.pivot(index="week", columns="group", values="mean_clicks").to_string())
print(wk.pivot(index="week", columns="group", values="pct_zero_click").to_string())
print(wk.pivot(index="week", columns="group", values="n_enrolled").to_string())
print("at-risk", df.at_risk.sum(), round(100 * df.at_risk.mean(), 2))
