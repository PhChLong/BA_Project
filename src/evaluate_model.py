"""Module 5 (ML Engineer - Evaluation): validate cluster quality, stability, profiling, and personas.

Run from the repo root:
    python src/evaluate_model.py

Inputs:
    data/processed/clean.csv
    data/processed/train_features.csv
    data/processed/cluster_labels.csv
    models/pipeline.joblib
    models/feature_list.json

Outputs:
    notebooks/02_ML_Evaluation/outputs/*.csv
    docs/figures/evaluation/*.png
    docs/evaluation_report.md
    models/persona_mapping.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2_contingency, kruskal
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import FEATURE_NAMES, RAW_COLUMNS, FeatureBuilder  # noqa: E402

SEED = 42
KEYS = ["code_module", "code_presentation", "id_student"]
K_RANGE = list(range(2, 11))
GAP_SAMPLE = 6_000
GAP_REFS = 15
SIL_SAMPLE = 10_000
SIL_REPEATS = 5
HC_SAMPLE = 6_000
N_SUBSAMPLE = 30
SUBSAMPLE_FRAC = 0.80
N_BOOTSTRAP = 30
SEEDS_TEST = list(range(20)) + [42]
TSNE_SAMPLE = 6_000

OUT_DIR = ROOT / "notebooks" / "02_ML_Evaluation" / "outputs"
FIG_DIR = ROOT / "docs" / "figures" / "evaluation"
DOCS_DIR = ROOT / "docs"
MODELS_DIR = ROOT / "models"
for d in (OUT_DIR, FIG_DIR, DOCS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

PALETTE = {0: "#4C78A8", 1: "#F58518", 2: "#E45756", 3: "#54A24B"}
RESULT_COLORS = {
    "Distinction": "#2CA02C",
    "Pass": "#4C78A8",
    "Fail": "#F58518",
    "Withdrawn": "#E45756",
}


def say(msg: str = "") -> None:
    print(msg, flush=True)


def align_labels_by_overlap(ref: np.ndarray, cand: np.ndarray, k: int) -> tuple[np.ndarray, dict[int, int]]:
    """Map candidate cluster IDs onto reference cluster IDs via Hungarian algorithm."""
    cm = np.zeros((k, k), dtype=np.int64)
    for r, c in zip(ref, cand):
        if 0 <= r < k and 0 <= c < k:
            cm[r, c] += 1
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {int(c): int(r) for r, c in zip(row_ind, col_ind)}
    aligned = np.array([mapping.get(int(c), -1) for c in cand], dtype=ref.dtype)
    return aligned, mapping


def align_centroids(ref_c: np.ndarray, cand_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Match candidate centroids to reference centroids by minimizing total L2 distance."""
    dist = np.linalg.norm(ref_c[:, None, :] - cand_c[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(dist)
    mapping = {int(c): int(r) for r, c in zip(row_ind, col_ind)}
    shifts = np.array([dist[r, c] for r, c in zip(row_ind, col_ind)])
    ordered = np.zeros_like(cand_c)
    for r, c in zip(row_ind, col_ind):
        ordered[r] = cand_c[c]
    return ordered, shifts, mapping


def per_cluster_jaccard(ref: np.ndarray, aligned_cand: np.ndarray, k: int) -> dict[int, float]:
    """Compute Jaccard similarity per cluster after aligning labels to ref."""
    out = {}
    for cid in range(k):
        a = ref == cid
        b = aligned_cand == cid
        union = np.logical_or(a, b).sum()
        out[cid] = float(np.logical_and(a, b).sum() / union) if union > 0 else np.nan
    return out


def cramers_v(table: pd.DataFrame) -> tuple[float, float, float]:
    """Return (chi2, p_value, bias-corrected Cramer's V)."""
    chi2, p, _, _ = chi2_contingency(table)
    n = table.values.sum()
    phi2 = chi2 / n
    r, k = table.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(1, n - 1))
    rcorr = r - ((r - 1) ** 2) / max(1, n - 1)
    kcorr = k - ((k - 1) ** 2) / max(1, n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    v = np.sqrt(phi2corr / denom) if denom > 0 else 0.0
    return float(chi2), float(p), float(v)


def kruskal_epsilon_sq(series: pd.Series, groups: pd.Series) -> tuple[float, float, float]:
    """Return (H, p_value, epsilon_squared) ignoring missing values."""
    valid = series.notna() & groups.notna()
    s = series[valid]
    g = groups[valid]
    samples = [s[g == lvl].values for lvl in sorted(g.unique())]
    h, p = kruskal(*samples)
    n = len(s)
    k = len(samples)
    eps2 = max(0.0, (h - k + 1) / (n - k)) if n > k else 0.0
    return float(h), float(p), float(eps2)


def compute_da_engagement_score(df: pd.DataFrame) -> pd.Series:
    """Reproduce DA's engagement score (0-100): mean within-(module, presentation) pct rank."""
    tmp = df[["code_module", "code_presentation", "active_days", "total_clicks", "login_per_week", "video_completion_rate"]].copy()
    tmp["forum_total"] = df["forum_posts"].fillna(0) + df["forum_replies"].fillna(0)
    cols = ["active_days", "total_clicks", "login_per_week", "video_completion_rate", "forum_total"]
    ranks = tmp.groupby(["code_module", "code_presentation"])[cols].rank(pct=True) * 100.0
    return ranks.mean(axis=1)


def gap_statistic(
    X: np.ndarray,
    k_values: list[int],
    n_refs: int = GAP_REFS,
    sample_size: int = GAP_SAMPLE,
    seed: int = SEED,
) -> pd.DataFrame:
    """Compute Tibshirani-Walther-Hastie (2001) Gap Statistic using uniform bounding-box references."""
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    Xs = X[idx]
    mins = Xs.min(axis=0)
    maxs = Xs.max(axis=0)

    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xs)
        log_wk = float(np.log(km.inertia_))
        ref_logs = []
        for b in range(n_refs):
            Xr = rng.uniform(mins, maxs, size=Xs.shape)
            km_r = KMeans(n_clusters=k, n_init=5, random_state=seed + 1000 * k + b).fit(Xr)
            ref_logs.append(float(np.log(km_r.inertia_)))
        ref_mean = float(np.mean(ref_logs))
        ref_std = float(np.std(ref_logs, ddof=1))
        sk = float(ref_std * np.sqrt(1.0 + 1.0 / n_refs))
        rows.append(
            dict(
                k=k,
                log_wk=log_wk,
                ref_log_wk_mean=ref_mean,
                gap=ref_mean - log_wk,
                sk=sk,
            )
        )
    gdf = pd.DataFrame(rows)
    # 1-SE criterion: gap(k) - (gap(k+1) - sk(k+1)) >= 0
    diff = []
    for i in range(len(gdf) - 1):
        diff.append(float(gdf.loc[i, "gap"] - (gdf.loc[i + 1, "gap"] - gdf.loc[i + 1, "sk"])))
    diff.append(np.nan)
    gdf["gap_diff_1se"] = diff
    return gdf


def build_persona_mapping(df_prof: pd.DataFrame, k: int) -> dict:
    """Create validated cluster_id -> persona mapping with stats computed directly from df_prof."""
    assert k == 4, f"Persona definitions are calibrated for k=4, got k={k}"
    assert set(df_prof["cluster"].unique()) == {0, 1, 2, 3}

    # Guard against accidental label permutation if model is ever refit
    med_active = df_prof.groupby("cluster")["active_days"].median()
    med_missed = df_prof.groupby("cluster")["n_missed_assessments"].median()
    med_forum = df_prof.groupby("cluster")["forum_total"].median()
    sizes = df_prof["cluster"].value_counts()
    assert med_active.idxmin() == 0, "Expected cluster 0 to be the inactive group"
    assert sizes.idxmax() == 1, "Expected cluster 1 to be the largest mainstream group"
    assert med_missed.idxmax() == 2, "Expected cluster 2 to be the high-missed-assessments group"
    assert med_forum.idxmax() == 3, "Expected cluster 3 to be the active-forum group"

    n_total = len(df_prof)

    def stats_for(cid: int) -> dict:
        s = df_prof[df_prof["cluster"] == cid]
        res_pct = s["final_result"].value_counts(normalize=True) * 100.0
        fw_pct = float(res_pct.get("Fail", 0.0) + res_pct.get("Withdrawn", 0.0))
        return {
            "size": int(len(s)),
            "size_pct": round(len(s) / n_total * 100.0, 2),
            "outcome_pct": {
                r: round(float(res_pct.get(r, 0.0)), 2)
                for r in ("Distinction", "Pass", "Fail", "Withdrawn")
            },
            "fail_withdraw_rate_pct": round(fw_pct, 2),
            "key_metrics_median": {
                "active_days": round(float(s["active_days"].median()), 1),
                "total_clicks": round(float(s["total_clicks"].median()), 1),
                "login_per_week": round(float(s["login_per_week"].median()), 2),
                "video_completion_rate": round(float(s["video_completion_rate"].median()), 3),
                "recency_frac": round(float(s["recency_frac"].median()), 2),
                "activity_trend": round(float(s["activity_trend"].median()), 2),
                "forum_total": round(float(s["forum_total"].median()), 1),
                "n_submitted": round(float(s["n_submitted"].median()), 1),
                "n_due": round(float(s["n_due"].median()), 1),
                "n_missed_assessments": round(float(s["n_missed_assessments"].median()), 1),
                "pct_on_time_submitted": round(float(s["pct_on_time"].median()), 1) if s["pct_on_time"].notna().any() else None,
                "pct_no_submission": round(float(s["pct_on_time"].isna().mean() * 100.0), 1),
                "avg_score_submitted": round(float(s["avg_score"].median()), 1) if s["avg_score"].notna().any() else None,
                "engagement_score": round(float(s["engagement_score"].median()), 1),
                "studied_credits": round(float(s["studied_credits"].median()), 1),
            },
        }

    definitions = {
        0: {
            "persona_name": "Inactive Early Dropouts",
            "persona_name_vi": "Người đăng ký bỏ học sớm / Không kích hoạt",
            "risk_level": "critical",
            "intervention_priority": "pre_start_onboarding",
            "summary": (
                "Enrolled learners who never meaningfully activate on the VLE (median 0 active days, "
                "0 clicks, 98.9% never submit) and formally unregister early (96.3% Withdrawn). "
                "They carry the highest median credit load (90 vs 60 in other clusters), pointing to "
                "possible over-enrollment or onboarding friction."
            ),
            "distinguishing_traits": [
                "Near-zero VLE activity: median 0 active days, 0 clicks, 0 logins/week, 0% video completion.",
                "98.9% have zero assessment submissions; 96% officially unregister (recency_frac median 1.00).",
                "99.9% Fail or Withdrawn (96.3% Withdrawn, 3.6% Fail); median engagement score 12.9/100.",
                "Highest credit load across segments (median 90 credits, mean 96.8 vs median 60 elsewhere).",
            ],
            "recommendations": {
                "content": "Send a concise 5-minute welcome walkthrough and 'first quick win' micro-activity before Day 0.",
                "pacing": "Flag learners registered for >=90 credits with workload advisories and a lighter week-1 starter checklist.",
                "support": "Trigger automated Day 3 and Day 7 re-engagement nudges (email/SMS) if zero logins, followed by advisor check-in or smooth deferral/credit-reduction counseling.",
            },
        },
        1: {
            "persona_name": "Quiet Mainstream Learners",
            "persona_name_vi": "Người học phổ thông ít tương tác diễn đàn",
            "risk_level": "moderate",
            "intervention_priority": "monitor_fade_signals",
            "summary": (
                "The largest segment (61.0% of enrolments): independent learners who rarely post on forums "
                "(median 0 posts/replies) and keep up with due deadlines while enrolled (median 0 missed, "
                "77.8% on-time). Note: this cluster is internally heterogeneous — it combines quiet "
                "passers/distinctions (55.9%) with early withdrawers (30.0%) and failing completers (14.2%)."
            ),
            "distinguishing_traits": [
                "Moderate, self-directed engagement: median 45 active days, 694 clicks, 2.32 logins/week, 56% video completion.",
                "Passive forum behavior: median 0 posts/replies (mean 0.12) despite browsing discussions (median 76 forum clicks).",
                "Generally meets due assessments while active: median 0 missed, 77.8% on-time (among submitters), median score 75.8.",
                "Internally mixed outcomes (55.9% Pass/Distinction, 30.0% Withdrawn, 14.2% Fail) because n_missed_assessments stops counting after unregistration; watch activity_trend and recency_frac.",
            ],
            "recommendations": {
                "content": "Keep structured self-paced modules, concise summaries, and low-friction interactive checkpoints that do not require public forum posting.",
                "pacing": "Provide lightweight weekly progress bars and optional milestone reminders 48 hours before deadlines.",
                "support": "Use secondary risk rules inside this cluster: escalate to proactive outreach only when clicks drop sharply after week 1-3 or recency_frac rises / activity_trend nears 0.",
            },
        },
        2: {
            "persona_name": "Disengaged Assessment-Missers",
            "persona_name_vi": "Người học hụt hơi / Bỏ bài tập hàng loạt",
            "risk_level": "high",
            "intervention_priority": "highest_active_intervention",
            "summary": (
                "Learners who start late (median 8 days) and remain formally enrolled (only 7% unregister) "
                "but fade out sharply after early activity, missing the bulk of their assessments "
                "(median 8 missed of 11 due) and failing at an 89.5% rate. Highest-ROI target for early "
                "intervention because they do activate initially."
            ),
            "distinguishing_traits": [
                "Remain enrolled on paper (only 7% unregister) while accumulating heavy missed work: median 8 missed assessments out of 11 due (z = +2.33).",
                "Slow start and sharp mid-course drop-off: median 8 days to first activity, 10 active days, 0 clicks in second half (activity_trend 0.00, recency_frac 0.75).",
                "98.8% Fail or Withdrawn (89.5% Fail, 9.2% Withdrawn); lowest median score among active clusters (67.0; 34.7% never submit).",
                "Highest repeat-attempt rate (mean 0.27 previous attempts) and slightly over-represented in FFF and GGG.",
            ],
            "recommendations": {
                "content": "Offer scaffolded catch-up guides, worked examples, and bite-sized prerequisite refreshers ahead of early TMAs.",
                "pacing": "Introduce structured mini-deadlines and short-window flexible recovery options after the first missed assignment (do not wait until multiple misses accumulate).",
                "support": "Make this the #1 tutor-outreach queue: trigger personal check-in immediately on the first missed assessment or 7-10 consecutive inactive days, plus office-hour invitations and study-skills support.",
            },
        },
        3: {
            "persona_name": "Active Community Achievers",
            "persona_name_vi": "Người học tích cực & Gắn kết cộng đồng",
            "risk_level": "low",
            "intervention_priority": "retain_and_enrich",
            "summary": (
                "Highly engaged, early-starting, and socially active learners who participate throughout "
                "the entire course (median 117 active days, 12 forum posts/replies, recency_frac 0.03). "
                "They achieve the strongest outcomes (84.0% Pass/Distinction, 20.9% Distinction, median score 81.5)."
            ),
            "distinguishing_traits": [
                "Fastest start and highest sustained engagement: median 1 day to first activity, 117 active days, 2,357 clicks, 4.92 logins/week, 71% video completion.",
                "Defining forum contributors: median 12 posts/replies (4 posts, 7 replies; mean 18.6, z = +2.16) vs median 0 in all other clusters.",
                "Strongest academic consistency: 0 missed assessments (median), 90.9% on-time submissions, median score 81.5, 84.0% Pass/Distinction.",
                "Slightly older and more qualified profile (higher 35-55 age band and HE Qualification share) with lowest repeat-attempt rate (mean 0.13).",
            ],
            "recommendations": {
                "content": "Provide optional stretch readings, deeper challenge problems, and early access to enrichment topics to keep motivation high.",
                "pacing": "Allow self-accelerated progression without adding unnecessary reminder fatigue.",
                "support": "Minimize heavy remediation; invite top contributors to act as peer mentors or discussion catalysts (supporting Cluster 1 & 2 learners) and focus intervention only on rare score drops (8.7% Fail).",
            },
        },
    }

    mapping = {}
    for cid in range(k):
        entry = {"cluster_id": cid, **definitions[cid], **stats_for(cid)}
        mapping[str(cid)] = entry

    # Gate 5 consistency assertions
    assert set(mapping.keys()) == {str(i) for i in range(k)}
    assert sum(v["size"] for v in mapping.values()) == n_total
    for cid_str, v in mapping.items():
        assert v["cluster_id"] == int(cid_str)
        assert v["persona_name"] and v["summary"] and len(v["distinguishing_traits"]) >= 3
        assert set(v["recommendations"].keys()) == {"content", "pacing", "support"}
    return mapping


def run_evaluation() -> dict:
    t0 = time.time()
    say("=== 0. Loading artifacts and running Gate 4 integrity checks ===")
    df = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    train_feat = pd.read_csv(ROOT / "data" / "processed" / "train_features.csv")
    cluster_df = pd.read_csv(ROOT / "data" / "processed" / "cluster_labels.csv")
    feat_meta = json.loads((MODELS_DIR / "feature_list.json").read_text(encoding="utf-8"))
    pipe: Pipeline = joblib.load(MODELS_DIR / "pipeline.joblib")

    K = int(feat_meta["n_clusters"])
    assert len(df) == len(train_feat) == len(cluster_df), "Row count mismatch across processed files"
    assert (df[KEYS].values == cluster_df[KEYS].values).all(), "Key alignment mismatch with cluster_labels.csv"
    assert (df[KEYS].values == train_feat[KEYS].values).all(), "Key alignment mismatch with train_features.csv"

    F_pipe = pipe.named_steps["features"].transform(df[RAW_COLUMNS])
    max_feat_diff = float(np.abs(F_pipe.values - train_feat[FEATURE_NAMES].values).max())
    assert max_feat_diff < 1e-9, f"FeatureBuilder mismatch: {max_feat_diff}"

    labels_pred = pipe.predict(df[RAW_COLUMNS])
    labels_saved = cluster_df["cluster"].values
    assert (labels_pred == labels_saved).all(), "Reloaded pipeline predictions differ from cluster_labels.csv"
    labels = labels_saved

    forbidden = {"final_result", "avg_score"}
    assert forbidden.isdisjoint(set(feat_meta["raw_input_columns"] + feat_meta["engineered_features"]))

    scaler: RobustScaler = pipe.named_steps["scaler"]
    kmeans: KMeans = pipe.named_steps["kmeans"]
    X = scaler.transform(F_pipe)
    assert np.isfinite(X).all(), "Non-finite values in scaled feature matrix"

    say(f"   clean.csv: {df.shape[0]:,} x {df.shape[1]}, unique id_student: {df['id_student'].nunique():,}")
    say(f"   pipeline reload verified: exact match on {len(labels):,}/{len(labels):,} rows (max feat diff {max_feat_diff:.2e})")
    say(f"   KMeans params: n_clusters={kmeans.n_clusters}, n_init={kmeans.n_init}, random_state={kmeans.random_state}, inertia={kmeans.inertia_:.3f}")
    say(f"   FeatureBuilder.delay_fill_ = {pipe.named_steps['features'].delay_fill_:.6f}")

    # RobustScaler variance diagnostic
    q = F_pipe.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).T
    q["iqr"] = q[0.75] - q[0.25]
    q["scaler_center"] = scaler.center_
    q["scaler_scale"] = scaler.scale_
    q["scaled_std"] = X.std(axis=0, ddof=1)
    q["scaled_var"] = X.var(axis=0, ddof=1)
    q["var_share_pct"] = q["scaled_var"] / q["scaled_var"].sum() * 100.0
    q["pct_zero"] = (F_pipe == 0).mean() * 100.0
    q.index.name = "feature"
    q.to_csv(OUT_DIR / "robust_scaler_variance_check.csv")
    say(f"   Top 3 variance share after RobustScaler: {q['var_share_pct'].nlargest(3).round(2).to_dict()}")

    # ------------------------------------------------------------------ A. Cluster quality
    say("\n=== A. Cluster quality validation ===")
    # Full-dataset silhouette for k=4
    t_sil = time.time()
    sil_vals_full = silhouette_samples(X, labels)
    sil_full_mean = float(sil_vals_full.mean())
    say(f"   Exact full-dataset silhouette (k={K}, n={len(X):,}): {sil_full_mean:.4f} ({time.time() - t_sil:.1f}s)")

    # Repeated sampled silhouette for stability comparison with Modeling's 0.427
    sampled_sils = [
        float(silhouette_score(X, labels, sample_size=SIL_SAMPLE, random_state=SEED + r))
        for r in range(SIL_REPEATS)
    ]
    say(f"   Sampled silhouette (n={SIL_SAMPLE:,}, {SIL_REPEATS} repeats): mean={np.mean(sampled_sils):.4f}, std={np.std(sampled_sils, ddof=1):.4f}, seed42={sampled_sils[0]:.4f}")

    # Per-cluster silhouette summary (exact full dataset)
    sil_rows = []
    for cid in range(K):
        vals = sil_vals_full[labels == cid]
        sil_rows.append(
            dict(
                cluster=cid,
                size=int(len(vals)),
                size_pct=round(len(vals) / len(labels) * 100.0, 2),
                sil_mean=round(float(vals.mean()), 4),
                sil_median=round(float(np.median(vals)), 4),
                sil_std=round(float(vals.std(ddof=1)), 4),
                sil_q25=round(float(np.quantile(vals, 0.25)), 4),
                sil_q75=round(float(np.quantile(vals, 0.75)), 4),
                sil_min=round(float(vals.min()), 4),
                sil_max=round(float(vals.max()), 4),
                pct_negative=round(float((vals < 0).mean() * 100.0), 2),
                n_negative=int((vals < 0).sum()),
            )
        )
    sil_pc_df = pd.DataFrame(sil_rows)
    sil_pc_df.to_csv(OUT_DIR / "silhouette_per_cluster.csv", index=False)
    say(sil_pc_df[["cluster", "size", "size_pct", "sil_mean", "sil_median", "pct_negative"]].to_string(index=False))

    # k = 2..10 metrics (independent recalculation, n_init=20)
    k_rows = []
    k_labels_store = {}
    for k in K_RANGE:
        km_k = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
        lab_k = km_k.labels_
        if k in (3, 4, 5):
            k_labels_store[k] = lab_k
        sil_k = float(silhouette_score(X, lab_k, sample_size=SIL_SAMPLE, random_state=SEED))
        db_k = float(davies_bouldin_score(X, lab_k))
        ch_k = float(calinski_harabasz_score(X, lab_k))
        vc = pd.Series(lab_k).value_counts(normalize=True).sort_values(ascending=False) * 100.0
        k_rows.append(
            dict(
                k=k,
                inertia=round(float(km_k.inertia_), 2),
                silhouette_10k=round(sil_k, 4),
                davies_bouldin=round(db_k, 4),
                calinski_harabasz=round(ch_k, 2),
                max_cluster_pct=round(float(vc.iloc[0]), 2),
                min_cluster_pct=round(float(vc.iloc[-1]), 2),
            )
        )
    k_df = pd.DataFrame(k_rows)
    k_df["inertia_drop_pct"] = (-k_df["inertia"].pct_change() * 100.0).round(2)

    # Gap statistic
    t_gap = time.time()
    gap_df = gap_statistic(X, K_RANGE, n_refs=GAP_REFS, sample_size=GAP_SAMPLE, seed=SEED)
    k_df = k_df.merge(gap_df[["k", "gap", "sk", "gap_diff_1se"]], on="k", how="left")
    k_df["gap"] = k_df["gap"].round(4)
    k_df["sk"] = k_df["sk"].round(4)
    k_df["gap_diff_1se"] = k_df["gap_diff_1se"].round(4)
    k_df.to_csv(OUT_DIR / "k_selection_metrics.csv", index=False)
    say(f"   Gap statistic done ({time.time() - t_gap:.1f}s):")
    say(k_df[["k", "inertia_drop_pct", "silhouette_10k", "davies_bouldin", "calinski_harabasz", "gap", "sk", "max_cluster_pct", "min_cluster_pct"]].to_string(index=False))

    # Compare k=3, 4, 5 outcome & size breakdown
    k_comp_rows = []
    for k in (3, 4, 5):
        lk = k_labels_store[k]
        ct = pd.crosstab(lk, df["final_result"], normalize="index") * 100.0
        for cid in sorted(np.unique(lk)):
            m = lk == cid
            k_comp_rows.append(
                dict(
                    k=k,
                    cluster=int(cid),
                    size=int(m.sum()),
                    size_pct=round(float(m.mean() * 100.0), 2),
                    Distinction_pct=round(float(ct.loc[cid, "Distinction"]), 1),
                    Pass_pct=round(float(ct.loc[cid, "Pass"]), 1),
                    Fail_pct=round(float(ct.loc[cid, "Fail"]), 1),
                    Withdrawn_pct=round(float(ct.loc[cid, "Withdrawn"]), 1),
                    median_active_days=round(float(df.loc[m, "active_days"].median()), 1),
                    median_n_missed=round(float(df.loc[m, "n_missed_assessments"].median()), 1),
                )
            )
    pd.DataFrame(k_comp_rows).to_csv(OUT_DIR / "k3_k4_k5_comparison.csv", index=False)

    # Apples-to-apples algorithm check on the SAME 6,000-row sample
    rng_hc = np.random.RandomState(SEED)
    hc_idx = rng_hc.choice(len(X), size=HC_SAMPLE, replace=False)
    Xh = X[hc_idx]
    alg_rows = []
    for name, lab_h in [
        ("K-Means (k=4, fitted full, eval 6k)", labels[hc_idx]),
        ("K-Means (k=4, fitted 6k)", KMeans(n_clusters=K, n_init=20, random_state=SEED).fit_predict(Xh)),
        ("Hierarchical Ward (k=4, 6k)", AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(Xh)),
        ("Hierarchical Average (k=4, 6k)", AgglomerativeClustering(n_clusters=K, linkage="average").fit_predict(Xh)),
        ("Hierarchical Complete (k=4, 6k)", AgglomerativeClustering(n_clusters=K, linkage="complete").fit_predict(Xh)),
        ("DBSCAN (eps=0.888, ms=30, 6k)", DBSCAN(eps=0.888, min_samples=30).fit_predict(Xh)),
    ]:
        valid = lab_h >= 0
        ncl = len(set(lab_h[valid]))
        noise_pct = float((lab_h == -1).mean() * 100.0)
        if ncl >= 2:
            s_val = float(silhouette_score(Xh[valid], lab_h[valid]))
            db_val = float(davies_bouldin_score(Xh[valid], lab_h[valid]))
            ch_val = float(calinski_harabasz_score(Xh[valid], lab_h[valid]))
        else:
            s_val = db_val = ch_val = np.nan
        ari_vs_km = float(adjusted_rand_score(labels[hc_idx][valid], lab_h[valid])) if valid.sum() > 0 else np.nan
        vc = pd.Series(lab_h[valid]).value_counts(normalize=True) * 100.0
        alg_rows.append(
            dict(
                model=name,
                n_clusters=ncl,
                noise_pct=round(noise_pct, 2),
                silhouette=round(s_val, 4),
                davies_bouldin=round(db_val, 4),
                calinski_harabasz=round(ch_val, 1),
                min_cluster_pct=round(float(vc.min()), 2) if len(vc) else np.nan,
                max_cluster_pct=round(float(vc.max()), 2) if len(vc) else np.nan,
                ari_vs_final_kmeans=round(ari_vs_km, 4),
            )
        )
    alg_df = pd.DataFrame(alg_rows)
    alg_df.to_csv(OUT_DIR / "algorithm_comparison_same_sample.csv", index=False)

    # Figure 01: k selection (Elbow, Silhouette, DB, CH, Gap, Min/Max size)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes[0, 0].plot(k_df["k"], k_df["inertia"], "o-", color="#4C78A8", lw=2)
    axes[0, 0].set_title("Elbow (Inertia)")
    axes[0, 0].set_ylabel("Inertia (WCSS)")

    axes[0, 1].plot(k_df["k"], k_df["silhouette_10k"], "o-", color="#54A24B", lw=2)
    axes[0, 1].set_title("Silhouette Score (10k sample, higher = better)")
    axes[0, 1].set_ylabel("Silhouette")

    axes[0, 2].plot(k_df["k"], k_df["davies_bouldin"], "o-", color="#E45756", lw=2)
    axes[0, 2].set_title("Davies-Bouldin Index (lower = better)")
    axes[0, 2].set_ylabel("DB Index")

    axes[1, 0].plot(k_df["k"], k_df["calinski_harabasz"], "o-", color="#72B7B2", lw=2)
    axes[1, 0].set_title("Calinski-Harabasz Index (higher = better)")
    axes[1, 0].set_ylabel("CH Index")

    axes[1, 1].errorbar(k_df["k"], k_df["gap"], yerr=k_df["sk"], fmt="o-", color="#B279A2", capsize=4, lw=2)
    axes[1, 1].set_title(f"Gap Statistic (n={GAP_SAMPLE:,}, B={GAP_REFS})")
    axes[1, 1].set_ylabel("Gap(k) ± s_k")

    axes[1, 2].plot(k_df["k"], k_df["max_cluster_pct"], "o-", color="#F58518", label="Largest cluster %", lw=2)
    axes[1, 2].plot(k_df["k"], k_df["min_cluster_pct"], "s-", color="#4C78A8", label="Smallest cluster %", lw=2)
    axes[1, 2].set_title("Cluster Size Balance (%)")
    axes[1, 2].set_ylabel("% of learners")
    axes[1, 2].legend(frameon=False)

    for ax in axes.ravel():
        ax.axvline(K, ls="--", color="#333333", alpha=0.7)
        ax.set_xlabel("Number of clusters (k)")
        ax.set_xticks(K_RANGE)
        ax.grid(alpha=0.25)
    fig.suptitle("K-Means Optimal k Validation (k = 2..10, dashed line = chosen k = 4)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_k_selection_gap_stat.png", dpi=140)
    plt.close(fig)

    # Figure 02: Silhouette plot for k=4 (exact, stratified subsample 10k for crisp bars) + k=3,4,5 comparison
    rng_sp = np.random.RandomState(SEED)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=False)
    for ax, k_show in zip(axes, (3, 4, 5)):
        lk = labels if k_show == 4 else k_labels_store[k_show]
        # Stratified draw up to 10k preserving proportions for fast plotting
        idx_parts = []
        for cid in range(k_show):
            c_idx = np.where(lk == cid)[0]
            take = max(1, int(round(len(c_idx) / len(lk) * SIL_SAMPLE)))
            idx_parts.append(rng_sp.choice(c_idx, size=min(take, len(c_idx)), replace=False))
        s_idx = np.concatenate(idx_parts)
        sv = sil_vals_full[s_idx] if k_show == 4 else silhouette_samples(X[s_idx], lk[s_idx])
        sl = lk[s_idx]
        avg_s = sil_full_mean if k_show == 4 else float(sv.mean())
        y_lower = 150
        for cid in range(k_show):
            vals = np.sort(sv[sl == cid])
            y_upper = y_lower + len(vals)
            color = PALETTE.get(cid, plt.cm.tab10(cid / 10.0))
            ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals, facecolor=color, edgecolor=color, alpha=0.8)
            pct = (lk == cid).mean() * 100.0
            c_mean = sil_pc_df.loc[sil_pc_df["cluster"] == cid, "sil_mean"].values[0] if k_show == 4 else float(vals.mean())
            ax.text(-0.28, y_lower + 0.45 * len(vals), f"C{cid} ({pct:.1f}%)\nμ={c_mean:.2f}", fontsize=8.5, va="center")
            y_lower = y_upper + 250
        ax.axvline(avg_s, color="red", ls="--", lw=1.5, label=f"Mean = {avg_s:.3f}")
        ax.set_xlim(-0.32, 0.98)
        ax.set_yticks([])
        ax.set_xlabel("Silhouette coefficient")
        tag = " (chosen, exact)" if k_show == 4 else " (10k stratified)"
        ax.set_title(f"k = {k_show}{tag}")
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Silhouette Diagrams Across k = 3, 4, 5", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_silhouette_plot_k4.png", dpi=140)
    plt.close(fig)

    # ------------------------------------------------------------------ B. Stability
    say("\n=== B. Stability checks ===")
    def make_pipe(seed: int, n_init: int = 10) -> Pipeline:
        return Pipeline([
            ("features", FeatureBuilder()),
            ("scaler", RobustScaler()),
            ("kmeans", KMeans(n_clusters=K, n_init=n_init, random_state=seed)),
        ])

    # B1a: Subsample (80%, no replacement)
    t_sub = time.time()
    rng_b = np.random.RandomState(SEED)
    stab_rows = []
    jac_records = []
    n_total = len(df)
    n_sub = int(round(n_total * SUBSAMPLE_FRAC))
    raw_df = df[RAW_COLUMNS]

    for i in range(N_SUBSAMPLE):
        idx = rng_b.choice(n_total, size=n_sub, replace=False)
        p_i = make_pipe(SEED + i, n_init=10).fit(raw_df.iloc[idx])
        pred_in = p_i.named_steps["kmeans"].labels_
        ref_in = labels[idx]
        ari = float(adjusted_rand_score(ref_in, pred_in))
        nmi = float(normalized_mutual_info_score(ref_in, pred_in))
        aligned, _ = align_labels_by_overlap(ref_in, pred_in, K)
        jac = per_cluster_jaccard(ref_in, aligned, K)
        # Also evaluate on full dataset via predict
        pred_all = p_i.predict(raw_df)
        ari_all = float(adjusted_rand_score(labels, pred_all))
        stab_rows.append(dict(method="subsample_80", iteration=i, ari_in=ari, nmi_in=nmi, ari_oob_or_all=ari_all))
        jac_records.append(dict(method="subsample_80", iteration=i, **{f"jac_c{c}": jac[c] for c in range(K)}))

    # B1b: Bootstrap (100%, with replacement)
    for i in range(N_BOOTSTRAP):
        idx = rng_b.choice(n_total, size=n_total, replace=True)
        in_mask = np.zeros(n_total, dtype=bool)
        in_mask[idx] = True
        oob_idx = np.where(~in_mask)[0]
        p_i = make_pipe(SEED + 100 + i, n_init=10).fit(raw_df.iloc[idx])
        pred_oob = p_i.predict(raw_df.iloc[oob_idx])
        ref_oob = labels[oob_idx]
        pred_all = p_i.predict(raw_df)
        ari_oob = float(adjusted_rand_score(ref_oob, pred_oob))
        nmi_oob = float(normalized_mutual_info_score(ref_oob, pred_oob))
        ari_all = float(adjusted_rand_score(labels, pred_all))
        aligned_oob, _ = align_labels_by_overlap(ref_oob, pred_oob, K)
        jac = per_cluster_jaccard(ref_oob, aligned_oob, K)
        stab_rows.append(dict(method="bootstrap_oob", iteration=i, ari_in=ari_all, nmi_in=nmi_oob, ari_oob_or_all=ari_oob))
        jac_records.append(dict(method="bootstrap_oob", iteration=i, **{f"jac_c{c}": jac[c] for c in range(K)}))

    stab_df = pd.DataFrame(stab_rows)
    jac_df = pd.DataFrame(jac_records)
    stab_df.to_csv(OUT_DIR / "bootstrap_stability.csv", index=False)

    # Summarize per-cluster Jaccard
    pc_stab_rows = []
    for method in ("subsample_80", "bootstrap_oob"):
        sub_j = jac_df[jac_df["method"] == method]
        for cid in range(K):
            vals = sub_j[f"jac_c{cid}"]
            pc_stab_rows.append(
                dict(
                    method=method,
                    cluster=cid,
                    jaccard_mean=round(float(vals.mean()), 4),
                    jaccard_std=round(float(vals.std(ddof=1)), 4),
                    jaccard_min=round(float(vals.min()), 4),
                    jaccard_median=round(float(vals.median()), 4),
                )
            )
    pc_stab_df = pd.DataFrame(pc_stab_rows)
    pc_stab_df.to_csv(OUT_DIR / "per_cluster_stability.csv", index=False)
    say(f"   Subsample/bootstrap done ({time.time() - t_sub:.1f}s)")
    say(stab_df.groupby("method")[["ari_in", "nmi_in", "ari_oob_or_all"]].agg(["mean", "std", "min"]).round(4).to_string())

    # B2: Multi-seed stability (21 seeds, n_init=20 vs reference seed=42)
    ref_centroids = kmeans.cluster_centers_
    seed_rows = []
    for s in SEEDS_TEST:
        km_s = KMeans(n_clusters=K, n_init=20, random_state=s).fit(X)
        ari_s = float(adjusted_rand_score(labels, km_s.labels_))
        nmi_s = float(normalized_mutual_info_score(labels, km_s.labels_))
        _, shifts, _ = align_centroids(ref_centroids, km_s.cluster_centers_)
        seed_rows.append(
            dict(
                seed=s,
                n_init=20,
                inertia=round(float(km_s.inertia_), 4),
                ari_vs_ref=round(ari_s, 6),
                nmi_vs_ref=round(nmi_s, 6),
                centroid_shift_mean=round(float(shifts.mean()), 6),
                centroid_shift_max=round(float(shifts.max()), 6),
                **{f"shift_c{c}": round(float(shifts[c]), 6) for c in range(K)},
            )
        )
    # Also test n_init=10 for first 10 seeds to compare with modeling sweep
    for s in range(10):
        km_s = KMeans(n_clusters=K, n_init=10, random_state=s).fit(X)
        ari_s = float(adjusted_rand_score(labels, km_s.labels_))
        nmi_s = float(normalized_mutual_info_score(labels, km_s.labels_))
        _, shifts, _ = align_centroids(ref_centroids, km_s.cluster_centers_)
        seed_rows.append(
            dict(
                seed=s,
                n_init=10,
                inertia=round(float(km_s.inertia_), 4),
                ari_vs_ref=round(ari_s, 6),
                nmi_vs_ref=round(nmi_s, 6),
                centroid_shift_mean=round(float(shifts.mean()), 6),
                centroid_shift_max=round(float(shifts.max()), 6),
                **{f"shift_c{c}": round(float(shifts[c]), 6) for c in range(K)},
            )
        )
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(OUT_DIR / "seed_stability.csv", index=False)
    s20 = seed_df[seed_df["n_init"] == 20]
    say(f"   Multi-seed (n_init=20, n={len(s20)}): ARI mean={s20['ari_vs_ref'].mean():.6f}, min={s20['ari_vs_ref'].min():.6f}, max centroid shift={s20['centroid_shift_max'].max():.6f}")

    # B3: Cohort stability (2013 -> 2014, and pre-2014J -> 2014J)
    cohort_rows = []
    cohort_splits = [
        ("Train 2013 -> Eval 2014", df["code_presentation"].isin(["2013B", "2013J"]), df["code_presentation"].isin(["2014B", "2014J"])),
        ("Train 2013+2014B -> Eval 2014J", df["code_presentation"].isin(["2013B", "2013J", "2014B"]), df["code_presentation"] == "2014J"),
    ]
    ct_2013_2014 = None
    for label_split, m_tr, m_te in cohort_splits:
        p_tr = make_pipe(SEED, n_init=20).fit(raw_df.loc[m_tr])
        p_te = make_pipe(SEED, n_init=20).fit(raw_df.loc[m_te])
        pred_from_tr = p_tr.predict(raw_df.loc[m_te])
        fit_on_te = p_te.named_steps["kmeans"].labels_
        full_te = labels[m_te]

        # Align both to full-model labels on test for readability
        al_tr, _ = align_labels_by_overlap(full_te, pred_from_tr, K)
        al_te, _ = align_labels_by_overlap(full_te, fit_on_te, K)
        if label_split.startswith("Train 2013 ->"):
            ct_2013_2014 = pd.crosstab(
                pd.Series(al_te, name="Refit on 2014"),
                pd.Series(al_tr, name="Predicted by 2013 model"),
            )
            ct_2013_2014.to_csv(OUT_DIR / "cohort_2013_vs_2014_crosstab.csv")

        X_te_trspace = p_tr.named_steps["scaler"].transform(p_tr.named_steps["features"].transform(raw_df.loc[m_te]))
        X_te_own = p_te.named_steps["scaler"].transform(p_te.named_steps["features"].transform(raw_df.loc[m_te]))
        km_te_fixed_scaler = KMeans(n_clusters=K, n_init=20, random_state=SEED).fit(X_te_trspace)
        ari_fixed_scaler = float(adjusted_rand_score(km_te_fixed_scaler.labels_, pred_from_tr))
        sil_tr_on_te = float(silhouette_score(X_te_trspace, pred_from_tr, sample_size=min(SIL_SAMPLE, int(m_te.sum())), random_state=SEED))
        sil_own_te = float(silhouette_score(X_te_own, fit_on_te, sample_size=min(SIL_SAMPLE, int(m_te.sum())), random_state=SEED))
        # Centroid shift in train's scaled space (compare train centroids vs mean of refit clusters in train space)
        c_tr = p_tr.named_steps["kmeans"].cluster_centers_
        c_te_in_tr = np.vstack([X_te_trspace[al_te == cid].mean(axis=0) for cid in range(K)])
        _, c_shifts, _ = align_centroids(c_tr, c_te_in_tr)
        cohort_rows.append(
            dict(
                split=label_split,
                n_train=int(m_tr.sum()),
                n_eval=int(m_te.sum()),
                ari_tr_vs_refit_own_scaler=round(float(adjusted_rand_score(fit_on_te, pred_from_tr)), 4),
                ari_tr_vs_refit_fixed_scaler=round(ari_fixed_scaler, 4),
                nmi_tr_vs_refit=round(float(normalized_mutual_info_score(fit_on_te, pred_from_tr)), 4),
                agreement_pct=round(float((al_tr == al_te).mean() * 100.0), 2),
                ari_tr_vs_full=round(float(adjusted_rand_score(full_te, pred_from_tr)), 4),
                ari_refit_vs_full=round(float(adjusted_rand_score(full_te, fit_on_te)), 4),
                sil_train_model_on_eval=round(sil_tr_on_te, 4),
                sil_refit_model_on_eval=round(sil_own_te, 4),
                centroid_shift_mean=round(float(c_shifts.mean()), 4),
                centroid_shift_max=round(float(c_shifts.max()), 4),
            )
        )
    cohort_df = pd.DataFrame(cohort_rows)
    cohort_df.to_csv(OUT_DIR / "cohort_stability.csv", index=False)

    # Diagnose RobustScaler IQR jump between 2013 and 2014
    m13 = df["code_presentation"].isin(["2013B", "2013J"])
    m14 = df["code_presentation"].isin(["2014B", "2014J"])
    f13 = FeatureBuilder().fit_transform(raw_df.loc[m13])
    f14 = FeatureBuilder().fit_transform(raw_df.loc[m14])
    sc13 = RobustScaler().fit(f13)
    sc14 = RobustScaler().fit(f14)
    pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "q75_2013": f13.quantile(0.75).values.round(4),
            "q75_2014": f14.quantile(0.75).values.round(4),
            "scale_2013": sc13.scale_.round(4),
            "scale_2014": sc14.scale_.round(4),
            "scale_ratio_2014_over_2013": (sc14.scale_ / sc13.scale_).round(4),
        }
    ).to_csv(OUT_DIR / "cohort_scaler_shift_2013_2014.csv", index=False)

    say("   Cohort stability:")
    say(cohort_df[["split", "ari_tr_vs_refit_own_scaler", "ari_tr_vs_refit_fixed_scaler", "agreement_pct", "sil_train_model_on_eval"]].to_string(index=False))

    # Cluster shares across presentations (baseline for M7)
    cohort_shares = pd.crosstab(df["code_presentation"], labels, normalize="index").mul(100.0).round(2)
    cohort_shares.columns = [f"cluster_{c}_pct" for c in cohort_shares.columns]
    cohort_shares.to_csv(OUT_DIR / "cohort_cluster_shares.csv")

    # B4: Sensitivity checks (no bots, no imputed/recomputed flags, StandardScaler diagnostic, delay_na drop)
    flag_cols = ["is_bot_like", "first_activity_recomputed", "login_per_week_imputed", "video_completion_rate_imputed", "forum_posts_imputed"]
    any_flag = df[flag_cols].sum(axis=1) > 0
    sens_rows = []
    for name, mask in [
        ("Exclude is_bot_like == 1 (163 rows)", df["is_bot_like"] == 0),
        ("Exclude video_completion_rate_imputed (1,338 rows)", df["video_completion_rate_imputed"] == 0),
        ("Exclude any cleaning flag == 1", ~any_flag),
        ("Exclude post-unreg-only clicks (active>0 & delay NaN)", ~((df["active_days"] > 0) & df["days_to_first_activity_since_open"].isna())),
    ]:
        p_s = make_pipe(SEED, n_init=20).fit(raw_df.loc[mask])
        ls = p_s.named_steps["kmeans"].labels_
        ref_m = labels[mask]
        al_s, _ = align_labels_by_overlap(ref_m, ls, K)
        Xs = p_s.named_steps["scaler"].transform(p_s.named_steps["features"].transform(raw_df.loc[mask]))
        sil_s = float(silhouette_score(Xs, ls, sample_size=SIL_SAMPLE, random_state=SEED))
        sens_rows.append(
            dict(
                check=name,
                n_rows=int(mask.sum()),
                n_excluded=int((~mask).sum()),
                ari_vs_full=round(float(adjusted_rand_score(ref_m, ls)), 4),
                nmi_vs_full=round(float(normalized_mutual_info_score(ref_m, ls)), 4),
                agreement_pct=round(float((al_s == ref_m).mean() * 100.0), 2),
                silhouette_10k=round(sil_s, 4),
            )
        )

    # Diagnostic: StandardScaler instead of RobustScaler (same 9 features, k=4)
    p_std = Pipeline([
        ("features", FeatureBuilder()),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=K, n_init=20, random_state=SEED)),
    ]).fit(raw_df)
    l_std = p_std.named_steps["kmeans"].labels_
    X_std = p_std.named_steps["scaler"].transform(F_pipe)
    al_std, _ = align_labels_by_overlap(labels, l_std, K)
    sens_rows.append(
        dict(
            check="Diagnostic: StandardScaler (vs RobustScaler, k=4)",
            n_rows=len(df),
            n_excluded=0,
            ari_vs_full=round(float(adjusted_rand_score(labels, l_std)), 4),
            nmi_vs_full=round(float(normalized_mutual_info_score(labels, l_std)), 4),
            agreement_pct=round(float((al_std == labels).mean() * 100.0), 2),
            silhouette_10k=round(float(silhouette_score(X_std, l_std, sample_size=SIL_SAMPLE, random_state=SEED)), 4),
        )
    )
    # Save StandardScaler cluster sizes & outcomes for diagnostic reference in feedback
    std_ct = pd.crosstab(al_std, df["final_result"], normalize="index").mul(100.0).round(1)
    std_ct.insert(0, "size", pd.Series(al_std).value_counts().sort_index())
    std_ct.insert(1, "size_pct", (std_ct["size"] / len(al_std) * 100.0).round(1))
    std_ct.index.name = "aligned_cluster"
    std_ct.to_csv(OUT_DIR / "diagnostic_standard_scaler_k4.csv")

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUT_DIR / "sensitivity_checks.csv", index=False)
    say("   Sensitivity checks:")
    say(sens_df[["check", "ari_vs_full", "agreement_pct", "silhouette_10k"]].to_string(index=False))

    # Figure 03: Bootstrap/subsample ARI + Per-cluster Jaccard + Multi-seed ARI
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    sub_ari = stab_df[stab_df["method"] == "subsample_80"]["ari_in"]
    sub_nmi = stab_df[stab_df["method"] == "subsample_80"]["nmi_in"]
    boot_ari = stab_df[stab_df["method"] == "bootstrap_oob"]["ari_oob_or_all"]
    boot_nmi = stab_df[stab_df["method"] == "bootstrap_oob"]["nmi_in"]
    axes[0].boxplot(
        [sub_ari, sub_nmi, boot_ari, boot_nmi],
        tick_labels=["Sub 80%\nARI", "Sub 80%\nNMI", "Boot OOB\nARI", "Boot OOB\nNMI"],
        patch_artist=True,
        boxprops=dict(facecolor="#4C78A8", alpha=0.65),
        medianprops=dict(color="black", lw=1.8),
    )
    axes[0].set_ylim(max(0.0, min(sub_ari.min(), boot_ari.min()) - 0.05), 1.01)
    axes[0].set_title(f"Resampling Stability (n={N_SUBSAMPLE} each)")
    axes[0].set_ylabel("Score vs full-data model")
    axes[0].grid(axis="y", alpha=0.25)

    x_pos = np.arange(K)
    w = 0.35
    j_sub = pc_stab_df[pc_stab_df["method"] == "subsample_80"].sort_values("cluster")
    j_boot = pc_stab_df[pc_stab_df["method"] == "bootstrap_oob"].sort_values("cluster")
    axes[1].bar(x_pos - w / 2, j_sub["jaccard_mean"], w, yerr=j_sub["jaccard_std"], capsize=3, label="Subsample 80%", color="#4C78A8", alpha=0.85)
    axes[1].bar(x_pos + w / 2, j_boot["jaccard_mean"], w, yerr=j_boot["jaccard_std"], capsize=3, label="Bootstrap OOB", color="#F58518", alpha=0.85)
    axes[1].axhline(0.85, ls="--", color="#2CA02C", lw=1.2, label="Highly stable (0.85)")
    axes[1].axhline(0.75, ls=":", color="#E45756", lw=1.2, label="Stable (0.75)")
    axes[1].set_xticks(x_pos, [f"Cluster {c}" for c in range(K)])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Mean Jaccard (± std)")
    axes[1].set_title("Per-Cluster Jaccard Stability")
    axes[1].legend(fontsize=8, frameon=True, loc="lower left")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].plot(range(len(s20)), s20["ari_vs_ref"].values, "o-", color="#54A24B", label="n_init=20 ARI")
    s10 = seed_df[seed_df["n_init"] == 10]
    axes[2].plot(range(len(s10)), s10["ari_vs_ref"].values, "s--", color="#B279A2", label="n_init=10 ARI")
    axes[2].set_ylim(max(0.0, seed_df["ari_vs_ref"].min() - 0.05), 1.005)
    axes[2].set_xlabel("Seed index")
    axes[2].set_ylabel("ARI vs reference (seed=42, n_init=20)")
    axes[2].set_title("Multi-Seed Stability")
    axes[2].legend(fontsize=8.5, frameon=True)
    axes[2].grid(alpha=0.25)
    fig.suptitle("Cluster Stability: Resampling, Per-Cluster Jaccard & Random Seeds", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_stability_bootstrap_seeds.png", dpi=140)
    plt.close(fig)

    # Figure 04: Cohort stability & Sensitivity
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    im = axes[0].imshow(ct_2013_2014.values, cmap="Blues")
    axes[0].set_xticks(range(K), [f"C{c}" for c in ct_2013_2014.columns])
    axes[0].set_yticks(range(K), [f"C{c}" for c in ct_2013_2014.index])
    axes[0].set_xlabel("Predicted by 2013 model")
    axes[0].set_ylabel("Refit independently on 2014")
    axes[0].set_title(
        f"2013 → 2014 Transfer\n(own scaler ARI={cohort_df.loc[0, 'ari_tr_vs_refit_own_scaler']:.3f} | fixed={cohort_df.loc[0, 'ari_tr_vs_refit_fixed_scaler']:.3f})",
        fontsize=10.5,
    )
    vmax = ct_2013_2014.values.max()
    for i in range(K):
        for j in range(K):
            val = ct_2013_2014.values[i, j]
            axes[0].text(j, i, f"{val:,}", ha="center", va="center", color="white" if val > vmax * 0.55 else "black", fontsize=9)
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    cohort_shares.plot(kind="bar", stacked=True, ax=axes[1], color=[PALETTE[c] for c in range(K)], width=0.65)
    axes[1].set_title("Cluster Shares Across Cohorts (%)")
    axes[1].set_ylabel("% of learners")
    axes[1].set_xlabel("Presentation")
    axes[1].set_ylim(0, 114)
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend([f"C{c}" for c in range(K)], loc="upper center", fontsize=8.5, ncol=4, frameon=True)
    axes[1].grid(axis="y", alpha=0.25)

    short_labels = ["No bots", "No imp. video", "No flags", "No post-unreg", "StdScaler*"]
    colors_s = ["#4C78A8", "#4C78A8", "#4C78A8", "#4C78A8", "#E45756"]
    bars = axes[2].barh(short_labels[::-1], sens_df["ari_vs_full"].values[::-1], color=colors_s[::-1], alpha=0.85)
    axes[2].set_xlim(0, 1.08)
    axes[2].set_xlabel("ARI vs original model")
    axes[2].set_title("Sensitivity Checks (*diagnostic)")
    for b in bars:
        axes[2].text(b.get_width() + 0.015, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center", fontsize=8.5)
    axes[2].grid(axis="x", alpha=0.25)
    fig.suptitle("Temporal (Cohort) Stability & Sensitivity Analysis", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_cohort_and_sensitivity.png", dpi=140)
    plt.close(fig)

    # ------------------------------------------------------------------ C. Profiling
    say("\n=== C. Cluster profiling & cross-tabs ===")
    df_prof = df.copy()
    df_prof["cluster"] = labels
    df_prof["clicks_per_active_day"] = np.where(df_prof["active_days"] > 0, df_prof["total_clicks"] / df_prof["active_days"], 0.0)
    df_prof["forum_total"] = df_prof["forum_posts"].fillna(0) + df_prof["forum_replies"].fillna(0)
    df_prof["engagement_score"] = compute_da_engagement_score(df_prof)
    df_prof["is_unregistered"] = df_prof["date_unregistration"].notna().astype(int)
    df_prof["recency_frac"] = F_pipe["recency_frac"].values
    df_prof["activity_trend"] = F_pipe["activity_trend"].values
    df_prof["first_activity_delay"] = F_pipe["first_activity_delay"].values
    df_prof["prev_attempts_bin"] = pd.cut(df_prof["num_of_prev_attempts"], bins=[-1, 0, 1, 100], labels=["0", "1", "2+"])

    # C1a: Engineered feature profiles (mean, median, std, z-score)
    eng_with_c = F_pipe.copy()
    eng_with_c["cluster"] = labels
    overall_mean = F_pipe.mean()
    overall_std = F_pipe.std(ddof=1)
    eng_mean = eng_with_c.groupby("cluster").mean()
    eng_median = eng_with_c.groupby("cluster").median()
    eng_std = eng_with_c.groupby("cluster").std(ddof=1)
    eng_z = (eng_mean - overall_mean) / overall_std

    eng_long = []
    for cid in range(K):
        row = {"cluster": cid, "size": int((labels == cid).sum()), "size_pct": round(float((labels == cid).mean() * 100.0), 2)}
        for feat in FEATURE_NAMES:
            row[f"{feat}_mean"] = round(float(eng_mean.loc[cid, feat]), 3)
            row[f"{feat}_median"] = round(float(eng_median.loc[cid, feat]), 3)
            row[f"{feat}_z"] = round(float(eng_z.loc[cid, feat]), 2)
        eng_long.append(row)
    pd.DataFrame(eng_long).to_csv(OUT_DIR / "cluster_profile_engineered.csv", index=False)
    eng_z.round(3).to_csv(OUT_DIR / "cluster_profile_zscores.csv")

    # C1b: Raw / interpretable profile
    raw_profile_cols = [
        "active_days", "total_clicks", "clicks_per_active_day", "clicks_first_half", "clicks_second_half",
        "clicks_forum", "clicks_content", "clicks_quiz", "login_per_week", "video_completion_rate",
        "days_to_first_activity_since_open", "recency_frac", "activity_trend", "forum_posts", "forum_replies",
        "forum_total", "n_submitted", "n_due", "n_missed_assessments", "pct_on_time", "pct_last_minute",
        "avg_days_early_late", "avg_score", "engagement_score", "studied_credits", "num_of_prev_attempts",
        "is_unregistered", "is_bot_like",
    ]
    raw_rows = []
    for feat in raw_profile_cols:
        h, p, eps2 = kruskal_epsilon_sq(df_prof[feat], df_prof["cluster"])
        r = {"feature": feat, "overall_mean": round(float(df_prof[feat].mean()), 2), "overall_median": round(float(df_prof[feat].median()), 2), "kruskal_eps2": round(eps2, 4)}
        for cid in range(K):
            s = df_prof.loc[df_prof["cluster"] == cid, feat]
            r[f"c{cid}_mean"] = round(float(s.mean()), 2)
            r[f"c{cid}_median"] = round(float(s.median()), 2)
            r[f"c{cid}_missing_pct"] = round(float(s.isna().mean() * 100.0), 1)
        raw_rows.append(r)
    raw_prof_df = pd.DataFrame(raw_rows)
    raw_prof_df.to_csv(OUT_DIR / "cluster_profile_raw.csv", index=False)

    # Also inspect Cluster 1 internal breakdown by final_result
    c1_sub = df_prof[df_prof["cluster"] == 1]
    c1_break = c1_sub.groupby("final_result")[
        ["active_days", "total_clicks", "recency_frac", "activity_trend", "video_completion_rate", "forum_total", "n_submitted", "n_due", "n_missed_assessments", "pct_on_time", "avg_score"]
    ].median().round(2)
    c1_break.insert(0, "count", c1_sub["final_result"].value_counts())
    c1_break.insert(1, "pct_of_c1", (c1_break["count"] / len(c1_sub) * 100.0).round(1))
    c1_break.to_csv(OUT_DIR / "cluster1_breakdown_by_result.csv")

    # Figure 05: Z-score heatmap (9 engineered + 2 validation indicators)
    z_plot = eng_z.copy()
    for extra in ("avg_score", "pct_last_minute"):
        valid = df_prof[extra].dropna()
        z_plot[f"{extra}*"] = (df_prof.groupby("cluster")[extra].mean() - valid.mean()) / valid.std(ddof=1)
    fig, ax = plt.subplots(figsize=(13.5, 4.6))
    vmax_z = max(2.2, float(np.abs(z_plot.values).max()))
    im = ax.imshow(z_plot.values, cmap="RdBu_r", vmin=-vmax_z, vmax=vmax_z, aspect="auto")
    ax.set_xticks(range(z_plot.shape[1]), z_plot.columns, rotation=38, ha="right", fontsize=9)
    ax.set_yticks(
        range(K),
        [f"Cluster {c} (n={(labels == c).sum():,}, {(labels == c).mean() * 100:.1f}%)" for c in range(K)],
        fontsize=9.5,
    )
    for i in range(z_plot.shape[0]):
        for j in range(z_plot.shape[1]):
            v = z_plot.values[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", color="white" if abs(v) > vmax_z * 0.55 else "black", fontsize=8.5, fontweight="bold" if abs(v) >= 0.8 else "normal")
    fig.colorbar(im, ax=ax, label="Z-score vs overall mean")
    ax.set_title("Cluster Feature Profile — Z-Scores (*validation-only, excluded from clustering)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_profile_zscore_heatmap.png", dpi=140)
    plt.close(fig)

    # Figure 06: Radar chart using min-max normalized cluster means across the 9 engineered features (invert recency_frac & first_activity_delay for intuitive reading? Keep raw names, invert nothing to stay unambiguous, label clearly)
    radar_cols = FEATURE_NAMES
    radar_vals = (eng_mean[radar_cols] - eng_mean[radar_cols].min()) / (eng_mean[radar_cols].max() - eng_mean[radar_cols].min())
    angles = np.linspace(0, 2 * np.pi, len(radar_cols), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(9.0, 8.2), subplot_kw=dict(polar=True))
    for cid in range(K):
        vals = radar_vals.loc[cid].tolist()
        vals += vals[:1]
        pct = (labels == cid).mean() * 100.0
        ax.plot(angles, vals, lw=2.2, color=PALETTE[cid], label=f"Cluster {cid} ({pct:.1f}%)")
        ax.fill(angles, vals, color=PALETTE[cid], alpha=0.14)
    ax.set_xticks(angles[:-1], radar_cols, fontsize=9.5)
    ax.tick_params(axis="x", pad=16)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["0.25", "0.50", "0.75", "1.00"], fontsize=7.5, color="grey")
    ax.set_ylim(0, 1.08)
    ax.set_title("Cluster Radar Profile\n(Min-Max Scaled Cluster Means, 0 = lowest, 1 = highest)", fontsize=12, fontweight="bold", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, frameon=True, fontsize=9)
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.12, right=0.88)
    fig.savefig(FIG_DIR / "06_profile_radar.png", dpi=140)
    plt.close(fig)

    # C3: Cross-tabs + Cramer's V
    cat_cols = [
        "final_result", "code_module", "code_presentation", "age_band", "gender",
        "highest_education", "imd_band", "disability", "prev_attempts_bin",
        "device_type", "dominant_login_period",
    ]
    assoc_rows = []
    for col in cat_cols:
        ct_counts = pd.crosstab(df_prof["cluster"], df_prof[col])
        ct_pct = ct_counts.div(ct_counts.sum(axis=1), axis=0).mul(100.0).round(2)
        chi2, p, v = cramers_v(ct_counts)
        assoc_rows.append(dict(variable=col, chi2=round(chi2, 1), p_value=f"{p:.2e}", cramers_v=round(v, 4), n_categories=ct_counts.shape[1]))
        if col in ("final_result", "code_module", "code_presentation"):
            ct_pct.to_csv(OUT_DIR / f"crosstab_{col}_pct.csv")
            ct_counts.to_csv(OUT_DIR / f"crosstab_{col}_counts.csv")
        else:
            ct_pct.to_csv(OUT_DIR / f"crosstab_demo_{col}_pct.csv")
    # Check dominant_login_period excluding 'none' (to isolate tautology with inactive learners)
    m_active_lp = ~df_prof["dominant_login_period"].isin(["none", "Unknown"])
    chi2_lp, p_lp, v_lp = cramers_v(pd.crosstab(df_prof.loc[m_active_lp, "cluster"], df_prof.loc[m_active_lp, "dominant_login_period"]))
    assoc_rows.append(dict(variable="dominant_login_period (active only)", chi2=round(chi2_lp, 1), p_value=f"{p_lp:.2e}", cramers_v=round(v_lp, 4), n_categories=4))

    assoc_df = pd.DataFrame(assoc_rows).sort_values("cramers_v", ascending=False)
    assoc_df.to_csv(OUT_DIR / "crosstab_cramers_v_summary.csv", index=False)
    say("   Cramer's V with cluster:")
    say(assoc_df.to_string(index=False))

    # Figure 07: Outcomes, modules, avg_score
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    order_res = ["Distinction", "Pass", "Fail", "Withdrawn"]
    ct_res = pd.crosstab(df_prof["cluster"], df_prof["final_result"], normalize="index")[order_res] * 100.0
    ct_res.plot(kind="bar", stacked=True, ax=axes[0], color=[RESULT_COLORS[r] for r in order_res], width=0.65)
    axes[0].set_title("final_result by Cluster (%)")
    axes[0].set_ylabel("% within cluster")
    axes[0].set_ylim(0, 118)
    axes[0].set_xticklabels([f"C{c}" for c in range(K)], rotation=0)
    axes[0].legend(fontsize=8, loc="upper center", ncol=2, frameon=True)
    axes[0].grid(axis="y", alpha=0.25)

    ct_mod = pd.crosstab(df_prof["code_module"], df_prof["cluster"], normalize="index") * 100.0
    ct_mod.plot(kind="bar", stacked=True, ax=axes[1], color=[PALETTE[c] for c in range(K)], width=0.68)
    axes[1].set_title("Cluster Composition by Module (%)")
    axes[1].set_ylabel("% within module")
    axes[1].set_ylim(0, 114)
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend([f"C{c}" for c in range(K)], fontsize=8.5, loc="upper center", ncol=4, frameon=True)
    axes[1].grid(axis="y", alpha=0.25)

    score_data = [df_prof.loc[df_prof["cluster"] == c, "avg_score"].dropna().values for c in range(K)]
    bp = axes[2].boxplot(score_data, tick_labels=[f"C{c}\n(n={len(d):,})" for c, d in enumerate(score_data)], patch_artist=True, medianprops=dict(color="black", lw=1.6))
    for patch, cid in zip(bp["boxes"], range(K)):
        patch.set_facecolor(PALETTE[cid])
        patch.set_alpha(0.75)
    axes[2].set_title("avg_score by Cluster (submitted learners)")
    axes[2].set_ylabel("Mean TMA/CMA score")
    axes[2].grid(axis="y", alpha=0.25)
    fig.suptitle("External Validation: Outcomes, Course Modules & Scores", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_crosstab_outcomes_module.png", dpi=140)
    plt.close(fig)

    # Figure 08: Demographics (age_band, highest_education, gender, disability, prev_attempts, Cramer's V bar)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    edu_order = [
        "No Formal quals", "Lower Than A Level", "A Level or Equivalent",
        "HE Qualification", "Post Graduate Qualification",
    ]
    demo_plots = [
        ("age_band", "Age Band", ["0-35", "35-55", "55<="], 3, 116),
        ("gender", "Gender", ["F", "M"], 2, 116),
        ("disability", "Disability", ["N", "Y"], 2, 116),
        ("prev_attempts_bin", "Previous Attempts", ["0", "1", "2+"], 3, 116),
        ("highest_education", "Highest Education", edu_order, 2, 128),
    ]
    for ax, (col, title, col_order, ncol_leg, ylim_top) in zip(axes.ravel()[:5], demo_plots):
        ct_d = pd.crosstab(df_prof["cluster"], df_prof[col], normalize="index") * 100.0
        ct_d = ct_d[[c for c in col_order if c in ct_d.columns]]
        ct_d.plot(kind="bar", stacked=True, ax=ax, width=0.65, colormap="Set2")
        v_val = assoc_df.loc[assoc_df["variable"] == col, "cramers_v"].values[0]
        ax.set_title(f"{title} (V = {v_val:.3f})")
        ax.set_ylabel("% within cluster")
        ax.set_ylim(0, ylim_top)
        ax.set_xticklabels([f"C{c}" for c in range(K)], rotation=0)
        ax.legend(fontsize=7.2, loc="upper center", ncol=ncol_leg, frameon=True)
        ax.grid(axis="y", alpha=0.25)

    ax_v = axes[1, 2]
    assoc_sorted = assoc_df.sort_values("cramers_v", ascending=True)
    ax_v.barh(assoc_sorted["variable"], assoc_sorted["cramers_v"], color="#4C78A8", alpha=0.85)
    ax_v.set_title("Effect Size: Cramér's V vs Cluster")
    ax_v.set_xlabel("Cramér's V (bias-corrected)")
    ax_v.grid(axis="x", alpha=0.25)
    fig.suptitle("Demographic & Categorical Cross-Tabs Across Clusters", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_crosstab_demographics.png", dpi=140)
    plt.close(fig)

    # C4: 2D visualization (PCA full + t-SNE stratified sample)
    say("   Running PCA (full) and t-SNE (stratified 6k)...")
    t_vis = time.time()
    pca = PCA(n_components=2, random_state=SEED).fit(X)
    X_pca = pca.transform(X)
    C_pca = pca.transform(ref_centroids)

    rng_ts = np.random.RandomState(SEED)
    ts_parts = []
    for cid in range(K):
        c_idx = np.where(labels == cid)[0]
        take = max(1, int(round(len(c_idx) / len(labels) * TSNE_SAMPLE)))
        ts_parts.append(rng_ts.choice(c_idx, size=min(take, len(c_idx)), replace=False))
    ts_idx = np.concatenate(ts_parts)
    tsne = TSNE(n_components=2, perplexity=40, init="pca", learning_rate="auto", max_iter=1000, random_state=SEED)
    X_tsne = tsne.fit_transform(X[ts_idx])
    say(f"   PCA + t-SNE done ({time.time() - t_vis:.1f}s)")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for cid in range(K):
        m = labels == cid
        axes[0].scatter(X_pca[m, 0], X_pca[m, 1], s=2, alpha=0.35, color=PALETTE[cid], label=f"C{cid}")
    axes[0].scatter(C_pca[:, 0], C_pca[:, 1], s=130, c="black", marker="X", edgecolor="white", lw=1.0, zorder=5)
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    axes[0].set_title("PCA 2D (all 32,593 learners)")
    pca_handles = [
        Line2D([0], [0], marker="o", color="w", label=f"C{c}", markerfacecolor=PALETTE[c], markersize=6)
        for c in range(K)
    ] + [
        Line2D([0], [0], marker="X", color="w", label="Centroid", markerfacecolor="black", markeredgecolor="white", markersize=8)
    ]
    axes[0].legend(handles=pca_handles, fontsize=8.5, loc="upper right", frameon=True)
    axes[0].grid(alpha=0.2)

    for cid in range(K):
        m = labels[ts_idx] == cid
        axes[1].scatter(X_tsne[m, 0], X_tsne[m, 1], s=5, alpha=0.55, color=PALETTE[cid], label=f"C{cid}")
    axes[1].set_title(f"t-SNE 2D by Cluster (n={len(ts_idx):,})")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    axes[1].legend(markerscale=2.2, fontsize=8.5)
    axes[1].grid(alpha=0.2)

    res_ts = df_prof["final_result"].values[ts_idx]
    for rname in order_res:
        m = res_ts == rname
        axes[2].scatter(X_tsne[m, 0], X_tsne[m, 1], s=5, alpha=0.50, color=RESULT_COLORS[rname], label=rname)
    axes[2].set_title(f"t-SNE 2D by final_result (n={len(ts_idx):,})")
    axes[2].set_xlabel("t-SNE 1")
    axes[2].set_ylabel("t-SNE 2")
    axes[2].legend(markerscale=2.2, fontsize=8.5)
    axes[2].grid(alpha=0.2)

    fig.suptitle("2D Projections of K-Means (k = 4) Clusters", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_clusters_2d_pca_tsne.png", dpi=140)
    plt.close(fig)

    # Print key summaries for persona authoring
    say("\n=== Summary printed for persona verification ===")
    say("Cluster 1 breakdown by final_result:")
    say(c1_break.to_string())
    say("\nKey raw medians by cluster:")
    key_feats = ["active_days", "total_clicks", "clicks_per_active_day", "login_per_week", "video_completion_rate", "days_to_first_activity_since_open", "recency_frac", "activity_trend", "forum_total", "n_submitted", "n_due", "n_missed_assessments", "pct_on_time", "pct_last_minute", "avg_score", "engagement_score"]
    sub_rp = raw_prof_df[raw_prof_df["feature"].isin(key_feats)][["feature", "c0_median", "c1_median", "c2_median", "c3_median", "c0_mean", "c1_mean", "c2_mean", "c3_mean", "kruskal_eps2"]]
    say(sub_rp.to_string(index=False))

    say("\n=== D. Writing models/persona_mapping.json ===")
    persona_mapping = build_persona_mapping(df_prof, K)
    (MODELS_DIR / "persona_mapping.json").write_text(
        json.dumps(persona_mapping, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    say(f"   wrote models/persona_mapping.json ({len(persona_mapping)} clusters, Gate 5 checks passed)")

    say(f"\nTotal runtime: {time.time() - t0:.1f}s")
    return {"sil_full_mean": sil_full_mean, "k": K}


if __name__ == "__main__":
    run_evaluation()
