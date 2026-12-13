"""Modules 4-5: build features, compare K-Means / Hierarchical / DBSCAN, export artifacts.

Run from the repo root:   python src/train_model.py

Input : data/processed/clean.csv
Output: models/pipeline.joblib, models/feature_list.json
        data/processed/train_features.csv  (reference data for monitoring)
        data/processed/cluster_labels.csv  (cluster per learner)
        docs/model_comparison.md, docs/figures/modeling/*.png
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import FEATURE_NAMES, RAW_COLUMNS, FeatureBuilder  # noqa: E402

SEED = 42
K_RANGE = range(2, 11)
K_FINAL_RANGE = range(4, 7)      # k=3 leaves one cluster with ~75% of learners (too coarse for personas); >6 is hard to act on
SIL_SAMPLE = 10_000              # silhouette is O(n^2): evaluate on a fixed random sample
HC_SAMPLE = 6_000                # hierarchical clustering needs an n x n distance matrix: use a sample
KEYS = ["code_module", "code_presentation", "id_student"]

CLEAN = ROOT / "data" / "processed" / "clean.csv"
FIG = ROOT / "docs" / "figures" / "modeling"
MODELS = ROOT / "models"
for p in (FIG, MODELS):
    p.mkdir(parents=True, exist_ok=True)

log_lines = []


def say(msg=""):
    print(msg, flush=True)


def metrics(X, labels, rng_seed=SEED):
    """silhouette / DB / CH on the points that belong to a real cluster (label >= 0)."""
    m = labels >= 0
    if len(set(labels[m])) < 2:
        return dict(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    return dict(
        silhouette=silhouette_score(X[m], labels[m], sample_size=min(SIL_SAMPLE, int(m.sum())), random_state=rng_seed),
        davies_bouldin=davies_bouldin_score(X[m], labels[m]),
        calinski_harabasz=calinski_harabasz_score(X[m], labels[m]),
    )


def sizes(labels):
    s = pd.Series(labels).value_counts().sort_index()
    return ", ".join(f"{'noise' if k == -1 else k}:{v}" for k, v in s.items())


# ------------------------------------------------------------------ 1. features
say("1. Loading clean data and building features")
df = pd.read_csv(CLEAN)
say(f"   clean.csv: {df.shape[0]:,} rows x {df.shape[1]} columns")

fb = FeatureBuilder().fit(df[RAW_COLUMNS])
F = fb.transform(df[RAW_COLUMNS])
scaler = RobustScaler().fit(F)
X = scaler.transform(F)
say(f"   {len(FEATURE_NAMES)} features: {FEATURE_NAMES}")

# leakage guard (Gate 4)
assert not any(c in FEATURE_NAMES + RAW_COLUMNS for c in ("final_result", "avg_score")), "outcome leaked into features"

# feature selection checks: low variance and high correlation
var = F.var()
corr = F.corr(method="spearman")
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(F.columns) for b in F.columns[i + 1:] if abs(corr.loc[a, b]) > 0.8]
say(f"   low-variance features (var < 0.01): {list(var[var < 0.01].index)}")
say(f"   pairs with |Spearman| > 0.8: {pairs}")
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(F.columns)), F.columns, rotation=60, ha="right")
ax.set_yticks(range(len(F.columns)), F.columns)
for i in range(len(F.columns)):
    for j in range(len(F.columns)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im)
ax.set_title("Spearman correlation of the final features")
fig.tight_layout()
fig.savefig(FIG / "01_feature_correlation.png", dpi=130)
plt.close(fig)

# distribution before/after scaling
fig, axes = plt.subplots(3, 3, figsize=(11, 8))
for ax, c in zip(axes.ravel(), FEATURE_NAMES):
    ax.hist(F[c], bins=40, color="#4C78A8")
    ax.set_title(c, fontsize=9)
fig.suptitle("Engineered features (before RobustScaler)")
fig.tight_layout()
fig.savefig(FIG / "02_feature_distributions.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ 2. PCA
pca = PCA(random_state=SEED).fit(X)
cum = np.cumsum(pca.explained_variance_ratio_)
n95 = int(np.argmax(cum >= 0.95) + 1)
say(f"2. PCA: {n95} components explain >= 95% of variance; first 2 explain {cum[1]:.1%}")
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(range(1, len(cum) + 1), pca.explained_variance_ratio_, color="#4C78A8", label="per component")
ax.plot(range(1, len(cum) + 1), cum, "o-", color="#E45756", label="cumulative")
ax.axhline(0.95, ls="--", color="grey")
ax.set_xlabel("component")
ax.set_ylabel("explained variance")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "03_pca_variance.png", dpi=130)
plt.close(fig)
X2 = PCA(n_components=2, random_state=SEED).fit_transform(X)

# ------------------------------------------------------------------ 3. K-Means sweep
say("3. K-Means, k = 2..10")
rows = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    m = metrics(X, km.labels_)
    rows.append(dict(k=k, inertia=km.inertia_, **m, min_cluster_pct=pd.Series(km.labels_).value_counts(normalize=True).min() * 100))
    say(f"   k={k}: silhouette={m['silhouette']:.3f}  DB={m['davies_bouldin']:.3f}  CH={m['calinski_harabasz']:.0f}")
sweep = pd.DataFrame(rows)

# final k: best silhouette inside the business range
cand = sweep[sweep.k.isin(K_FINAL_RANGE)]
K = int(cand.loc[cand.silhouette.idxmax(), "k"])
say(f"   -> chosen k = {K} (best silhouette among k in {min(K_FINAL_RANGE)}..{max(K_FINAL_RANGE)})")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].plot(sweep.k, sweep.inertia, "o-")
axes[0].set_title("Elbow (inertia)")
axes[1].plot(sweep.k, sweep.silhouette, "o-", color="#54A24B")
axes[1].set_title("Silhouette (higher = better)")
axes[2].plot(sweep.k, sweep.davies_bouldin, "o-", color="#E45756")
axes[2].set_title("Davies-Bouldin (lower = better)")
for ax in axes:
    ax.axvline(K, ls="--", color="grey")
    ax.set_xlabel("k")
fig.tight_layout()
fig.savefig(FIG / "04_kmeans_k_selection.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ 4. compare 3 algorithms
say("4. Comparing K-Means / Hierarchical / DBSCAN")
rng = np.random.RandomState(SEED)
hc_idx = rng.choice(len(X), size=min(HC_SAMPLE, len(X)), replace=False)
Xh = X[hc_idx]
comp = []

t = time.time()
km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(X)
t_km = time.time() - t
lab = km.labels_
comp.append(dict(model=f"K-Means (k={K})", n_clusters=K, noise_pct=0.0, seconds=t_km,
                 sizes_pct=sizes(lab),
                 **metrics(X, lab)))
km_labels = lab

# Hierarchical on a sample
hc_labels = {}
for link in ("ward", "average", "complete"):
    t = time.time()
    hc = AgglomerativeClustering(n_clusters=K, linkage=link).fit(Xh)
    sec = time.time() - t
    hc_labels[link] = hc.labels_
    comp.append(dict(model=f"Hierarchical {link} (k={K}, n={len(Xh):,} sample)", n_clusters=K, noise_pct=0.0, seconds=sec,
                     sizes_pct=sizes(hc.labels_), **metrics(Xh, hc.labels_)))
    say(f"   hierarchical {link}: silhouette={comp[-1]['silhouette']:.3f}")

# dendrogram on a small sample
dz = Xh[:300]
Z = linkage(dz, method="ward")
fig, ax = plt.subplots(figsize=(11, 4.5))
dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, color_threshold=None)
ax.set_title("Ward dendrogram (300-learner sample, last 30 merges)")
ax.set_ylabel("distance")
fig.tight_layout()
fig.savefig(FIG / "05_dendrogram.png", dpi=130)
plt.close(fig)

# DBSCAN: eps picked from the k-distance plot
best_db = None
dbs_rows = []
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for ms in (10, 30, 50):
    nn = NearestNeighbors(n_neighbors=ms).fit(X)
    kd = np.sort(nn.kneighbors(X)[0][:, -1])
    ax.plot(kd, label=f"min_samples={ms}")
    for q in (0.90, 0.95, 0.98):
        eps = float(np.quantile(kd, q))
        t = time.time()
        d = DBSCAN(eps=eps, min_samples=ms).fit(X)
        sec = time.time() - t
        noise = (d.labels_ == -1).mean() * 100
        ncl = len(set(d.labels_)) - (1 if -1 in d.labels_ else 0)
        m = metrics(X, d.labels_)
        dbs_rows.append(dict(eps=round(eps, 3), min_samples=ms, n_clusters=ncl, noise_pct=round(noise, 1), silhouette=m["silhouette"], seconds=sec))
        ok = ncl >= 2 and noise <= 20
        if ok and (best_db is None or (np.nan_to_num(m["silhouette"], nan=-1) > best_db[0])):
            best_db = (np.nan_to_num(m["silhouette"], nan=-1), eps, ms, d.labels_, sec, m)
ax.set_xlabel("points sorted by distance")
ax.set_ylabel("distance to k-th neighbour")
ax.set_title("DBSCAN k-distance plot")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "06_dbscan_k_distance.png", dpi=130)
plt.close(fig)
dbs = pd.DataFrame(dbs_rows)
say("   DBSCAN grid:\n" + dbs.to_string(index=False))
if best_db is not None:
    _, eps, ms, dlab, sec, m = best_db
    comp.append(dict(model=f"DBSCAN (eps={eps:.2f}, min_samples={ms})", n_clusters=len(set(dlab)) - 1,
                     noise_pct=(dlab == -1).mean() * 100, seconds=sec, sizes_pct=sizes(dlab), **m))
else:
    comp.append(dict(model="DBSCAN (no setting with >=2 clusters and <=20% noise)", n_clusters=0, noise_pct=np.nan,
                     seconds=np.nan, sizes_pct="-", silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan))
comp_df = pd.DataFrame(comp)

# ------------------------------------------------------------------ 5. final pipeline
say(f"5. Fitting final pipeline: FeatureBuilder -> RobustScaler -> KMeans(k={K})")
pipe = Pipeline([
    ("features", FeatureBuilder()),
    ("scaler", RobustScaler()),
    ("kmeans", KMeans(n_clusters=K, n_init=20, random_state=SEED)),
])
pipe.fit(df[RAW_COLUMNS])
labels = pipe.predict(df[RAW_COLUMNS])

# serialise, reload, check
joblib.dump(pipe, MODELS / "pipeline.joblib")
pipe2 = joblib.load(MODELS / "pipeline.joblib")
assert (pipe2.predict(df[RAW_COLUMNS]) == labels).all(), "reloaded pipeline gives different labels"
say("   pipeline saved and reload check passed")

(MODELS / "feature_list.json").write_text(json.dumps({
    "raw_input_columns": RAW_COLUMNS,
    "engineered_features": FEATURE_NAMES,
    "n_clusters": K,
    "random_state": SEED,
    "excluded_on_purpose": ["final_result", "avg_score", "device_type", "dominant_login_period"],
}, indent=2, ensure_ascii=False), encoding="utf-8")

train = pd.concat([df[KEYS].reset_index(drop=True), F.reset_index(drop=True)], axis=1)
train.to_csv(ROOT / "data" / "processed" / "train_features.csv", index=False)
lab_df = df[KEYS + ["final_result", "avg_score"]].copy()
lab_df["cluster"] = labels
lab_df.to_csv(ROOT / "data" / "processed" / "cluster_labels.csv", index=False)

# quick look at the clusters (profiling proper belongs to ML Evaluation)
prof = F.assign(cluster=labels).groupby("cluster").median().round(2)
prof.insert(0, "size", pd.Series(labels).value_counts().sort_index())
prof.insert(1, "size_pct", (prof["size"] / len(labels) * 100).round(1))
res = pd.crosstab(labels, df["final_result"], normalize="index").mul(100).round(1)
say("\n   Cluster medians:\n" + prof.to_string())
say("\n   final_result % within cluster (for validation only, not used in training):\n" + res.to_string())

fig, ax = plt.subplots(figsize=(7, 5.5))
sc = ax.scatter(X2[:, 0], X2[:, 1], c=labels, s=3, cmap="tab10", alpha=0.5)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title(f"K-Means (k={K}) on the first 2 principal components")
ax.legend(*sc.legend_elements(), title="cluster", loc="best")
fig.tight_layout()
fig.savefig(FIG / "07_kmeans_pca2d.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ 6. report
def md(df_):
    cols = list(df_.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df_.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


report = f"""# Model comparison (Module 5, ML Engineer - Modeling)

Produced by `src/train_model.py` (seed {SEED}). Input: `data/processed/clean.csv` ({len(df):,} rows).

## Features used ({len(FEATURE_NAMES)})

{', '.join(f'`{c}`' for c in FEATURE_NAMES)} - definitions in `docs/features.md`.
`final_result` and `avg_score` are not used for training; they are only used to check the clusters afterwards.

## K-Means, k = 2..10 (silhouette on a {SIL_SAMPLE:,}-row sample)

{md(sweep.round(3))}

Chosen k = **{K}**: the best silhouette among k = {min(K_FINAL_RANGE)}..{max(K_FINAL_RANGE)}
(k = 3 has a higher silhouette but keeps ~75% of learners in one cluster, too coarse for personas; more than 6 groups are hard to act on).

## Algorithm comparison (all metrics on the same kind of data, noise points excluded)

K-Means and DBSCAN were fitted on all {len(X):,} learners; Hierarchical clustering on a random sample of {len(Xh):,}
learners because it needs an n x n distance matrix. Metrics for K-Means and DBSCAN are computed on all learners
(silhouette on a {SIL_SAMPLE:,}-row sample), for Hierarchical on its own sample.

{md(comp_df.round(3))}

## DBSCAN grid (eps taken from the 90/95/98th percentile of the k-distance curve)

{md(dbs.round(3))}

## Cluster medians of the final K-Means model

{md(prof.reset_index())}

## final_result inside each cluster (%) - validation only

{md(res.reset_index())}
"""
(ROOT / "docs" / "model_comparison.md").write_text(report, encoding="utf-8")
say("\n   wrote docs/model_comparison.md")
say("Done.")
