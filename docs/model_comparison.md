# Model comparison (Module 5, ML Engineer - Modeling)

Produced by `src/train_model.py` (seed 42). Input: `data/processed/clean.csv` (32,593 rows).

## Features used (9)

`log_active_days`, `log_clicks_per_day`, `recency_frac`, `first_activity_delay`, `activity_trend`, `video_completion_rate`, `log_forum_activity`, `n_missed_assessments`, `pct_on_time` - definitions in `docs/features.md`.
`final_result` and `avg_score` are not used for training; they are only used to check the clusters afterwards.

## K-Means, k = 2..10 (silhouette on a 10,000-row sample)

| k | inertia | silhouette | davies_bouldin | calinski_harabasz | min_cluster_pct |
|---|---|---|---|---|---|
| 2.000 | 152368.087 | 0.414 | 1.319 | 15795.428 | 25.505 |
| 3.000 | 102983.715 | 0.486 | 0.783 | 19498.626 | 11.321 |
| 4.000 | 73966.088 | 0.427 | 0.837 | 22359.861 | 10.975 |
| 5.000 | 62017.717 | 0.350 | 1.101 | 21569.805 | 10.370 |
| 6.000 | 56324.958 | 0.342 | 1.147 | 19658.004 | 7.535 |
| 7.000 | 51899.755 | 0.351 | 1.101 | 18240.971 | 1.506 |
| 8.000 | 48227.029 | 0.293 | 1.237 | 17179.924 | 1.571 |
| 9.000 | 45615.988 | 0.295 | 1.257 | 16125.452 | 1.482 |
| 10.000 | 43338.992 | 0.270 | 1.343 | 15276.557 | 1.467 |

Chosen k = **4**: the best silhouette among k = 4..6
(k = 3 has a higher silhouette but keeps ~75% of learners in one cluster, too coarse for personas; more than 6 groups are hard to act on).

## Algorithm comparison (all metrics on the same kind of data, noise points excluded)

K-Means and DBSCAN were fitted on all 32,593 learners; Hierarchical clustering on a random sample of 6,000
learners because it needs an n x n distance matrix. Metrics for K-Means and DBSCAN are computed on all learners
(silhouette on a 10,000-row sample), for Hierarchical on its own sample.

| model | n_clusters | noise_pct | seconds | sizes_pct | silhouette | davies_bouldin | calinski_harabasz |
|---|---|---|---|---|---|---|---|
| K-Means (k=4) | 4 | 0.000 | 0.143 | 0:3577, 1:19898, 2:4104, 3:5014 | 0.427 | 0.837 | 22359.861 |
| Hierarchical ward (k=4, n=6,000 sample) | 4 | 0.000 | 0.800 | 0:3682, 1:910, 2:538, 3:870 | 0.407 | 0.837 | 3726.100 |
| Hierarchical average (k=4, n=6,000 sample) | 4 | 0.000 | 0.883 | 0:4703, 1:465, 2:744, 3:88 | 0.459 | 0.745 | 2350.544 |
| Hierarchical complete (k=4, n=6,000 sample) | 4 | 0.000 | 0.838 | 0:544, 1:2675, 2:1838, 3:943 | 0.230 | 1.366 | 2044.942 |
| DBSCAN (eps=0.89, min_samples=30) | 2 | 2.497 | 4.810 | noise:814, 0:28419, 1:3360 | 0.490 | 0.631 | 14099.428 |

## DBSCAN grid (eps taken from the 90/95/98th percentile of the k-distance curve)

| eps | min_samples | n_clusters | noise_pct | silhouette | seconds |
|---|---|---|---|---|---|
| 0.744 | 10.000 | 5.000 | 4.100 | -0.012 | 3.636 |
| 0.850 | 10.000 | 3.000 | 1.700 | 0.273 | 5.513 |
| 0.990 | 10.000 | 3.000 | 0.500 | 0.058 | 4.780 |
| 0.888 | 30.000 | 2.000 | 2.500 | 0.490 | 4.810 |
| 1.015 | 30.000 | 1.000 | 1.200 | nan | 7.376 |
| 1.189 | 30.000 | 1.000 | 0.300 | nan | 7.407 |
| 0.969 | 50.000 | 1.000 | 2.100 | nan | 5.435 |
| 1.102 | 50.000 | 1.000 | 1.000 | nan | 8.041 |
| 1.281 | 50.000 | 1.000 | 0.300 | nan | 7.953 |

## Cluster medians of the final K-Means model

| cluster | size | size_pct | log_active_days | log_clicks_per_day | recency_frac | first_activity_delay | activity_trend | video_completion_rate | log_forum_activity | n_missed_assessments | pct_on_time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.000 | 3577.000 | 11.000 | 0.000 | 0.000 | 1.000 | 5.570 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 1.000 | 19898.000 | 61.000 | 3.830 | 2.850 | 0.100 | 1.390 | 0.330 | 0.560 | 0.000 | 0.000 | 0.670 |
| 2.000 | 4104.000 | 12.600 | 2.400 | 2.590 | 0.750 | 2.300 | 0.000 | 0.320 | 0.000 | 8.000 | 0.170 |
| 3.000 | 5014.000 | 15.400 | 4.770 | 3.080 | 0.030 | 0.690 | 0.390 | 0.710 | 2.560 | 0.000 | 0.910 |

## final_result inside each cluster (%) - validation only

| row_0 | Distinction | Fail | Pass | Withdrawn |
|---|---|---|---|---|
| 0.000 | 0.000 | 3.600 | 0.100 | 96.300 |
| 1.000 | 9.900 | 14.200 | 46.000 | 30.000 |
| 2.000 | 0.100 | 89.500 | 1.200 | 9.200 |
| 3.000 | 20.900 | 8.700 | 63.100 | 7.400 |
