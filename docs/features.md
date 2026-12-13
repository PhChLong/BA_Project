# Features (Module 4, ML Engineer - Modeling)

Code: `src/features.py` (`FeatureBuilder`). Input: `data/processed/clean.csv`. Used by `src/train_model.py`.

## Final feature set (9)

| Feature | Formula | Type | Why |
|---|---|---|---|
| `log_active_days` | `log1p(active_days)` | Frequency | Days with activity. DA: `active_days`, `total_clicks`, `login_per_week` correlate 0.86-0.95, so only one is kept; `active_days` is the least affected by a few heavy clickers |
| `log_clicks_per_day` | `log1p(total_clicks / active_days)` | Engagement intensity | How much a learner does on an active day; weakly related to the frequency feature. 0 if never active |
| `recency_frac` | `(course_length - last_activity_date) / course_length`, clipped to [0, 1]; 1 if never active | Recency | Share of the course that passed in silence before the end. Learners who stop early score high |
| `first_activity_delay` | `log1p(days_to_first_activity_since_open)`; never-active learners get the maximum | Onset | Uses the `_since_open` version, as DA advised (the other one only reflects registration date) |
| `activity_trend` | `clicks_second_half / total_clicks`; 0 if no clicks | Time pattern | Fading learners are near 0, learners who keep going are near or above 0.5 |
| `video_completion_rate` | as is (0-1), 0 if never active | Engagement intensity | Synthetic field (T2), anchored to content clicks |
| `log_forum_activity` | `log1p(forum_posts + forum_replies)` | Social | Heavily skewed (90-9-1), so log |
| `n_missed_assessments` | as is | Performance behaviour | DA: no missing values, unlike `pct_submitted` (undefined when `n_due = 0`, > 1 for 375 rows) |
| `pct_on_time` | `pct_on_time / 100`; 0 if the learner submitted nothing | Timeliness | Nothing submitted means nothing was on time. Kept instead of `avg_days_early_late` (Spearman -0.76 with it, and not defined for the same learners) |

## Decisions

- **`final_result` is not a feature.** It is only used after training to check the clusters. `avg_score` is also excluded: it is an outcome, not a behaviour (DA suggestion). `src/train_model.py` has an assert for this.
- **Synthetic T3 fields excluded:** `device_type`, `dominant_login_period` and the login shares have no signal from OULAD (DA suggestion). `login_per_week` is dropped for correlation with `active_days`.
- **Demographics (`age_band`, `imd_band`, `highest_education`, `gender`, `region`) are not used for clustering.** The question is about behaviour; adding demographics would group learners by who they are. They stay in `clean.csv` for profiling by ML Evaluation (ordinal encoding for `imd_band` / `age_band` / `highest_education` can be added there if needed).
- **Bot-like rows (163)** keep their imputed `login_per_week`, but that column is not a feature, so no bot value enters the model.
- **`early_clicks`** (DA suggestion) needs `studentVle`, which is not part of `clean.csv`, so it is not included. Can be added later if the first 4 weeks of clicks are exported.
- **Scaling:** `RobustScaler` (median / IQR). Several features are skewed with outliers (clicks, forum, delay); the scaler is not pulled by them. Log transforms are applied before scaling.
- **Selection checks** (`train_model.py` prints them): no feature has variance < 0.01; the only pair with |Spearman| > 0.8 is `log_active_days` / `recency_frac` (-0.85). Both kept: frequency and recency are different RFM dimensions and PCA shows 6 components needed for 95% of the variance, so there is little redundancy overall.
- **PCA** is used for visualisation (2D) and the explained-variance plot only. The models are fitted on the 9 scaled features, so cluster profiles stay readable in the original features.

## Pipeline

`Pipeline([FeatureBuilder, RobustScaler, KMeans])` takes the **raw columns** listed in `models/feature_list.json` (`raw_input_columns`) and returns a cluster id. `FeatureBuilder` learns one number (the maximum first-activity delay, used for never-active learners).
